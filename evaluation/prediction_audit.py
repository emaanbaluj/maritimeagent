"""Offline evaluator diagnostics. Hidden submissions NEVER go back to the agent."""
from bisect import bisect_left
from itertools import accumulate
import math
import random
import statistics


def trade_key(trade):
    return (trade.origin_port.name,trade.destination_port.name,trade.amount,
            trade.cargo_type,getattr(trade,'time',None),trade.earliest_pickup,
            trade.latest_pickup,trade.earliest_drop_off,trade.latest_drop_off)


def freeze(agent):
    """Copy pre-outcome public features and beliefs; computation happens after run."""
    beliefs = {name:{'grid':belief.grid[:],'weights':belief.weights[:],'prior':belief.prior[:]}
               for name,belief in getattr(agent,'beliefs',{}).items()}
    probes = [{'key':trade_key(row['trade']),'costs':dict(row['costs']),
               'price':row['probe_bid'],'cost':row['probe_cost'],'submitted':row['bid'] is not None,
               'submitted_bid':row['bid']}
              for row in getattr(agent,'snapshot',[]) if row.get('costs')
              and 'probe_bid' in row and all(n in beliefs for n in row['costs'])]
    return {'round':getattr(agent,'round_number',0),'beliefs':beliefs,'probes':probes}


def classify(submissions):
    if not submissions:
        return 'no_bids'
    if len({name for name,bid in submissions}) != len(submissions):
        return 'duplicate_submission'
    if len(submissions) == 1:
        return 'sole_bidder'
    prices = sorted(bid for name,bid in submissions)
    return 'competitive_tie' if prices[0] == prices[1] else 'competitive'


def forecast(costs,beliefs,price,prior=False,seed=0):
    """Exact marginal win probability, sampled conditional payment. Noise=.35."""
    win = sole = 1.0
    participation = {}
    samplers = []
    for name,cost in costs.items():
        belief = beliefs[name]
        weights = belief['prior' if prior else 'weights']
        if not math.isfinite(cost) or cost <= 0:
            participation[name] = 0.0
            continue
        qmean = sum(w*q for w,(mu,q) in zip(weights,belief['grid']))
        cdf = sum(w*q*.5*math.erfc(-(math.log(price/cost)-mu)/(.35*math.sqrt(2)))
                  for w,(mu,q) in zip(weights,belief['grid']))
        win *= 1-cdf
        sole *= 1-qmean
        participation[name] = qmean
        samplers.append((cost,belief['grid'],list(accumulate(weights))))
    rng = random.Random(seed)
    payments = []
    for _ in range(128):
        bids = []
        for cost,grid,cumulative in samplers:
            mu,q = grid[min(len(grid)-1,bisect_left(cumulative,rng.random()))]
            bids.append(cost*math.exp(mu+rng.gauss(0,.35)) if rng.random()<q else math.inf)
        lowest = min(bids,default=math.inf)
        if lowest > price:
            payments.append(price if math.isinf(lowest) else lowest)
    return {'win_probability':win,'sole_probability':sole,'participation':participation,
            'conditional_payment':statistics.mean(payments) if payments else None}


def evaluate(frozen,bids_by_time,company_order):
    rows,actual_rows,belief_history = [],[],[]
    for auction_time,snapshot in sorted(frozen.items()):
        beliefs = snapshot['beliefs']
        for name,belief in beliefs.items():
            weights,grid = belief['weights'],belief['grid']
            mean = sum(w*m for w,(m,q) in zip(weights,grid))
            belief_history.append({'round':snapshot['round'],'opponent':name,'mean_log_markup':mean,
                'sd_log_markup':math.sqrt(max(0,sum(w*(m-mean)**2 for w,(m,q) in zip(weights,grid)))),
                'mean_participation':sum(w*q for w,(m,q) in zip(weights,grid))})
        for index,probe in enumerate(snapshot['probes']):
            submissions = bids_by_time.get(auction_time,{}).get(probe['key'],[])
            if classify(submissions) == 'duplicate_submission':
                continue
            rivals = [(name,bid) for name,bid in submissions if name != 'Candidate']
            lowest = min((bid for name,bid in rivals),default=math.inf)
            price = probe['price']
            win = all(price < bid or (price == bid and company_order['Candidate'] < company_order[name])
                      for name,bid in rivals)
            seed = 100003*snapshot['round']+index
            rows.append({'round':snapshot['round'],'phase':'early' if snapshot['round']<=6 else 'late',
                'submitted':probe['submitted'],'probe_price':price,
                'win_at_probe':win,'sole':not rivals,
                'payment_at_probe':(price if math.isinf(lowest) else lowest) if win else None,
                'actual_participation':{name:any(n==name for n,b in rivals) for name in probe['costs']},
                'current':forecast(probe['costs'],beliefs,price,seed=seed),
                'prior':forecast(probe['costs'],beliefs,price,prior=True,seed=seed)})
            actual_price = probe.get('submitted_bid')
            if actual_price is not None:
                if actual_price == price:
                    actual_rows.append(dict(rows[-1]))
                else:
                    actual_win = all(actual_price < bid or (actual_price == bid and company_order['Candidate'] < company_order[name])
                                     for name,bid in rivals)
                    actual_rows.append(dict(rows[-1],probe_price=actual_price,win_at_probe=actual_win,
                        payment_at_probe=(actual_price if math.isinf(lowest) else lowest) if actual_win else None,
                        current=forecast(probe['costs'],beliefs,actual_price,seed=seed),
                        prior=forecast(probe['costs'],beliefs,actual_price,prior=True,seed=seed)))
    return {'rows':rows,'actual_bid_rows':actual_rows,'belief_history':belief_history,
            'actual_bid_summary':{phase:summarise([r for r in actual_rows if phase=='all' or r['phase']==phase])
                       for phase in ('all','early','late')},
            'summary':{phase:summarise([r for r in rows if phase=='all' or r['phase']==phase])
                       for phase in ('all','early','late')}}


def summarise(rows):
    result = {'probes':len(rows),'note':'Same-history costable-trade probes; not all were feasible or bid. Hidden bids are evaluator-only labels.'}
    for model in ('current','prior'):
        def mean(values):
            return statistics.mean(values) if values else None
        payments = [(r[model]['conditional_payment'],r['payment_at_probe']) for r in rows
                    if r['win_at_probe'] and r[model]['conditional_payment'] is not None]
        result[model] = {
            'win_brier':mean([(r[model]['win_probability']-r['win_at_probe'])**2 for r in rows]),
            'sole_brier':mean([(r[model]['sole_probability']-r['sole'])**2 for r in rows]),
            'participation_brier':mean([(p-r['actual_participation'][name])**2 for r in rows
                                       for name,p in r[model]['participation'].items()]),
            'payment_scored':len(payments),
            'payment_relative_mae':mean([abs(p-y)/max(y,1e-9) for p,y in payments])}
    return result
