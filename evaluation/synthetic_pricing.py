"""Controlled pricing/learning experiment, NOT a maritime tournament.

True cost is 100 for an independent job. Competitors' cost estimates are exact.
Agents see public auction outcomes only. Always-competitive scenarios isolate
learning value without sole-bidder revenue. Scheduling is intentionally absent.
"""
import argparse
import json
import math
from pathlib import Path
import random
import statistics
from types import SimpleNamespace

from strategy_agent_joint import Company1, CompanyPriceSearch, CompanyLearnedPrices, RivalBelief
from mable.transport_operation import ScheduleProposal


def simulate(cls,profile,seed,rounds=60):
    company = cls([], 'Candidate')
    company.beliefs = {'A':RivalBelief(),'B':RivalBelief()}
    company.evaluate_awards = lambda trades,*args:ScheduleProposal({},trades,{})
    company.apply_schedules = lambda schedules:None
    vessel = object()
    company.option_costs[0,id(vessel)] = (100,100)
    rng = random.Random(seed)
    records = []
    for round_index in range(rounds):
        company.round_number = round_index+1
        trade = SimpleNamespace(origin_port=SimpleNamespace(name='a'),destination_port=SimpleNamespace(name='b'),
            amount=1,cargo_type='Oil',time=round_index,earliest_pickup=0,latest_pickup=10,
            earliest_drop_off=0,latest_drop_off=20)
        company.snapshot = [{'trade':trade,'costs':{'A':100,'B':100},'bid':None}]
        score,bid = company.price_option(0,vessel,100,100)
        company.snapshot[0]['bid'] = bid
        q = 1.0 if profile=='competitive' or (profile=='switching' and round_index<rounds//2) else .15
        rivals = []
        for name,markup in [('A',1.2),('B',1.5)]:
            present = rng.random() < q
            value = 100*markup*math.exp(rng.gauss(0,.35))
            if present:
                rivals.append((name,value))
        ordered = sorted([('Candidate',bid)]+rivals,key=lambda item:item[1])
        winner = ordered[0][0]
        payment = ordered[1][1] if len(ordered)>1 else bid
        ledger = {name:[] for name in ('Candidate','A','B')}
        contract = SimpleNamespace(trade=trade,payment=payment)
        ledger[winner].append(contract)
        won = winner == 'Candidate'
        records.append({'round':round_index+1,'bid':bid,'won':won,'sole':not rivals,
                        'profit':payment-100 if won else 0})
        company.receive(ledger['Candidate'],ledger)
    return {'seed':seed,'mean_profit':statistics.mean(r['profit'] for r in records),
            'competitive_profit_per_round':sum(r['profit'] for r in records if not r['sole'])/rounds,
            'sole_profit_per_round':sum(r['profit'] for r in records if r['sole'])/rounds,
            'late_mean_bid':statistics.mean(r['bid'] for r in records[rounds//2:]),'records':records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True)
    args = parser.parse_args()
    result = {'scope':'Synthetic independent jobs, exact rival costs, no schedule constraints. Development diagnosis only.',
              'profiles':{}}
    for profile in ('competitive','sparse','switching'):
        results = {name:[simulate(cls,profile,seed) for seed in range(9000,9010)]
                   for name,cls in [('cost_baseline',Company1),('fixed_prices',CompanyPriceSearch),('learned_prices',CompanyLearnedPrices)]}
        deltas = [b['mean_profit']-a['mean_profit'] for a,b in zip(results['fixed_prices'],results['learned_prices'])]
        result['profiles'][profile] = {'runs':results,'summary':{
            name:{field:statistics.mean(r[field] for r in rows) for field in
                  ('mean_profit','competitive_profit_per_round','sole_profit_per_round','late_mean_bid')}
            for name,rows in results.items()},
            'paired_seed_mean_profit_differences':deltas,'mean_difference':statistics.mean(deltas)}
        print(profile,result['profiles'][profile]['summary'],flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)


if __name__ == '__main__':
    main()
