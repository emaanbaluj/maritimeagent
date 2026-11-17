"""Self-contained coursework candidate. Public MABLE API only.

Temporary append-only cost/scheduling adapter: replace estimate_trade and
evaluate_awards with teammates' implementations before final integration.
Company1 is the robust fallback; CompanyPrior and CompanyLearned are experiments.
"""
import math
import random
import time
from collections import Counter
from mable.cargo_bidding import TradingCompany
from mable.transport_operation import Bid, ScheduleProposal
from mable.simulation_space.universe import OnJourney


def trade_key(trade):
    return (trade.origin_port.name, trade.destination_port.name, trade.cargo_type,
            trade.amount, getattr(trade, 'time', None),
            trade.earliest_pickup, trade.latest_pickup,
            trade.earliest_drop_off, trade.latest_drop_off)


def distribution(cost, mu, q, price):
    """Finite-bid CDF, density, probability of no bid."""
    if not math.isfinite(cost) or cost <= 0:
        return (0.0, 0.0, 1.0)
    if price <= 0:
        return (0.0, 0.0, 1-q)
    z = (math.log(price / cost) - mu) / .35
    return (q * .5 * math.erfc(-z / math.sqrt(2)),
            q * math.exp(-.5*z*z) / (price*.35*math.sqrt(2*math.pi)), 1-q)


def outcome_likelihood(stats, winner, own_bid, payment):
    """Order-statistic likelihood; stats keyed by rival name.

    winner='self', rival name, or None. Exact own-bid payments are ambiguous
    between ties and sole participation: callers skip them conservatively.
    Rival ties have probability zero under this continuous approximation.
    """
    if winner is None:
        return math.prod(s[2] for s in stats.values()) if own_bid is None else 0.0
    if payment is None or payment <= 0:
        return 0.0
    if own_bid is not None and math.isclose(payment, own_bid, rel_tol=1e-9, abs_tol=1e-8):
        return None
    if winner == 'self':
        if own_bid is None or payment < own_bid:
            return 0.0
        return sum(s[1] * math.prod(1-t[0] for n,t in stats.items() if n != name)
                   for name,s in stats.items())
    if winner not in stats or (own_bid is not None and payment > own_bid):
        return 0.0
    others = {n:s for n,s in stats.items() if n != winner}
    second_price = stats[winner][0] * sum(s[1] * math.prod(1-t[0] for n,t in others.items() if n != name)
                                          for name,s in others.items())
    sole = stats[winner][1] * math.prod(s[2] for s in others.values()) if own_bid is None else 0
    return second_price + sole


class RivalBelief:
    def __init__(self):
        self.grid = [(math.log(.25) + i*math.log(16)/40, .05+.09*j) for i in range(41) for j in range(11)]
        weights = [math.exp(-.5*((m-.1)/.5)**2)*q*(1-q) for m,q in self.grid]
        total = sum(weights)
        self.prior = [w/total for w in weights]
        self.weights = self.prior[:]

    def forget(self):
        # Once per round: tempered evidence relative to the prior.
        weights = [p*(max(w/p, 1e-250)**.95) for p,w in zip(self.prior,self.weights)]
        total = sum(weights)
        self.weights = [w/total for w in weights]

    def predict(self, cost, price):
        triples = [distribution(cost,m,q,price) for m,q in self.grid]
        return tuple(sum(w*s[i] for w,s in zip(self.weights,triples)) for i in range(3))

    def update(self, likelihoods, power=1.0):
        weights = [w*max(0,l)**power for w,l in zip(self.weights,likelihoods)]
        total = sum(weights)
        if not math.isfinite(total) or total <= 1e-250:
            return False
        self.weights = [w/total for w in weights]
        boundary = sum(w for (m,q),w in zip(self.grid,self.weights)
                       if m <= self.grid[0][0]+1e-10 or m >= self.grid[-1][0]-1e-10)
        if boundary > .25:
            self.weights = [.5*w+.5*p for w,p in zip(self.weights,self.prior)]
        return True

    def draw(self, rng, cost):
        if not math.isfinite(cost) or cost <= 0:
            return math.inf
        mu,q = rng.choices(self.grid, weights=self.weights, k=1)[0]
        return cost*math.exp(mu+rng.gauss(0,.35)) if rng.random() < q else math.inf


class CompanyRobust(TradingCompany):
    blend = .75
    model_mode = 'none'
    price_multiplier = 1.0
    optimise_prices = False
    minimum_expected_margin = 0.0
    update_power = 1.0

    def __init__(self, fleet, name):
        super().__init__(fleet, name)
        self.beliefs = {}
        self.snapshot = []
        self.assignment = {}
        self.diagnostics = Counter()
        self.round_number = 0
        self.learning_history = []
        self.option_costs = {}

    def pre_inform(self, trades, time):
        # Lookahead deliberately deferred; do not use future outcomes.
        pass

    def estimate_trade(self, vessel, trade, schedule=None):
        """Append-only proxy: handling + ballast + laden + added waiting.

        standalone excludes bundle repositioning savings; incremental starts at
        the end of the provisional schedule. Existing route costs are not charged.
        """
        if trade.amount > vessel.capacity(trade.cargo_type):
            return None
        schedule = vessel.schedule if schedule is None else schedule
        def endpoint(s):
            tasks = s.get_simple_schedule() if s is not None else []
            if tasks:
                kind, last = tasks[-1]
                return last.destination_port if kind == 'DROP_OFF' else last.origin_port
            location = vessel.location
            return getattr(location, 'destination', location)
        distance = self.headquarters.get_network_distance(trade.origin_port, trade.destination_port)
        handling = vessel.get_loading_time(trade.cargo_type, trade.amount)
        sailing = vessel.get_travel_time(distance)
        base = vessel.get_cost(vessel.get_loading_consumption(handling)
                              + vessel.get_unloading_consumption(handling)
                              + vessel.get_laden_consumption(sailing, vessel.speed))
        def quote(s):
            ballast = vessel.get_travel_time(self.headquarters.get_network_distance(endpoint(s),trade.origin_port))
            ready = max(self.headquarters.current_time, s.completion_time()) if s is not None else self.headquarters.current_time
            pickup = max(ready+ballast, trade.earliest_pickup or 0)
            delivery = max(pickup+handling+sailing, trade.earliest_drop_off or 0)
            waiting = pickup-(ready+ballast) + delivery-(pickup+handling+sailing)
            return base+vessel.get_cost(vessel.get_ballast_consumption(ballast,vessel.speed)
                                       + vessel.get_idle_consumption(waiting))
        standalone, incremental = quote(None), quote(schedule)
        if not all(math.isfinite(x) and x > 0 for x in (standalone,incremental)):
            return None
        return standalone, incremental

    def evaluate_awards(self, trades, deadline, preferred=None):
        schedules, selected, costs = {}, [], {}
        for trade in trades:
            if time.monotonic() >= deadline:
                break
            key = trade_key(trade)
            vessels = list(self.fleet)
            if preferred and key in preferred:
                vessel = preferred[key]
                vessels = [vessel] + [v for v in vessels if v is not vessel]
            for vessel in vessels:
                current = schedules.get(vessel, vessel.schedule)
                proposal = current.copy()
                proposal.add_transportation(trade)
                if proposal.verify_schedule():
                    estimate = self.estimate_trade(vessel,trade,current)
                    if estimate is None:
                        continue
                    schedules[vessel] = proposal
                    selected.append(trade)
                    costs[trade] = estimate[1]
                    break
        return ScheduleProposal(schedules,selected,costs)

    def market_score(self, index, cost, bid):
        if self.model_mode == 'none':
            return -cost
        rng = random.Random(100003*self.round_number + index)
        profits = []
        rival_costs = self.snapshot[index]['costs']
        if rival_costs is None:
            return -cost
        for _ in range(32):
            rival = min((self.beliefs[n].draw(rng,c) for n,c in rival_costs.items()),default=math.inf)
            profits.append((bid if math.isinf(rival) else rival)-cost if bid < rival else 0)
        return sum(profits)/len(profits)

    def candidate_plans(self, trades, deadline, use_predictions=True):
        # At most one newly bid trade per vessel: every award subset preserves
        # the same assignment without depending on another newly won contract.
        options = []
        for index,trade in enumerate(trades):
            for vessel in self.fleet:
                if time.monotonic() >= deadline:
                    return sorted(options,key=lambda x:x[0],reverse=True)
                # Reapplying an underway schedule resets the current travel
                # event's start time in the coursework wheel. Its fuel observer
                # then charges the full distance over the shortened duration.
                # Laden ArrivalEvents do not expose an OnJourney location.
                # Defer all new work until the existing schedule is complete.
                if (isinstance(getattr(vessel,'location',None), OnJourney)
                        or getattr(vessel,'has_next_event',lambda:False)()):
                    continue
                estimate = self.estimate_trade(vessel,trade)
                if estimate is not None:
                    standalone, incremental = estimate
                    if incremental > 2*standalone:
                        continue
                    bid = max(incremental, min(2*standalone, self.price_multiplier*(self.blend*standalone+(1-self.blend)*incremental)))
                    self.option_costs[index,id(vessel)] = (standalone,incremental)
                    score = self.market_score(index,incremental,bid) if use_predictions else -incremental
                    options.append((score, index, vessel, bid))
        return sorted(options,key=lambda x:x[0],reverse=True)

    def price_option(self, index, vessel, cost, baseline):
        """Bounded price candidates with common random draws across prices.

        Bid at least estimated incremental cost; cap at twice standalone cost.
        The margin threshold is an engineering ablation, not an optimality claim.
        """
        if not self.optimise_prices:
            return self.market_score(index,cost,baseline),baseline
        standalone,_ = self.option_costs[index,id(vessel)]
        prices = sorted({max(cost,min(2*standalone,factor*baseline))
                         for factor in (1.0,1.25,1.5,2.0)})
        return max(((self.market_score(index,cost,price),price) for price in prices),
                   key=lambda item:(item[0],-item[1]))

    def select_options(self, options, available, deadline):
        bids, used, assignments = [], set(), {}
        for _,index,vessel,bid in options:
            trade = available[index]
            if vessel in used or trade_key(trade) in assignments:
                continue
            if time.monotonic() >= deadline:
                break
            schedule = vessel.schedule
            schedule.add_transportation(trade)
            if not schedule.verify_schedule():
                continue
            used.add(vessel)
            assignments[trade_key(trade)] = vessel
            bids.append(Bid(amount=bid,trade=trade))
        return bids,assignments

    def inform(self, trades, *args, **kwargs):
        start = time.monotonic()
        deadline = start+45
        self.round_number += 1
        self.assignment = {}
        self.snapshot = []
        self.option_costs = {}
        # Duplicates cannot safely be identified through MABLE's equality-based
        # trade lookup: abstain and skip updates for all ambiguous signatures.
        counts = Counter(trade_key(t) for t in trades)
        available = [t for t in trades if counts[trade_key(t)] == 1]
        self.diagnostics['duplicate_trades_skipped'] += len(trades)-len(available)
        self.snapshot = [{'trade':t,'costs':None,'bid':None} for t in available]
        base_options = self.candidate_plans(available,start+10,use_predictions=False)
        for negative_cost,index,vessel,bid in base_options:
            row = self.snapshot[index]
            cost = -negative_cost
            if 'probe_cost' not in row or cost < row['probe_cost']:
                row.update(probe_cost=cost,probe_bid=bid)
        bids,self.assignment = self.select_options(base_options,available,start+15)
        rivals = []
        if self.model_mode != 'none':
            rivals = [c for c in self.headquarters.get_companies() if c.name != self.name]
            for company in rivals:
                self.beliefs.setdefault(company.name,RivalBelief())
        for index,trade in enumerate(available):
            costs = {}
            for company in rivals:
                quotes = [self.estimate_trade(v,trade) for v in company.fleet
                          if time.monotonic() < start+25]
                if len(quotes) != len(company.fleet):
                    costs = None
                    self.diagnostics['unknown_rival_costs'] += 1
                    break
                costs[company.name] = min((q[0] for q in quotes if q),default=math.inf)
            self.snapshot[index]['costs'] = costs
        if self.model_mode != 'none' and time.monotonic() < start+30:
            options = []
            for negative_cost,index,vessel,bid in base_options:
                if time.monotonic() >= start+35:
                    break
                score,price = self.price_option(index,vessel,-negative_cost,bid)
                options.append((score,index,vessel,price))
            if len(options) == len(base_options):
                if self.minimum_expected_margin > 0:
                    before = len(options)
                    options = [option for option in options if option[0] >= self.minimum_expected_margin*self.option_costs[option[1],id(option[2])][1]]
                    self.diagnostics['low_margin_options_skipped'] += before-len(options)
                learned_bids,assignment = self.select_options(sorted(options,key=lambda x:x[0],reverse=True),available,deadline-2)
                if time.monotonic() < deadline-2:
                    bids,self.assignment = learned_bids,assignment
                else:
                    self.diagnostics['deadline_fallbacks'] += 1
        submitted = {trade_key(b.trade):b.amount for b in bids}
        for row in self.snapshot:
            row['bid'] = submitted.get(trade_key(row['trade']))
        self.diagnostics['bids'] += len(bids)
        return bids

    def receive(self, contracts, auction_ledger=None, *args, **kwargs):
        deadline = time.monotonic()+45
        plan = self.evaluate_awards([c.trade for c in contracts],deadline,self.assignment)
        self.apply_schedules(plan.schedules)
        self.diagnostics['unscheduled_awards'] += len(contracts)-len(plan.scheduled_trades)
        self.learning_history.append({'round':self.round_number,'bids':sum(r['bid'] is not None for r in self.snapshot),
                                      'awards':len(contracts),'payment':sum(c.payment for c in contracts),
                                      'updates_before':self.diagnostics['posterior_updates']})
        if self.model_mode != 'learned' or auction_ledger is None:
            return
        for belief in self.beliefs.values():
            belief.forget()
        outcomes = {}
        for name, entries in auction_ledger.items():
            for contract in entries:
                outcomes[trade_key(contract.trade)] = ('self' if name == self.name else name,contract.payment)
        for row in self.snapshot:
            if time.monotonic() >= deadline-2:
                self.diagnostics['update_deadline_skips'] += 1
                break
            if row['costs'] is None:
                continue
            winner,payment = outcomes.get(trade_key(row['trade']),(None,None))
            price = payment or 1.0
            stats = {n:self.beliefs[n].predict(cost,price) for n,cost in row['costs'].items()}
            evidence = outcome_likelihood(stats,winner,row['bid'],payment)
            if evidence is None or evidence <= 0:
                self.diagnostics['ambiguous_updates_skipped'] += 1
                continue
            updates = {}
            for name,cost in row['costs'].items():
                if not math.isfinite(cost):
                    continue
                updates[name] = [outcome_likelihood(dict(stats,**{name:distribution(cost,m,q,price)}),
                                                    winner,row['bid'],payment)
                                 for m,q in self.beliefs[name].grid]
            for name,likelihoods in updates.items():
                if self.beliefs[name].update(likelihoods,self.update_power):
                    self.diagnostics['posterior_updates'] += 1
        self.learning_history[-1]['updates_after'] = self.diagnostics['posterior_updates']


class CompanyHalf(CompanyRobust):
    blend = .5


class CompanyStandalone(CompanyRobust):
    blend = 1.0


class CompanyPrior(CompanyRobust):
    model_mode = 'prior'


class CompanyLearned(CompanyRobust):
    model_mode = 'learned'


class CompanySlow(CompanyLearned):
    update_power = .25


class CompanyMargin(CompanyPrior):
    price_multiplier = 1.25


class CompanyPriceSearch(CompanyPrior):
    optimise_prices = True


class CompanySelective(CompanyPriceSearch):
    minimum_expected_margin = .05


class CompanyLearnedPrices(CompanyPriceSearch):
    """Learning/price interaction ablation; identical price grid and scheduler."""
    model_mode = 'learned'


class CompanyMarkupControl(CompanyRobust):
    """No-opponent control: capped 2x pricing, rank quoted bid minus cost.

    This is a strong simple benchmark, not a claim that every bid will win.
    """
    price_multiplier = 2.0

    def select_options(self, options, available, deadline):
        ranked = sorted(options,key=lambda option:option[3]+option[0],reverse=True)
        return super().select_options(ranked,available,deadline)


class Company1(CompanyLearnedPrices):
    pass
