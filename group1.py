"""Team agent: bidding/opponent modelling plus the existing scheduling/cost code.

Ownership boundary: our auction callbacks consume propose_schedules() and
predict_cost(); those two team methods below are preserved unchanged.
Default bidding_policy='cost' keeps experimental pricing out of the submission.
'markup' and 'learned' enable pricing comparisons on the
SAME scheduler. These integrated variants need fresh evaluation: the research
agents used a different temporary scheduler, so their results do not transfer.
"""
import math
import random
import time
from collections import Counter
from mable.cargo_bidding import TradingCompany
from mable.transport_operation import ScheduleProposal, Bid
from loguru import logger


# Opponent-model mathematics: no hidden rival bids or schedules are used.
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
    """Small posterior over effective markup and participation, per opponent.

    Grid: 41 log-markups (factors .25 to 4) x 11 participation probabilities.
    Conditional bid noise has fixed log standard deviation .35. Forgetting
    discounts old evidence once per observed round so behaviour can change.
    Boundary mixing prevents a misspecified cost proxy creating false certainty.
    """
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


class Company1(TradingCompany):
    # Team configuration. Learning runs in shadow mode with cost/markup pricing:
    # it records beliefs but cannot change those bids or the scheduler's choices.
    bidding_policy = 'cost'       # 'cost', 'markup', or experimental 'learned'
    learn_opponents = True
    bidding_soft_seconds = 45.0

    def __init__(self, fleet, name):
        super().__init__(fleet, name)
        self.beliefs = {}         # Fresh state for each independent competition.
        self.snapshot = []        # Public costs and our bid BEFORE the auction.
        self.round_number = 0
        self.diagnostics = Counter()

    def pre_inform(self, trades, time):
        # Future-auction lookahead is not part of this bidding implementation.
        pass

    @staticmethod
    def _valid_bid_cost(value):
        return isinstance(value, (int, float)) and math.isfinite(value) and value > 0

    def _proposal_bid_cost(self, proposal, trade):
        """Read the team's quote; never invent a fallback such as 1000.

        The starter scheduler resets its costs dictionary inside the trade loop.
        If its quote is missing, recover the assigned vessel from its returned
        schedule and call the SAME team estimator. No route or cost formula is
        changed here. Once the scheduler returns all costs this fallback is idle.
        An explicit invalid quote causes abstention, not a silent replacement.
        """
        if trade in proposal.costs:
            return proposal.costs[trade]
        key = trade_key(trade)
        for vessel, schedule in proposal.schedules.items():
            if any(trade_key(task_trade) == key
                   for _, task_trade in schedule.get_simple_schedule()):
                return self.predict_cost(vessel, trade)
        return None

    def inform(self, trades, *args, **kwargs):
        """Ask scheduling for feasible work, then price only that work.

        This integration deliberately leaves plan selection with the scheduler.
        The optional learned policy changes prices, not vessel assignments.
        Costs are currently single monetary quotes; do not interpret them as
        validated standalone/incremental pairs or claim bundle-cost optimisation.
        """
        if self.bidding_policy not in ('cost', 'markup', 'learned'):
            raise ValueError('Unknown bidding_policy')
        deadline = time.monotonic() + self.bidding_soft_seconds
        self.round_number += 1
        counts = Counter(trade_key(t) for t in trades)
        available = [t for t in trades if counts[trade_key(t)] == 1]
        self.diagnostics['duplicate_trades_skipped'] += len(trades) - len(available)
        self.snapshot = [{'trade': t, 'costs': None, 'bid': None} for t in available]
        if not available:
            return []
        # Team-owned call: the soft deadline cannot interrupt a slow scheduler.
        proposal = self.propose_schedules(available)
        by_key = {trade_key(t): t for t in available}
        quotes = {}
        for trade in proposal.scheduled_trades:
            key = trade_key(trade)
            if key not in by_key or key in quotes:
                continue
            cost = self._proposal_bid_cost(proposal, trade)
            if not self._valid_bid_cost(cost):
                self.diagnostics['invalid_cost_abstentions'] += 1
                continue
            quotes[key] = float(cost)

        # Prepare the usable fallback before doing model work. A deadline in
        # prediction returns these bids; it never discards a completed baseline.
        bids = [Bid(amount=cost * (2 if self.bidding_policy == 'markup' else 1),
                    trade=by_key[key]) for key, cost in quotes.items()]
        if self.learn_opponents or self.bidding_policy == 'learned':
            self._snapshot_rival_costs(deadline)
        if self.bidding_policy == 'learned':
            for index, row in enumerate(self.snapshot):
                if time.monotonic() >= deadline:
                    self.diagnostics['pricing_deadline_fallbacks'] += 1
                    break
                key = trade_key(row['trade'])
                if key not in quotes or row['costs'] is None:
                    continue
                cost = quotes[key]
                price = self._model_bid_price(index, row['costs'], cost)
                # Each completed price is bounded independently; remaining bids
                # retain the cost fallback if the soft deadline is reached.
                for bid in bids:
                    if trade_key(bid.trade) == key:
                        bid.amount = price
                        break
        submitted = {trade_key(b.trade): b.amount for b in bids}
        for row in self.snapshot:
            row['bid'] = submitted.get(trade_key(row['trade']))
        self.diagnostics['bids'] += len(bids)
        return bids

    def _snapshot_rival_costs(self, deadline):
        """Approximate rival costs from PUBLIC fleets using the team estimator.

        Known capacity incompatibility means no bid is possible. A failed quote
        or exhausted budget means UNKNOWN, not nonparticipation: skip that entire
        trade's model update. Hidden commitments/schedules are never inspected.
        Markup beliefs absorb both pricing behaviour and cost-proxy error.
        """
        rivals = [c for c in self.headquarters.get_companies() if c.name != self.name]
        for company in rivals:
            if company.name not in self.beliefs:
                self.beliefs[company.name] = RivalBelief()
        for row in self.snapshot:
            if time.monotonic() >= deadline:
                break
            costs = {}
            for company in rivals:
                quotes = []
                unknown = False
                for vessel in company.fleet:
                    if time.monotonic() >= deadline:
                        unknown = True
                        break
                    try:
                        if vessel.capacity(row['trade'].cargo_type) < row['trade'].amount:
                            continue
                        quote = self.predict_cost(vessel, row['trade'])
                        if not self._valid_bid_cost(quote):
                            unknown = True
                            break
                        quotes.append(quote)
                    except (ValueError, TypeError, KeyError, ArithmeticError):
                        unknown = True
                        break
                if unknown:
                    costs = None
                    self.diagnostics['unknown_rival_costs'] += 1
                    break
                costs[company.name] = min(quotes, default=math.inf)
            row['costs'] = costs

    def _model_bid_price(self, index, costs, cost):
        """Compare a small bounded price grid under reverse second-price rules.

        Lowest bid wins; a competitive winner receives the next-lowest bid.
        A sole bidder instead receives its OWN bid. Never assume the awarded
        payment reveals the winner's bid. Reuse the same 32 rival draws for every
        price to reduce sampling noise. This is an approximation, not an optimum.
        The team currently supplies one cost, so all bids lie in [cost, 2*cost].
        """
        rng = random.Random(100003 * self.round_number + index)
        lowest = [min((self.beliefs[n].draw(rng, c) for n, c in costs.items()),
                      default=math.inf) for _ in range(32)]
        def profit(price):
            return sum((price if math.isinf(rival) else rival) - cost
                       for rival in lowest if price < rival) / len(lowest)
        return max((cost * factor for factor in (1, 1.25, 1.5, 2)),
                   key=lambda price: (profit(price), -price))

    def receive(self, contracts, auction_ledger=None, *args, **kwargs):
        # Preserve the team's award scheduling/application path. Learning reads
        # the saved pre-auction features, not the now-changed vessel positions.
        deadline = time.monotonic() + self.bidding_soft_seconds
        trades = [one_contract.trade for one_contract in contracts]
        # No awards means no schedule change. The starter also cannot construct
        # an empty proposal (its costs variable is created inside its loop).
        if trades:
            scheduling_proposal = self.propose_schedules(trades)
            self.apply_schedules(scheduling_proposal.schedules)
            self.diagnostics['unscheduled_awards'] += len(contracts) - len(scheduling_proposal.scheduled_trades)
        if self.learn_opponents and auction_ledger is not None:
            self._update_opponent_beliefs(auction_ledger, deadline)

    def _update_opponent_beliefs(self, auction_ledger, deadline):
        """Learn from censored public outcomes, never from hidden rival bids.

        Missing wins do not prove participation. The likelihood sums over
        unknown participants/price setters and includes sole-rival outcomes.
        Exact own-bid payments may involve ties or our bid setting the price;
        these ambiguous observations are skipped conservatively.
        """
        for belief in self.beliefs.values():
            belief.forget()
        outcomes = {}
        ambiguous = set()
        for name, entries in auction_ledger.items():
            for contract in entries:
                key = trade_key(contract.trade)
                if key in outcomes:
                    ambiguous.add(key)
                outcomes[key] = ('self' if name == self.name else name, contract.payment)
        for row in self.snapshot:
            if time.monotonic() >= deadline:
                self.diagnostics['update_deadline_skips'] += 1
                break
            key = trade_key(row['trade'])
            if row['costs'] is None or key in ambiguous:
                continue
            winner, payment = outcomes.get(key, (None, None))
            if payment is not None and not self._valid_bid_cost(payment):
                continue
            price = payment or 1.0
            stats = {n: self.beliefs[n].predict(c, price) for n, c in row['costs'].items()}
            evidence = outcome_likelihood(stats, winner, row['bid'], payment)
            if evidence is None or evidence <= 0:
                self.diagnostics['ambiguous_updates_skipped'] += 1
                continue
            # Compute all opponents' likelihoods against the SAME pre-update
            # beliefs; updating one first would otherwise bias the next update.
            updates = {}
            for name, cost in row['costs'].items():
                if not math.isfinite(cost):
                    continue
                updates[name] = [outcome_likelihood(
                    dict(stats, **{name: distribution(cost, mu, q, price)}),
                    winner, row['bid'], payment) for mu, q in self.beliefs[name].grid]
            for name, likelihoods in updates.items():
                if self.beliefs[name].update(likelihoods):
                    self.diagnostics['posterior_updates'] += 1

    # TEAM-OWNED SCHEDULING AND COST ESTIMATION BELOW: preserved unchanged.

    def propose_schedules(self, trades):
        schedules = {}
        scheduled_trades = []
        i = 0
        while i < len(trades):
            current_trade = trades[i]
            is_assigned = False
            costs = {}
            j = 0
            while j < len(self._fleet) and not is_assigned:
                current_vessel = self._fleet[j]
                print("idle" + str(current_vessel.get_idle_consumption(10)))
                print("idle" + str(current_vessel.get_ballast_consumption(10,100)))
                current_vessel_schedule = schedules.get(current_vessel, current_vessel.schedule)
                new_schedule = current_vessel_schedule.copy()
                new_schedule.add_transportation(current_trade)
                if new_schedule.verify_schedule():
                    schedules[current_vessel] = new_schedule
                    scheduled_trades.append(current_trade)
                    is_assigned = True
                    costs[current_trade] = self.predict_cost(current_vessel, current_trade)
                j += 1
            i += 1
        return ScheduleProposal(schedules, scheduled_trades, costs)


    def predict_cost(self, vessel, trade):
        loading_time = vessel.get_loading_time(trade.cargo_type, trade.amount)
        loading_cost = vessel.get_cost(vessel.get_loading_consumption(loading_time))
        unloading_cost = vessel.get_cost(vessel.get_unloading_consumption(loading_time))
        distance = self.headquarters.get_network_distance(trade.origin_port, trade.destination_port)
        travel_time = vessel.get_travel_time(distance)
        travel_cost = vessel.get_cost(vessel.get_laden_consumption(travel_time, vessel.speed))
        return loading_cost + unloading_cost + travel_cost
