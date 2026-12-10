"""Team agent: bidding plus the existing scheduling/cost code.

Ownership boundary: inform() bids on the trades the pre-auction planner fits
(propose_schedules()) and prices each one with the cost-estimation methods
(_standalone_trade_cost and the route cost model).

Bidding: every trade the scheduler can fit is bid at its verified cost, with no
markup. Auctions are second-price, so the payment is set by the next-lowest bid:
a markup cannot raise what we are paid, it only loses trades. (A Bayesian model
that chose markups was tested, gave no gain, and was removed: see git history.)

Opponent model (OpponentModel, bottom of file): learns from public auction
results whether a reserve agent exists and what each rival is like. It values
each offered trade (expected payment and win chance), so the pre-auction planner
prefers the plan with the most expected profit. It never changes a bid.
"""
import math
import random
import time
from collections import Counter
from dataclasses import dataclass
from time import perf_counter
from mable.cargo_bidding import TradingCompany
from mable.transport_operation import ScheduleProposal, Bid
from mable.event_management import CargoTransferEvent
from mable.simulation_space.universe import OnJourney
from loguru import logger


def trade_key(trade):
    return (trade.origin_port.name, trade.destination_port.name, trade.cargo_type,
            trade.amount, getattr(trade, 'time', None),
            trade.earliest_pickup, trade.latest_pickup,
            trade.earliest_drop_off, trade.latest_drop_off)


class Company1(TradingCompany):
    bidding_soft_seconds = 45.0
    opponent_learning = True    # learn rival beliefs from auction results (False: beliefs stay at their priors)
    rank_by_value = True        # the pre-auction planner prefers plans with more expected profit (False: most trades)

    def __init__(self, fleet, name):
        super().__init__(fleet, name)
        self.diagnostics = Counter()
        # Give the post-auction planner 75% of its default time budget, keeping
        # a margin under the simulator's callback timeout for overhead and a
        # possibly slower tournament machine. Fractions scale with the timeout,
        # including short tests; the teammate's planner algorithm is unchanged.
        planner_defaults = PostAuctionSettings()
        self._post_auction = PostAuctionPlanner(PostAuctionSettings(
            search_fraction=0.75 * planner_defaults.search_fraction,
            finalise_fraction=0.75 * planner_defaults.finalise_fraction))
        # PRE-AUCTION: independent search state; does not change live vessel schedules.
        self._pre_auction = PreAuctionPlanner()
        self.model = OpponentModel(self, learning=self.opponent_learning)
        self.belief_trace = self.model.trace    # one row per month (read by the local test harness)

    def pre_inform(self, trades, time):
        # Future-auction lookahead is not part of the bidding implementation.
        # Post-auction positioning uses the announced trades to choose between near-equal plans, but the trades are never scheduled.
        self._post_auction.record_forecast(trades, time)

    @staticmethod
    def _valid_bid_cost(value):
        return isinstance(value, (int, float)) and math.isfinite(value) and value > 0

    def _proposal_bid_cost(self, proposal, trade):
        """Price a job without assuming other newly offered jobs will be won.

        Proposal costs are sequential bundle deltas, not independent quotes.
        Keep the proposed vessel and relative task order, but remove every OTHER
        new job when checking this bid. Existing commitments remain in place.
        The resulting cost floor uses the team's standalone estimator and route
        cost model, including its schedule-reissue surcharge. No team-owned cost
        formula or route search is changed. Invalid singleton plans abstain.
        """
        bundle_cost = proposal.costs.get(trade)
        if bundle_cost is not None and (
                not isinstance(bundle_cost, (int, float))
                or not math.isfinite(bundle_cost) or bundle_cost < 0):
            return None
        key = trade_key(trade)
        for vessel, schedule in proposal.schedules.items():
            if any(trade_key(task_trade) == key
                   for _, task_trade in schedule.get_simple_schedule()):
                independent = self._independent_bid_cost(vessel, trade, schedule)
                if not self._valid_bid_cost(independent):
                    return None
                quote = max(independent, bundle_cost or 0.0)
                if bundle_cost is not None and quote > bundle_cost:
                    self.diagnostics['bundle_cost_floors_raised'] += 1
                return quote
        return None

    def _independent_bid_cost(self, vessel, trade, proposed_schedule):
        """Verify and cost the singleton projection on a COPY of our schedule.

        This removes the reproduced dependency on another new job's repositioning.
        It is not a proof of profitability for every award subset: estimates and
        the post-auction planner can still differ. No live schedule is applied.
        """
        try:
            current = vessel.schedule
            existing = {trade_key(t) for _, t in current.get_simple_schedule()}
            key = trade_key(trade)
            if key in existing:
                return None  # Never bid again for an existing commitment.
            projected = [(kind, t) for kind, t in proposed_schedule.get_simple_schedule()
                         if trade_key(t) in existing or trade_key(t) == key]
            pickups = [i + 1 for i, (kind, t) in enumerate(projected)
                       if kind == 'PICK_UP' and trade_key(t) == key]
            drops = [i + 1 for i, (kind, t) in enumerate(projected)
                     if kind == 'DROP_OFF' and trade_key(t) == key]
            if len(pickups) != 1 or len(drops) != 1 or pickups[0] >= drops[0]:
                return None
            singleton = current.copy()
            # MABLE's drop-off index refers to the schedule before pickup was
            # inserted; hence the -1 relative to the final projected task order.
            singleton.add_transportation(trade, pickups[0], drops[0] - 1)
            if not singleton.verify_schedule():
                return None
            signature = lambda tasks: [(kind, trade_key(t)) for kind, t in tasks]
            if signature(singleton.get_simple_schedule()) != signature(projected):
                return None
            context = RouteContext(self.headquarters, self.headquarters.current_time)
            state = snapshot_vessel(0, vessel, context)
            base = simulate_route(state, state.tasks, context)
            alone = simulate_route(state, tuple(Task(t, kind == 'PICK_UP')
                                                for kind, t in projected), context)
            standalone = self._standalone_trade_cost(vessel, trade)
            if base is None or alone is None or not self._valid_bid_cost(standalone):
                return None
            incremental = (alone.cost - base.cost
                           - state.idle_rate * (alone.end_time - base.end_time)
                           + state.reissue_surcharge)
            if not math.isfinite(incremental):
                return None
            return max(standalone, incremental)
        except (ValueError, TypeError, KeyError, AttributeError, ArithmeticError):
            self.diagnostics['singleton_quote_failures'] += 1
            return None

    def inform(self, trades, *args, **kwargs):
        """Ask scheduling for feasible work, then bid each trade at its verified cost.

        This integration deliberately leaves plan selection with the scheduler.
        Proposal bundle deltas are floored by verified singleton costs before
        pricing. This prevents relying on repositioning by another NEW award.
        """
        deadline = time.monotonic() + self.bidding_soft_seconds
        counts = Counter(trade_key(t) for t in trades)
        available = [t for t in trades if counts[trade_key(t)] == 1]
        self.diagnostics['duplicate_trades_skipped'] += len(trades) - len(available)
        if not available:
            return []
        self._prepare_opponent_model(trades, available, deadline)
        # Team-owned call: the soft deadline cannot interrupt a slow scheduler.
        proposal = self.propose_schedules(available)
        if self._pre_auction.trade_values:
            self.diagnostics['value_ranked_months'] += 1
            self.diagnostics['value_plan_changed'] += self._pre_auction.last_value_changed
        by_key = {trade_key(t): t for t in available}
        quotes = {}
        for trade in proposal.scheduled_trades:
            if time.monotonic() >= deadline:
                self.diagnostics['quote_deadline_abstentions'] += 1
                break  # Never fall back to an unchecked bundle-dependent bid.
            key = trade_key(trade)
            if key not in by_key or key in quotes:
                continue
            cost = self._proposal_bid_cost(proposal, trade)
            if not self._valid_bid_cost(cost):
                self.diagnostics['invalid_cost_abstentions'] += 1
                continue
            quotes[key] = float(cost)

        bids = [Bid(amount=cost, trade=by_key[key]) for key, cost in quotes.items()]
        # After the auction the model compares payments with our bids (reserve detection, stay-out learning).
        self.model.our_bid = dict(quotes)
        self.diagnostics['bids'] += len(bids)
        return bids

    def _prepare_opponent_model(self, trades, available, deadline):
        """Before planning: the model's pre-auction step (sees every offered trade, for learning).

        With rank_by_value, also hand the planner each trade's expected revenue and win chance,
        so it prefers plans with more expected profit. Values assume the reserve agent bids 10,000,
        so they are off once it is proved absent. Any error: the planner ranks by trade count as
        before. Bids are our cost either way.
        """
        self._pre_auction.trade_values = None
        try:
            self.model.pre_auction(trades, deadline)
        except Exception:
            self.diagnostics['opponent_model_errors'] += 1
            return
        if self.rank_by_value and self.model.reserve != 'absent':
            try:
                budget = min(deadline, time.monotonic() + VALUE_SECONDS)
                self._pre_auction.trade_values = self.model.trade_values(available, budget)
            except Exception:
                self.diagnostics['opponent_model_errors'] += 1
                self._pre_auction.trade_values = None

    def receive(self, contracts, auction_ledger=None, *args, **kwargs):
        # Post-auction scheduling: schedule the contracts actually won around the existing commitments and
        # apply only verified schedules (see PostAuctionPlanner.receive).
        self._post_auction.receive(self, contracts)
        self.diagnostics['unscheduled_awards'] += len(self._post_auction.last_result.unscheduled)
        # Opponent model: learn from this auction's public results (winner and payment per trade).
        if auction_ledger is not None:
            try:
                self.model.post_auction(auction_ledger)
            except Exception:
                self.diagnostics['opponent_model_errors'] += 1

    # ------------------------------------------------------------------
    # Scheduling (pre-auction planner) and cost estimation (team-owned)
    # ------------------------------------------------------------------

    def propose_schedules(self, trades):
        return self._pre_auction.propose_schedules(self, trades)

    def _vessel_ready_location(self, vessel):
        """Port the vessel is treated as starting from for remaining work."""
        location = vessel.location
        return getattr(location, 'destination', location)

    def _travel_fuel(self, vessel, origin, destination, laden):
        distance = self.headquarters.get_network_distance(origin, destination)
        if distance is None or not math.isfinite(distance):
            return None, None
        travel_time = vessel.get_travel_time(distance)
        if not math.isfinite(travel_time) or travel_time < 0:
            return None, None
        if laden:
            fuel = vessel.get_laden_consumption(travel_time, vessel.speed)
        else:
            fuel = vessel.get_ballast_consumption(travel_time, vessel.speed)
        return travel_time, fuel

    def schedule_operating_cost(self, vessel, schedule):
        """Monetary fuel cost of executing the remaining schedule from now.

        Walks pick-up / drop-off tasks in order and charges:
        ballast or laden repositioning, idle waiting for time windows,
        loading and unloading. Empty / missing schedules cost 0.
        """
        if schedule is None:
            return 0.0
        tasks = [task for task in schedule.get_simple_schedule() if task is not None]
        if not tasks:
            return 0.0

        location = self._vessel_ready_location(vessel)
        time = float(self.headquarters.current_time)
        cargo_on_board = 0.0
        total_fuel = 0.0

        for kind, trade in tasks:
            if kind == 'PICK_UP':
                travel_time, fuel = self._travel_fuel(
                    vessel, location, trade.origin_port, laden=cargo_on_board > 0)
                if travel_time is None:
                    return math.inf
                total_fuel += fuel
                time += travel_time
                location = trade.origin_port

                earliest = trade.earliest_pickup or 0
                if time < earliest:
                    wait = earliest - time
                    total_fuel += vessel.get_idle_consumption(wait)
                    time = earliest

                load_time = vessel.get_loading_time(trade.cargo_type, trade.amount)
                total_fuel += vessel.get_loading_consumption(load_time)
                time += load_time
                cargo_on_board += trade.amount
            else:
                travel_time, fuel = self._travel_fuel(
                    vessel, location, trade.destination_port, laden=cargo_on_board > 0)
                if travel_time is None:
                    return math.inf
                total_fuel += fuel
                time += travel_time
                location = trade.destination_port

                earliest = trade.earliest_drop_off or 0
                if time < earliest:
                    wait = earliest - time
                    total_fuel += vessel.get_idle_consumption(wait)
                    time = earliest

                unload_time = vessel.get_loading_time(trade.cargo_type, trade.amount)
                total_fuel += vessel.get_unloading_consumption(unload_time)
                time += unload_time
                cargo_on_board = max(0.0, cargo_on_board - trade.amount)

        cost = vessel.get_cost(total_fuel)
        return cost if math.isfinite(cost) else math.inf

    def estimate_trade(self, vessel, trade, schedule=None):
        """Return (standalone, incremental) monetary costs, or None if infeasible.

        standalone: cost of only this trade from the vessel's ready location
        (no existing commitments).
        incremental / marginal: extra cost of executing schedule-with-trade
        versus the existing schedule. If schedule is None, the vessel's current
        schedule is used.
        """
        try:
            if trade.amount > vessel.capacity(trade.cargo_type):
                return None
        except (TypeError, ValueError, KeyError, AttributeError):
            return None

        base_schedule = vessel.schedule if schedule is None else schedule
        try:
            standalone = self._standalone_trade_cost(vessel, trade)
            if standalone is None:
                return None

            with_trade = base_schedule.copy()
            with_trade.add_transportation(trade)
            if not with_trade.verify_schedule():
                return None

            base_cost = self.schedule_operating_cost(vessel, base_schedule)
            new_cost = self.schedule_operating_cost(vessel, with_trade)
            if not (math.isfinite(base_cost) and math.isfinite(new_cost)):
                return None
            incremental = new_cost - base_cost
            # Tiny non-positive deltas from shared structure / noise: keep a
            # positive quote so bidding never sees a free or negative job.
            if incremental <= 0:
                incremental = max(standalone * 1e-9, 1e-9)
            if not (math.isfinite(standalone) and standalone > 0
                    and math.isfinite(incremental) and incremental > 0):
                return None
            return standalone, incremental
        except (TypeError, ValueError, KeyError, AttributeError, ArithmeticError):
            return None

    def _standalone_trade_cost(self, vessel, trade):
        """Cost of performing only this trade from the vessel ready location."""
        location = self._vessel_ready_location(vessel)
        time = float(self.headquarters.current_time)
        total_fuel = 0.0

        travel_time, fuel = self._travel_fuel(
            vessel, location, trade.origin_port, laden=False)
        if travel_time is None:
            return None
        total_fuel += fuel
        time += travel_time

        earliest_pu = trade.earliest_pickup or 0
        if time < earliest_pu:
            wait = earliest_pu - time
            total_fuel += vessel.get_idle_consumption(wait)
            time = earliest_pu

        load_time = vessel.get_loading_time(trade.cargo_type, trade.amount)
        total_fuel += vessel.get_loading_consumption(load_time)
        time += load_time

        travel_time, fuel = self._travel_fuel(
            vessel, trade.origin_port, trade.destination_port, laden=True)
        if travel_time is None:
            return None
        total_fuel += fuel
        time += travel_time

        earliest_do = trade.earliest_drop_off or 0
        if time < earliest_do:
            wait = earliest_do - time
            total_fuel += vessel.get_idle_consumption(wait)
            time = earliest_do

        unload_time = vessel.get_loading_time(trade.cargo_type, trade.amount)
        total_fuel += vessel.get_unloading_consumption(unload_time)

        cost = vessel.get_cost(total_fuel)
        if not (math.isfinite(cost) and cost > 0):
            return None
        return cost

    def predict_cost(self, vessel, trade, schedule=None):
        """Single monetary quote for a trade (incremental / marginal cost).

        Used by ScheduleProposal.costs.
        If vessel is None, returns None (caller should abstain).
        """
        if vessel is None:
            return None
        estimate = self.estimate_trade(vessel, trade, schedule=schedule)
        if estimate is None:
            return None
        return estimate[1]


# ======================================================================================================
# POST-AUCTION SCHEDULING (Company1.receive)
#
# Schedules the contracts actually won around the commitments already in the vessels' schedules.
# Priorities: (1) fulfil every award, (2) lowest additional operating cost, (3) positioning for the
# auction announced in pre_inform (near-ties only), (4) apply only MABLE-verified schedules, keeping
# the best verified plan queued throughout, so a timeout or an error never leaves us without a plan.
# Existing commitments are never moved or reordered, and nothing is inserted before the first task of
# a non-empty schedule (the leg in progress). Design notes: docs/post_auction_scheduling.md
# ======================================================================================================


# POST-AUCTION: SETTINGS

@dataclass(frozen=True)
class PostAuctionSettings:
    """Search limits and selection tolerances. All searches are bounded by time and evaluations."""
    search_fraction: float = 0.6         # no new construction starts after this share of the callback timeout
    finalise_fraction: float = 0.8       # nothing is published after this share of the callback timeout
    max_evaluations: int = 100_000       # route simulations per receive() call (Stage B only)
    num_orderings: int = 8               # multi-start orderings, including receipt order and the dynamic one
    positioning_rel_tol: float = 0.005   # near-tie window for positioning: share of the best cost (or income) ...
    positioning_abs_tol: float = 1.0     # ... but at least this much
    seed: int = 0                        # shuffled orderings use Random(seed + int(current time))
    timeout_seconds: float | None = None  # None: the simulation's global_agent_timeout


# POST-AUCTION: AWARD BOOK

def _window(trade):
    """(earliest pickup, latest pickup, earliest drop-off, latest drop-off); None means unbounded.
    Plain trades have no window, as in MABLE's own TimeWindowTrade conversion."""
    time_window = getattr(trade, "time_window", None)
    return tuple(time_window) if time_window is not None else (None, None, None, None)


class AwardBook:
    """Every contract won and not yet delivered, so awards that could not be placed (or that MABLE did not
    install) are retried at the next receive(). Trades with identical attributes count as one (MABLE equality)."""

    def __init__(self):
        self._contracts = {}  # trade -> Contract, in receipt order

    def record(self, contracts):
        for contract in contracts:
            self._contracts.setdefault(contract.trade, contract)

    def outstanding(self, fleet, now):
        """Returns (awards to schedule now, awards whose drop-off window has closed). Delivered awards are forgotten."""
        delivered = {}
        scheduled = {}
        for vessel in fleet:
            for event in vessel.journey_log:
                if isinstance(event, CargoTransferEvent) and event.is_drop_off:
                    delivered[event.trade] = True
            for trade in vessel.schedule.get_scheduled_trades():
                scheduled[trade] = True
        open_awards, expired = [], []
        for trade, contract in list(self._contracts.items()):
            latest_drop_off = _window(trade)[3]
            if trade in delivered:
                del self._contracts[trade]
            elif trade in scheduled:
                continue
            elif latest_drop_off is not None and latest_drop_off < now:
                expired.append(contract)
                del self._contracts[trade]
            else:
                open_awards.append(contract)
        return open_awards, expired


# POST-AUCTION: FLEET SNAPSHOT

@dataclass(frozen=True, slots=True)
class Task:
    """One schedule operation: pick up a trade at its origin or drop it off at its destination."""
    trade: object
    is_pickup: bool

    @property
    def port(self):
        return self.trade.origin_port if self.is_pickup else self.trade.destination_port


@dataclass(frozen=True)
class Anchor:
    """Start of the route model: the vessel is at, or left, `port` at `time`. If `handling_start` is set, the
    cargo operation of task 1 already started at that time."""
    port: object
    time: float
    handling_start: float | None = None


@dataclass(frozen=True, eq=False)
class VesselState:
    """Read-only view of one vessel at the time of receive()."""
    vessel: object
    index: int
    tasks: tuple              # live schedule as Tasks, in order
    hold: dict                # cargo type -> current load
    capacity: dict            # cargo type -> capacity
    anchor: Anchor
    status: str               # idle | waiting | sailing | handling
    idle_rate: float          # idle fuel cost per hour
    reissue_surcharge: float  # extra fuel cost MABLE bills if this vessel's schedule is replaced now

    def can_carry(self, trade):
        return trade.cargo_type in self.capacity and trade.amount <= self.capacity[trade.cargo_type]


def _has_load(hold):
    return any(amount > 0 for amount in hold.values())


def _travel_cost(vessel, distance, duration, laden):
    """Fuel cost of covering `distance` in `duration` hours, billed like MABLE's metrics (speed = distance/duration)."""
    if duration <= 0:
        return 0.0
    speed = distance / duration
    if laden:
        return vessel.get_cost(vessel.get_laden_consumption(duration, speed))
    return vessel.get_cost(vessel.get_ballast_consumption(duration, speed))


def _anchor_and_surcharge(vessel, schedule, tasks, hold, ctx):
    """Route start, status and re-issue surcharge of a vessel (behaviour verified on MABLE 0.0.13.post3).

    Replacing a schedule regenerates the pending event from the schedule head. MABLE positions a sailing vessel
    at its journey's origin, so the whole leg is re-sailed in the remaining time (faster, more fuel) and the
    elapsed part of the leg is billed as idle. A waiting vessel costs nothing extra; a vessel handling cargo has
    the elapsed handling time re-billed as idle."""
    now = ctx.now
    location = vessel.location
    log = vessel.journey_log
    if not tasks:
        if isinstance(location, OnJourney):  # not expected with an empty schedule: assume it completes the journey
            arrival = location.start_time + vessel.get_travel_time(ctx.distance(location.origin, location.destination))
            return Anchor(location.destination, max(now, arrival)), "sailing", 0.0
        return Anchor(location, now), "idle", 0.0
    first = tasks[0]
    if 1 not in schedule.get_insertion_points():
        # Task 1's cargo operation is in progress; it started at the last logged event (the arrival).
        started = log[-1].time
        transfer_time = vessel.get_loading_time(first.trade.cargo_type, first.trade.amount)
        elapsed = min(max(now - started, 0.0), transfer_time)
        if first.is_pickup:
            operation = vessel.get_loading_consumption(elapsed)
        else:
            operation = vessel.get_unloading_consumption(elapsed)
        surcharge = vessel.get_cost(vessel.get_idle_consumption(elapsed)) - vessel.get_cost(operation)
        return Anchor(first.port, started, started), "handling", surcharge
    if isinstance(location, OnJourney):
        origin, departed = location.origin, location.start_time
    elif ctx.distance(location, first.port) > 0:
        # MABLE keeps reporting the port a vessel left while it sails to task 1.
        origin, departed = location, (log[-1].time if log else now)
    else:
        return Anchor(first.port, now), "waiting", 0.0
    distance = ctx.distance(origin, first.port)
    arrival = departed + vessel.get_travel_time(distance)
    surcharge = 0.0
    if arrival > now:
        laden = _has_load(hold)
        surcharge = (_travel_cost(vessel, distance, arrival - now, laden)
                     + vessel.get_cost(vessel.get_idle_consumption(now - departed))
                     - _travel_cost(vessel, distance, arrival - departed, laden))
    return Anchor(origin, departed), "sailing", surcharge


def snapshot_vessel(index, vessel, ctx):
    schedule = vessel.schedule
    tasks = tuple(Task(trade, kind == "PICK_UP") for kind, trade in schedule.get_simple_schedule())
    cargo_types = vessel.loadable_cargo_types()
    hold = {cargo_type: vessel.current_load(cargo_type) for cargo_type in cargo_types}
    capacity = {cargo_type: vessel.capacity(cargo_type) for cargo_type in cargo_types}
    anchor, status, surcharge = _anchor_and_surcharge(vessel, schedule, tasks, hold, ctx)
    idle_rate = vessel.get_cost(vessel.get_idle_consumption(1.0))
    return VesselState(vessel, index, tasks, hold, capacity, anchor, status, idle_rate, surcharge)


# POST-AUCTION: ROUTE MODEL

class RouteContext:
    """Per-call network-distance cache and route-evaluation counter."""

    def __init__(self, headquarters, now):
        self.headquarters = headquarters
        self.now = now
        self.evaluations = 0
        self._distances = {}

    def distance(self, one, two):
        key = (getattr(one, "name", one), getattr(two, "name", two))
        distance = self._distances.get(key)
        if distance is None:
            distance = self.headquarters.get_network_distance(one, two)
            self._distances[key] = distance
        return distance


@dataclass(frozen=True, slots=True)
class RouteEval:
    cost: float      # fuel cost from the anchor to the end of the last task (travel, waiting, cargo operations)
    end_time: float
    end_port: object


def simulate_route(state, tasks, ctx, strict=True):
    """Forward simulation of `tasks` with the earliest start everywhere (like MABLE's events and STN).

    Strict mode returns None if a latest window bound, cargo compatibility or capacity is violated, or if cargo
    is left aboard. The cargo hold repeats MABLE's float arithmetic exactly (verify_schedule_cargo is exact).
    Non-strict mode only estimates cost (used for plans that MABLE verified but the model would reject)."""
    ctx.evaluations += 1
    vessel = state.vessel
    hold = dict(state.hold)
    clock = state.anchor.time
    port = state.anchor.port
    cost = 0.0
    for position, task in enumerate(tasks):
        trade = task.trade
        cargo_type = trade.cargo_type
        if cargo_type not in hold:
            return None
        earliest_pickup, latest_pickup, earliest_drop_off, latest_drop_off = _window(trade)
        if task.is_pickup:
            earliest, latest = earliest_pickup, latest_pickup
        else:
            earliest, latest = earliest_drop_off, latest_drop_off
        if position == 0 and state.anchor.handling_start is not None:
            start = state.anchor.handling_start
        else:
            distance = ctx.distance(port, task.port)
            if math.isinf(distance):
                return None
            travel_time = vessel.get_travel_time(distance)
            cost += _travel_cost(vessel, distance, travel_time, _has_load(hold))
            arrival = clock + travel_time
            start = arrival if earliest is None else max(arrival, earliest)
            if strict and latest is not None and start > latest:
                return None
            cost += state.idle_rate * (start - arrival)
        if task.is_pickup:
            amount = hold[cargo_type] + trade.amount
        else:
            amount = hold[cargo_type] - trade.amount
        if strict and (amount < 0 or amount > state.capacity[cargo_type]):
            return None
        hold[cargo_type] = amount
        transfer_time = vessel.get_loading_time(cargo_type, trade.amount)
        if task.is_pickup:
            cost += vessel.get_cost(vessel.get_loading_consumption(transfer_time))
        else:
            cost += vessel.get_cost(vessel.get_unloading_consumption(transfer_time))
        clock = start + transfer_time
        port = task.port
    if strict and _has_load(hold):
        return None
    return RouteEval(cost, clock, port)


# POST-AUCTION: PENALTIES

def estimated_default_fuel(trade, states, ends, ctx):
    """Fuel part of the playground's breach-of-contract charge (mable/examples/environment.py,
    `_calculate_penalty`): the vessel with the largest Oil capacity ballasts from its final position to the
    origin, loads twice and sails laden to the destination. The payment part of the charge cancels the payment
    already counted as revenue, so only the fuel part is returned. Vessels without an Oil hold rank as 0; the
    loading term is left out for cargo that vessel cannot load (undefined in the playground rule)."""
    if not states:
        return 0.0
    biggest = max(states, key=lambda state: state.capacity.get("Oil", 0))
    vessel = biggest.vessel
    position = ends[biggest.index][0]
    loading = 0.0
    if trade.cargo_type in biggest.capacity:
        loading = vessel.get_loading_consumption(vessel.get_loading_time(trade.cargo_type, trade.amount))
    to_origin = vessel.get_travel_time(ctx.distance(position, trade.origin_port))
    to_destination = vessel.get_travel_time(ctx.distance(trade.origin_port, trade.destination_port))
    consumption = (2 * loading
                   + vessel.get_ballast_consumption(to_origin, vessel.speed)
                   + vessel.get_laden_consumption(to_destination, vessel.speed))
    return vessel.get_cost(consumption)


# POST-AUCTION: POSITIONING

class ForecastBook:
    """Trades announced in pre_inform for a later auction. Only used to choose between near-equal plans;
    forecasts are never put into schedules."""

    def __init__(self):
        self._trades = []
        self._auction_time = None

    def record(self, trades, auction_time):
        self._trades = list(trades)
        self._auction_time = auction_time

    def active(self, now):
        """(trades, auction time) of the announced auction, or ([], None) once that auction has started."""
        if self._auction_time is None or self._auction_time <= now:
            return [], None
        return self._trades, self._auction_time


def positioning_score(states, ends, forecasts, auction_time, ctx):
    """(forecast trades some vessel could reach by their latest pickup from where its plan ends, minus the summed
    cheapest ballast cost of reaching them). Higher is better."""
    reachable = 0
    access_cost = 0.0
    for trade in forecasts:
        latest_pickup = _window(trade)[1]
        cheapest = None
        for state in states:
            end = ends[state.index]
            if end is None or not state.can_carry(trade):
                continue
            port, free_at = end
            distance = ctx.distance(port, trade.origin_port)
            if math.isinf(distance):
                continue
            travel_time = state.vessel.get_travel_time(distance)
            if latest_pickup is not None and max(free_at, auction_time) + travel_time > latest_pickup:
                continue
            cost = _travel_cost(state.vessel, distance, travel_time, laden=False)
            if cheapest is None or cost < cheapest:
                cheapest = cost
        if cheapest is not None:
            reachable += 1
            access_cost += cheapest
    return reachable, -access_cost


# POST-AUCTION: CONSTRUCTION

class Plan:
    """A candidate: per vessel the full task order, its route evaluation, and the insertions
    (trade, pickup index, drop-off index) to replay, in order, on a copy of the live schedule."""

    def __init__(self, label, routes, evaluations):
        self.label = label
        self.routes = list(routes)
        self.evaluations = list(evaluations)
        self.insertions = [[] for _ in self.routes]
        self.assigned = []     # (contract, vessel index)
        self.unscheduled = []  # (contract, reason)

    def changed(self, index):
        return bool(self.insertions[index])


@dataclass(frozen=True)
class Insertion:
    index: int
    pickup: int
    drop_off: int
    route: tuple
    evaluation: RouteEval
    delta: float  # increase of the plan's incremental operating cost


class Search:
    """Builds plans for the outstanding awards. Insertion indices follow Schedule.add_transportation: with n
    tasks, pickup p and drop-off d satisfy p <= d <= n + 1, the pickup ends at position p and the drop-off at d + 1."""

    def __init__(self, states, contracts, ctx, settings, forecasts, forecast_time, search_deadline):
        self.states = states
        self.contracts = contracts
        self.ctx = ctx
        self.settings = settings
        self.forecasts = forecasts
        self.forecast_time = forecast_time
        self.search_deadline = search_deadline
        self.base = [simulate_route(state, state.tasks, ctx) for state in states]
        self.base_estimate = [simulate_route(state, state.tasks, ctx, strict=False) for state in states]
        self.eligible = [state for state in states if self.base[state.index] is not None]

    def out_of_budget(self):
        return self.ctx.evaluations >= self.settings.max_evaluations or perf_counter() >= self.search_deadline

    def empty_plan(self, label):
        return Plan(label, [state.tasks for state in self.states], self.base_estimate)

    def no_change_plan(self):
        plan = self.empty_plan("no change")
        plan.unscheduled = [(contract, "not scheduled") for contract in self.contracts]
        return plan

    def vessel_delta(self, index, evaluation, changed):
        """Extra operating cost of a vessel's route against its live route, over a common horizon: the route that
        finishes earlier idles until the other finishes (MABLE bills idle fuel until the end of the run)."""
        if not changed:
            return 0.0
        base = self.base[index] or self.base_estimate[index]
        if evaluation is None or base is None:
            return math.inf
        state = self.states[index]
        return ((evaluation.cost - base.cost) - state.idle_rate * (evaluation.end_time - base.end_time)
                + state.reissue_surcharge)

    def best_insertion(self, plan, contract):
        """Cheapest feasible (vessel, pickup, drop-off) for the award and the number of feasible options."""
        trade = contract.trade
        pickup, drop_off = Task(trade, True), Task(trade, False)
        best, options = None, 0
        for state in self.eligible:
            if not state.can_carry(trade):
                continue
            index = state.index
            route = plan.routes[index]
            current = self.vessel_delta(index, plan.evaluations[index], plan.changed(index))
            first = 2 if state.tasks else 1  # never before the leg in progress
            for p in range(first, len(route) + 2):
                for d in range(p, len(route) + 2):
                    candidate = route[:p - 1] + (pickup,) + route[p - 1:d - 1] + (drop_off,) + route[d - 1:]
                    evaluation = simulate_route(state, candidate, self.ctx)
                    if evaluation is None:
                        continue
                    options += 1
                    delta = self.vessel_delta(index, evaluation, True) - current
                    if best is None or delta < best.delta:
                        best = Insertion(index, p, d, candidate, evaluation, delta)
        return best, options

    def reason(self, contract):
        trade = contract.trade
        if not self.eligible:
            return "no vessel available"
        if not any(state.can_carry(trade) for state in self.eligible):
            return f"no vessel can carry {trade.amount} of {trade.cargo_type}"
        return "no feasible insertion (time windows, capacity or travel time)"

    def build_plan(self, label, ordering, dynamic=False, budgeted=True):
        """Insert the awards one by one at their cheapest feasible position. Dynamic mode always takes the award
        with the fewest feasible options next. Returns None when a budgeted construction runs out of budget, so a
        half-built plan is never mistaken for an infeasibility result."""
        plan = self.empty_plan(label)
        remaining = list(ordering)
        while remaining:
            if budgeted and self.out_of_budget():
                return None
            if dynamic:
                scored = [(self.best_insertion(plan, contract), position)
                          for position, contract in enumerate(remaining)]
                (best, _options), position = min(scored, key=lambda item: (item[0][1], item[1]))
            else:
                position = 0
                best, _options = self.best_insertion(plan, remaining[0])
            contract = remaining.pop(position)
            if best is None:
                plan.unscheduled.append((contract, self.reason(contract)))
                continue
            plan.routes[best.index] = best.route
            plan.evaluations[best.index] = best.evaluation
            plan.insertions[best.index].append((contract.trade, best.pickup, best.drop_off))
            plan.assigned.append((contract, best.index))
        return plan

    def build_fallback_plan(self):
        """Safety net that does not trust the route model: append each award to the first vessel (cheapest by
        estimated cost) whose schedule copy then passes MABLE's verify_schedule()."""
        plan = self.empty_plan("fallback: append and verify")
        schedules = {}
        for contract in self.contracts:
            trade = contract.trade
            pickup, drop_off = Task(trade, True), Task(trade, False)
            options = []
            for state in self.states:
                if not state.can_carry(trade):
                    continue
                route = plan.routes[state.index] + (pickup, drop_off)
                evaluation = simulate_route(state, route, self.ctx, strict=False)
                current = self.vessel_delta(state.index, plan.evaluations[state.index], plan.changed(state.index))
                options.append((self.vessel_delta(state.index, evaluation, True) - current, state.index, route,
                                evaluation))
            options.sort(key=lambda option: (option[0], option[1]))
            for _delta, index, route, evaluation in options:
                size = len(plan.routes[index])
                schedule = schedules.get(index, self.states[index].vessel.schedule).copy()
                schedule.add_transportation(trade, size + 1, size + 1)
                if schedule.verify_schedule():
                    schedules[index] = schedule
                    plan.routes[index] = route
                    plan.evaluations[index] = evaluation
                    plan.insertions[index].append((trade, size + 1, size + 1))
                    plan.assigned.append((contract, index))
                    break
            else:
                plan.unscheduled.append((contract, "fallback: no vessel accepts it at the end of its schedule"))
        return plan

    def orderings(self):
        """Stage B starts as (label, ordering, dynamic): the dynamic fewest-options ordering, static orderings,
        then seeded shuffles, up to num_orderings - 1 (receipt order is Stage A). Duplicates are skipped."""
        contracts = self.contracts
        if len(contracts) < 2:
            return []

        def bound(value, unbounded):
            return unbounded if value is None else value

        starts = [("fewest options first", contracts, True)]
        static = [
            ("tightest pickup deadline", sorted(contracts, key=lambda c: bound(_window(c.trade)[1], math.inf))),
            ("earliest pickup", sorted(contracts, key=lambda c: bound(_window(c.trade)[0], -math.inf))),
            ("highest payment", sorted(contracts, key=lambda c: -c.payment)),
            ("largest cargo", sorted(contracts, key=lambda c: -c.trade.amount)),
        ]
        seen = {tuple(id(contract) for contract in contracts)}
        rng = random.Random(self.settings.seed + int(self.ctx.now))
        shuffles = 0
        while len(starts) < self.settings.num_orderings - 1 and shuffles < 4 * self.settings.num_orderings:
            if static:
                label, ordering = static.pop(0)
            else:
                shuffles += 1
                ordering = list(contracts)
                rng.shuffle(ordering)
                label = f"shuffle {shuffles}"
            key = tuple(id(contract) for contract in ordering)
            if key not in seen:
                seen.add(key)
                starts.append((label, ordering, False))
        return starts

    def ends(self, plan):
        """(end port, end time) per vessel, or None for a vessel the model cannot evaluate."""
        ends = []
        for state in self.states:
            evaluation = plan.evaluations[state.index]
            ends.append(None if evaluation is None else (evaluation.end_port, evaluation.end_time))
        return ends

    def penalty_ends(self, plan):
        """Like ends(), but a vessel the model cannot evaluate is taken where its route starts."""
        return [end if end is not None else (state.anchor.port, state.anchor.time)
                for end, state in zip(self.ends(plan), self.states, strict=True)]

    def evaluate(self, plan):
        ends = self.ends(plan)
        penalty_ends = self.penalty_ends(plan)
        cost = sum(self.vessel_delta(state.index, plan.evaluations[state.index], plan.changed(state.index))
                   for state in self.states)
        default_fuel = sum(estimated_default_fuel(contract.trade, self.states, penalty_ends, self.ctx)
                           for contract, _reason in plan.unscheduled)
        payments = sum(contract.payment for contract, _index in plan.assigned)
        positioning = positioning_score(self.states, ends, self.forecasts, self.forecast_time, self.ctx)
        return Candidate(plan, not plan.unscheduled, cost, payments - cost - default_fuel, positioning, default_fuel)


# POST-AUCTION: SELECTION

@dataclass(eq=False)
class Candidate:
    plan: Plan
    complete: bool
    cost: float          # incremental operating cost, including re-issue surcharges
    income: float        # payments of scheduled awards - cost - estimated default fuel of unscheduled awards
    positioning: tuple   # positioning_score(), higher is better
    default_fuel: float  # estimated default fuel of the unscheduled awards


def select(candidates, settings):
    """(1) A complete plan beats any partial plan. (2) Complete plans: lowest incremental cost; partial plans:
    highest estimated income. (3) Near-tie: within max(rel_tol * |best|, abs_tol) of the best value, the better
    positioned plan wins. The window is always measured from the best known plan, so it never compounds."""
    complete = [candidate for candidate in candidates if candidate.complete]
    if complete:
        best = min(candidate.cost for candidate in complete)
        window = max(settings.positioning_rel_tol * abs(best), settings.positioning_abs_tol)
        near = [candidate for candidate in complete if candidate.cost <= best + window]
        return max(near, key=lambda candidate: (candidate.positioning, -candidate.cost))
    best = max(candidate.income for candidate in candidates)
    window = max(settings.positioning_rel_tol * abs(best), settings.positioning_abs_tol)
    near = [candidate for candidate in candidates if candidate.income >= best - window]
    return max(near, key=lambda candidate: (candidate.positioning, candidate.income))


# POST-AUCTION: PUBLICATION

class Publisher:
    """Materialises plans on copies of the live schedules, validates them and applies the best valid one.
    Only vessels whose schedule changes are submitted (re-submitting a sailing vessel costs fuel)."""

    def __init__(self, company, states, outstanding, finalise_deadline):
        self.company = company
        self.states = states
        self.outstanding = {contract.trade: contract for contract in outstanding}
        self.finalise_deadline = finalise_deadline
        self.incumbent = None
        self.publications = 0
        self.rejections = []  # (plan label, problems)

    def materialise(self, plan):
        schedules = {}
        for state in self.states:
            insertions = plan.insertions[state.index]
            if not insertions:
                continue
            schedule = state.vessel.schedule.copy()
            for trade, pickup, drop_off in insertions:
                schedule.add_transportation(trade, pickup, drop_off)
            schedules[state.vessel] = schedule
        return schedules

    def problems(self, plan, schedules):
        """Why MABLE would (or should) not accept the schedules; empty if they are valid."""
        found = []
        owner = {}
        for state in self.states:
            schedule = schedules.get(state.vessel)
            if schedule is None:
                trades = [task.trade for task in state.tasks if not task.is_pickup]
            else:
                if not schedule.verify_schedule():
                    found.append(f"{state.vessel.name}: verify_schedule() failed")
                order = tuple(Task(trade, kind == "PICK_UP") for kind, trade in schedule.get_simple_schedule())
                if order != tuple(plan.routes[state.index]):
                    found.append(f"{state.vessel.name}: task order differs from the plan")
                trades = schedule.get_scheduled_trades()
            for trade in trades:
                if trade in owner:
                    found.append(f"a trade is scheduled twice ({owner[trade]}, {state.vessel.name})")
                owner[trade] = state.vessel.name
        for contract, _index in plan.assigned:
            if contract.trade not in self.outstanding:
                found.append("a trade that is not an outstanding award was inserted")
        return found

    def offer(self, candidates, settings):
        """Apply the best candidate that validates (candidates failing validation are removed from the list).
        Returns the incumbent, i.e. the candidate whose schedules are queued with MABLE."""
        while candidates:
            chosen = select(candidates, settings)
            if chosen is self.incumbent:
                return chosen
            if perf_counter() >= self.finalise_deadline:
                logger.warning(f"post-auction: finalisation deadline reached, '{chosen.plan.label}' not published")
                return self.incumbent
            try:
                schedules = self.materialise(chosen.plan)
                problems = self.problems(chosen.plan, schedules)
            except ValueError as error:  # add_transportation rejects invalid indices with ValueError
                problems = [f"add_transportation: {error}"]
            if problems:
                logger.warning(f"post-auction: model/MABLE mismatch, plan '{chosen.plan.label}' discarded: "
                               f"{'; '.join(problems)}")
                self.rejections.append((chosen.plan.label, problems))
                candidates[:] = [candidate for candidate in candidates if candidate is not chosen]
                continue
            self.company.apply_schedules(schedules)
            self.incumbent = chosen
            self.publications += 1
            return chosen
        return self.incumbent


# POST-AUCTION: PLANNER

@dataclass
class PostAuctionResult:
    """Outcome of one receive() call (for tests, benchmarks and the log)."""
    time: float
    received: int
    outstanding: int
    scheduled: list       # (trade, vessel name)
    unscheduled: list     # (trade, reason, estimated default fuel)
    expired: list         # trades whose drop-off window closed before they could be scheduled
    cost: float
    label: str
    candidates: int
    publications: int
    rejections: list
    evaluations: int
    runtime: float


def _describe(trade):
    origin = getattr(trade.origin_port, "name", trade.origin_port)
    destination = getattr(trade.destination_port, "name", trade.destination_port)
    return f"{origin}->{destination} {trade.amount} {trade.cargo_type} window {list(_window(trade))}"


class PostAuctionPlanner:
    """Post-auction scheduling for Company1.receive().

    Stage A publishes a receipt-order cheapest-insertion plan straight away (or a MABLE-checked append fallback if
    the model's plan fails validation). Stage B tries further orderings within the time and evaluation budget and
    publishes every validated improvement, so the best verified plan is always the one queued with MABLE. An error
    in the search is logged with its traceback and re-raised (MABLE hides it); the queued plan stays in force."""

    def __init__(self, settings=None):
        self.settings = PostAuctionSettings() if settings is None else settings
        self.awards = AwardBook()
        self.forecasts = ForecastBook()
        self.last_result = None

    def record_forecast(self, trades, auction_time):
        self.forecasts.record(trades, auction_time)

    def receive(self, company, contracts):
        try:
            self._receive(company, contracts, perf_counter())
        except Exception:
            logger.exception("post-auction: receive() failed; the last verified plan (if any) stays applied")
            raise

    def _receive(self, company, contracts, started):
        timeout = self.settings.timeout_seconds
        if timeout is None:
            timeout = company._engine.global_agent_timeout
        headquarters = company.headquarters
        now = headquarters.current_time
        self.awards.record(contracts)
        outstanding, expired = self.awards.outstanding(company.fleet, now)
        for contract in expired:
            logger.warning(f"post-auction: award {_describe(contract.trade)} can no longer be delivered "
                           f"(drop-off window closed)")
        if not outstanding:
            company.apply_schedules({})
            self.last_result = PostAuctionResult(now, len(contracts), 0, [], [], [c.trade for c in expired], 0.0,
                                                 "nothing to schedule", 0, 0, [], 0, perf_counter() - started)
            return
        ctx = RouteContext(headquarters, now)
        states = [snapshot_vessel(index, vessel, ctx) for index, vessel in enumerate(company.fleet)]
        forecasts, forecast_time = self.forecasts.active(now)
        search = Search(states, outstanding, ctx, self.settings, forecasts, forecast_time,
                        started + self.settings.search_fraction * timeout)
        for state in states:
            if search.base[state.index] is None:
                logger.warning(f"post-auction: live schedule of {state.vessel.name} is infeasible under the route "
                               f"model; it receives no new awards")
        publisher = Publisher(company, states, outstanding, started + self.settings.finalise_fraction * timeout)
        no_change = search.evaluate(search.no_change_plan())
        candidates = [no_change]
        try:
            publisher.offer(candidates, self.settings)
            try:
                self._search(search, publisher, candidates)
            except Exception:
                if publisher.incumbent is no_change:
                    # Failed before any award was published: queue the MABLE-checked fallback, then re-raise.
                    logger.exception("post-auction: search failed before publishing a plan; trying the fallback")
                    candidates.append(search.evaluate(search.build_fallback_plan()))
                    publisher.offer(candidates, self.settings)
                raise
        finally:
            self.last_result = self._report(now, contracts, outstanding, expired, search, publisher, candidates,
                                            perf_counter() - started)

    def _search(self, search, publisher, candidates):
        # Stage A: fast incumbent.
        first = search.evaluate(search.build_plan("receipt order", search.contracts, budgeted=False))
        candidates.append(first)
        publisher.offer(candidates, self.settings)
        if not any(candidate is first for candidate in candidates):  # the model's plan failed validation
            candidates.append(search.evaluate(search.build_fallback_plan()))
            publisher.offer(candidates, self.settings)
        # Stage B: multi-start, bounded by the search deadline and the evaluation budget.
        for label, ordering, dynamic in search.orderings():
            if search.out_of_budget():
                break
            plan = search.build_plan(label, ordering, dynamic=dynamic)
            if plan is None:
                break
            candidates.append(search.evaluate(plan))
            publisher.offer(candidates, self.settings)

    def _report(self, now, contracts, outstanding, expired, search, publisher, candidates, runtime):
        incumbent = publisher.incumbent
        if incumbent is None:
            scheduled, cost, label = [], 0.0, "nothing published"
            unscheduled = [(contract.trade, "nothing published", math.nan) for contract in outstanding]
        else:
            plan = incumbent.plan
            ends = search.penalty_ends(plan)
            scheduled = [(contract.trade, search.states[index].vessel.name) for contract, index in plan.assigned]
            unscheduled = [(contract.trade, reason,
                            estimated_default_fuel(contract.trade, search.states, ends, search.ctx))
                           for contract, reason in plan.unscheduled]
            cost, label = incumbent.cost, plan.label
        result = PostAuctionResult(now, len(contracts), len(outstanding), scheduled, unscheduled,
                                   [contract.trade for contract in expired], cost, label, len(candidates),
                                   publisher.publications, list(publisher.rejections), search.ctx.evaluations,
                                   runtime)
        logger.info(f"post-auction t={now}: {len(scheduled)}/{len(outstanding)} outstanding awards scheduled "
                    f"('{label}'), extra cost {cost:.1f}, {len(candidates)} plans, {publisher.publications} "
                    f"publications, {search.ctx.evaluations} evaluations, {runtime:.2f}s")
        for trade, reason, default_fuel in unscheduled:
            logger.warning(f"post-auction: award {_describe(trade)} NOT scheduled ({reason}); estimated default "
                           f"fuel charge {default_fuel:.1f}")
        return result


# ======================================================================================================
# PRE-AUCTION ROUTE OPTIMISATION (Company1.propose_schedules)
#
# A stand-alone, read-only planner for available (not yet won) trades. It shares
# only the tested vessel snapshot and voyage/fuel model with the post-auction
# component. The three switchable modes are greedy, multi_start and annealing.
# All candidates are verified by MABLE before they are exposed for bidding.
# ======================================================================================================

@dataclass(frozen=True)
class PreAuctionSettings:
    mode: str = "annealing"  # "greedy", "multi_start", "annealing"
    restarts: int = 6
    local_steps: int = 16
    max_seconds: float = 6.0
    max_evaluations: int = 15_000
    seed: int = 23


@dataclass
class PreAuctionPlan:
    label: str
    ordering: tuple
    routes: list
    evaluations: list
    insertions: list
    assigned: list
    marginal_costs: dict
    total_cost: float = 0.0

    @property
    def count(self):
        return len(self.assigned)


@dataclass(frozen=True)
class PreAuctionResult:
    mode: str
    available: int
    scheduled: int
    incremental_cost: float
    label: str
    candidates: int
    evaluations: int
    runtime: float


class PreAuctionSearch:
    """Incremental-cost insertion over vessels, pickup positions and drop-off positions.

    Search states and routes are private copies: no mutation of the live fleet.
    Existing tasks remain in their original relative order and their in-progress
    first task is protected by Schedule.get_insertion_points().
    """

    def __init__(self, states, context, settings, deadline):
        self.states = states
        self.ctx = context
        self.settings = settings
        self.deadline = deadline
        self.base = [simulate_route(state, state.tasks, context) for state in states]
        # Reject new work for a vessel if the fast model cannot verify its live route.
        self.eligible = [state for state in states if self.base[state.index] is not None]

    def exhausted(self):
        return (self.ctx.evaluations >= self.settings.max_evaluations
                or perf_counter() >= self.deadline)

    def construct(self, ordering, label):
        """Greedy minimum marginal-cost insertion in the given trade order.

        A partial plan is valid even when the search budget is exhausted; it
        simply declines to bid on trades it has not assessed.
        """
        plan = PreAuctionPlan(label, tuple(ordering),
                              [state.tasks for state in self.states], list(self.base),
                              [[] for _ in self.states], [], {})
        for trade in ordering:
            if self.exhausted():
                break
            pick, drop = Task(trade, True), Task(trade, False)
            best = None
            for state in self.eligible:
                if not state.can_carry(trade):
                    continue
                index = state.index
                route = plan.routes[index]
                old = plan.evaluations[index]
                # `get_insertion_points()` protects an operation already under way.
                first = min(state.vessel.schedule.get_insertion_points())
                for pickup in range(first, len(route) + 2):
                    for delivery in range(pickup, len(route) + 2):
                        if self.exhausted():
                            break
                        candidate = (route[:pickup - 1] + (pick,)
                                     + route[pickup - 1:delivery - 1] + (drop,)
                                     + route[delivery - 1:])
                        evaluated = simulate_route(state, candidate, self.ctx)
                        if evaluated is None:
                            continue
                        delta = (evaluated.cost - old.cost
                                 - state.idle_rate * (evaluated.end_time - old.end_time))
                        # Changing a live schedule has a once-per-vessel reissue cost.
                        if not plan.insertions[index]:
                            delta += state.reissue_surcharge
                        if best is None or delta < best[0]:
                            best = (delta, index, pickup, delivery, candidate, evaluated)
                    if self.exhausted():
                        break
                if self.exhausted():
                    break
            if best is None:
                continue
            delta, index, pickup, delivery, candidate, evaluated = best
            plan.routes[index] = candidate
            plan.evaluations[index] = evaluated
            plan.insertions[index].append((trade, pickup, delivery))
            plan.assigned.append(trade)
            plan.marginal_costs[trade] = max(0.0, delta)
            plan.total_cost += delta
        return plan


class PreAuctionPlanner:
    """Pre-auction route search with greedy, multi-start and annealing ablations.

    Optimisation goal: maximise feasible trade coverage first, then minimise
    incremental fleet cost. Bidding remains a separate decision: the marginal
    amounts are cost *estimates*, not risk-free stand-alone prices when only a
    subset of simultaneous bids wins.
    """

    def __init__(self, settings=None):
        self.settings = PreAuctionSettings() if settings is None else settings
        if self.settings.mode not in ("greedy", "multi_start", "annealing"):
            raise ValueError("Unknown pre-auction mode: " + str(self.settings.mode))
        self.last_result = None
        # Set by Company1 before each search when ranking by value (rank_by_value):
        # {trade key: (expected revenue, win chance, our cost estimate)}. None: rank by trade count.
        self.trade_values = None
        self.last_value_changed = False     # did value ranking pick a different plan than count ranking?

    def _value(self, plan):
        """Expected profit of a plan: per trade, expected revenue - win chance * its cost in this plan."""
        total = 0.0
        for trade in plan.assigned:
            revenue, win, _ = self.trade_values.get(trade_key(trade), (0.0, 0.0, 0.0))
            total += revenue - win * plan.marginal_costs.get(trade, 0.0)
        return total

    def _rank(self, plan):
        if self.trade_values:
            return (self._value(plan), plan.count, -plan.total_cost)
        return (plan.count, -plan.total_cost)

    def _energy(self, plan, count, missing_penalty):
        if self.trade_values:
            return -self._value(plan)
        return missing_penalty * (count - plan.count) + plan.total_cost

    def _expected_profit(self, trade):
        revenue, win, cost = self.trade_values.get(trade_key(trade), (0.0, 0.0, 0.0))
        return revenue - win * cost

    def _orderings(self, trades, rng):
        """Include the original greedy run, useful deadline heuristics, then random starts."""
        starts = []
        if self.trade_values:
            # Most expected profit first, and tried first: with many trades the budget can run out during the
            # first ordering, so that ordering decides the plan. These trades get first claim on vessel space.
            starts.append(("value first", sorted(trades, key=lambda t: -self._expected_profit(t))))
        starts.append(("input order", list(trades)))
        starts.append(("pickup deadline", sorted(
            trades, key=lambda t: math.inf if _window(t)[1] is None else _window(t)[1])))
        starts.append(("earliest pickup", sorted(
            trades, key=lambda t: -math.inf if _window(t)[0] is None else _window(t)[0])))
        starts.append(("largest first", sorted(trades, key=lambda t: -t.amount)))
        while len(starts) < self.settings.restarts:
            ordering = list(trades)
            rng.shuffle(ordering)
            starts.append(("shuffle " + str(len(starts) - 3), ordering))
        return starts[:max(1, self.settings.restarts)]

    @staticmethod
    def _neighbour(ordering, rng):
        """Swap two requests or relocate one request to another position."""
        changed = list(ordering)
        if len(changed) < 2:
            return changed
        a, b = rng.sample(range(len(changed)), 2)
        if rng.random() < 0.5:
            changed[a], changed[b] = changed[b], changed[a]
        else:
            changed.insert(b, changed.pop(a))
        return changed

    @staticmethod
    def _materialise(plan, states):
        """Replay each insertion on a fresh MABLE schedule; validate all task orders."""
        schedules = {}
        owners = {}
        for state in states:
            insertions = plan.insertions[state.index]
            schedule = state.vessel.schedule.copy()
            if insertions:
                for trade, pickup, delivery in insertions:
                    schedule.add_transportation(trade, pickup, delivery)
                if not schedule.verify_schedule():
                    raise ValueError("MABLE rejected pre-auction plan for " + str(state.vessel.name))
                actual = tuple(Task(trade, kind == "PICK_UP") for kind, trade in schedule.get_simple_schedule())
                if actual != plan.routes[state.index]:
                    raise ValueError("Pre-auction task order differs from MABLE schedule")
                schedules[state.vessel] = schedule
            # Check against both changed and unchanged live vessels.
            for trade in schedule.get_scheduled_trades():
                if trade in owners:
                    raise ValueError("A trade is already scheduled on another vessel")
                owners[trade] = state.vessel
        return schedules

    def _fallback(self, trades, states, context):
        """Use only the MABLE verifier if the fast cost model disagrees with it."""
        schedules, assigned, costs = {}, [], {}
        occupied = {existing for state in states
                    for existing in state.vessel.schedule.get_scheduled_trades()}
        for trade in trades:
            if trade in occupied:
                continue
            for state in states:
                if not state.can_carry(trade):
                    continue
                old = schedules.get(state.vessel, state.vessel.schedule)
                proposed = old.copy()
                try:
                    proposed.add_transportation(trade)
                    valid = proposed.verify_schedule()
                except ValueError:
                    valid = False
                if valid:
                    schedules[state.vessel] = proposed
                    assigned.append(trade)
                    occupied.add(trade)
                    # Conservative direct-trip fallback, not a bundle-cost quote.
                    vessel = state.vessel
                    length = vessel.get_travel_time(context.distance(
                        trade.origin_port, trade.destination_port))
                    handling = vessel.get_loading_time(trade.cargo_type, trade.amount)
                    costs[trade] = vessel.get_cost(vessel.get_laden_consumption(length, vessel.speed)
                                                   + vessel.get_loading_consumption(handling)
                                                   + vessel.get_unloading_consumption(handling))
                    break
        return ScheduleProposal(schedules, assigned, costs)

    def propose_schedules(self, company, trades):
        started = perf_counter()
        if not trades or not company.fleet:
            self.last_result = PreAuctionResult(self.settings.mode, len(trades), 0, 0.0,
                                                "empty", 0, 0, perf_counter() - started)
            return ScheduleProposal({}, [], {})
        # TimeWindowTrade is hashable in MABLE, but never assume that incoming
        # auction lists are free of equal trades. MABLE forbids double assignment.
        unique = []
        for trade in trades:
            if trade not in unique:
                unique.append(trade)
        context = RouteContext(company.headquarters, company.headquarters.current_time)
        states = [snapshot_vessel(index, vessel, context) for index, vessel in enumerate(company.fleet)]
        search = PreAuctionSearch(states, context, self.settings, started + self.settings.max_seconds)
        rng = random.Random(self.settings.seed + int(context.now))
        orderings = self._orderings(unique, rng)
        plans = []
        for label, ordering in orderings:
            if plans and (self.settings.mode == "greedy" or search.exhausted()):
                break
            plans.append(search.construct(ordering, label))
        if self.settings.mode == "annealing" and len(unique) > 1 and plans:
            best = max(plans, key=self._rank)
            current = best
            # Missing a feasible trade is strongly penalised. This penalty is
            # for exploration only; final selection remains lexicographic.
            penalty = max(10_000.0, 2.0 * abs(best.total_cost) + 1.0)
            scale = abs(self._value(best)) if self.trade_values else abs(best.total_cost)
            temperature = max(1.0, scale * 0.1)
            for step in range(self.settings.local_steps):
                if search.exhausted():
                    break
                neighbour = self._neighbour(current.ordering, rng)
                candidate = search.construct(neighbour, "anneal " + str(step + 1))
                plans.append(candidate)
                diff = (self._energy(candidate, len(unique), penalty)
                        - self._energy(current, len(unique), penalty))
                if diff <= 0 or rng.random() < math.exp(-diff / temperature):
                    current = candidate
                temperature = max(0.01, temperature * 0.85)

        chosen = None
        proposed = None
        for candidate in sorted(plans, key=self._rank, reverse=True):
            if not candidate.assigned:
                continue
            try:
                schedules = self._materialise(candidate, states)
            except ValueError as exc:
                logger.warning(f"pre-auction: discarding model/MABLE mismatch ({exc})")
                continue
            chosen = candidate
            proposed = ScheduleProposal(schedules, list(candidate.assigned), dict(candidate.marginal_costs))
            break
        if proposed is None:
            logger.warning("pre-auction: no verified search plan; using MABLE-only append fallback")
            proposed = self._fallback(unique, states, context)
        if self.trade_values and chosen is not None:
            by_count = max(plans, key=lambda plan: (plan.count, -plan.total_cost))
            self.last_value_changed = ({trade_key(t) for t in chosen.assigned}
                                       != {trade_key(t) for t in by_count.assigned})
        else:
            self.last_value_changed = False
        runtime = perf_counter() - started
        self.last_result = PreAuctionResult(self.settings.mode, len(unique),
                                            len(proposed.scheduled_trades),
                                            0.0 if chosen is None else chosen.total_cost,
                                            "fallback" if chosen is None else chosen.label,
                                            len(plans), context.evaluations, runtime)
        logger.info(f"pre-auction: {len(proposed.scheduled_trades)}/{len(unique)} bids feasible "
                    f"({self.last_result.label}, {len(plans)} plans, "
                    f"{context.evaluations} evaluations, {runtime:.2f}s)")
        return proposed


# ======================================================================================================
# OPPONENT MODEL (archetypes; design: docs/opponent_model_spec.md)
#
# Bayesian beliefs about the competition, learned only from public auction results (winner and payment
# per trade): whether a reserve agent exists (one state for the game), and for each rival its bid
# multiplier k (Aggressive / Rational / Conservative), whether it is reckless (bids on trades its ships
# cannot serve) and how often it stays out of trades it could serve. From these it values each offered
# trade (expected payment and win chance) for the pre-auction planner (Company1.rank_by_value), which
# prefers the plan with the most expected profit. It never changes a bid: with the reserve agent present
# (confirmed for the final tournament) a sole bidder is paid 10,000 whatever it bids, so bidding our cost
# loses nothing when we are alone and keeps every trade where a rival bids above our cost.
# Company1 calls it from inform (pre_auction, trade_values; inform records our_bid) and receive
# (post_auction).
# ======================================================================================================

K_VALUES = (0.8, 1.0, 1.4)       # Aggressive, Rational, Conservative
SIGMA = 0.25                     # log-normal noise on rival bids
EPS = 0.01                       # robustness mix: L = (1 - EPS) * L + EPS
TEMPER = 0.5                     # multiply every log-likelihood by this
LAMBDA = 0.9                     # forgetting factor per month
RESERVE_PRICE = 10_000           # reserve agent's bid
PAY_TOL = 0.01                   # tolerance when comparing payments
PRIOR_RECKLESS = 0.2             # prior P(rival is reckless)
P_BID_RECK = 0.3                 # P(reckless rival bids on a trade it can't serve)
P_WIN_RECK = 0.15                # P(reckless rival wins such a trade)
P_BID_NORMAL = 0.02              # P(normal rival bids on a trade we think it can't serve)
P_WIN_NORMAL = 0.02              # P(normal rival wins such a trade)
Q_PRIOR = 0.3                    # q = P(a capable rival does not bid): start of each learned rate (_q);
                                 # k learning uses this fixed value
M_UNKNOWN = 500                  # what bidding our cost earns when only incapable rivals bid
VALUE_SAMPLES = 100              # simulated auctions per trade when valuing trades for the planner
VALUE_SECONDS = 5.0              # time budget for valuing a month's trades (the rest get no value)
STAY_PRIOR_WEIGHT = 4.0          # learned stay-out rate starts at Q_PRIOR, worth this many observed trades

K_PRIOR = math.log(1 / len(K_VALUES))
RECKLESS_PRIOR = math.log(PRIOR_RECKLESS / (1 - PRIOR_RECKLESS))


def _phi(z):
    """Standard normal CDF."""
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def _softmax(scores):
    top = max(scores)
    weights = [math.exp(s - top) for s in scores]
    total = sum(weights)
    return [w / total for w in weights]


def _sigmoid(x):
    return 1 / (1 + math.exp(-max(-50.0, min(50.0, x))))


class OpponentModel:
    def __init__(self, agent, learning=True):     # False: k, reckless and stay-out stay at their priors
        self.agent = agent                  # our Company1: name, headquarters, _standalone_trade_cost
        self.learning = learning

        # Beliefs (a new agent is created each game, so these reset every game)
        self.reserve = 'unknown'            # 'unknown' | 'present' | 'absent'
        self.k_score = {}                   # rival name -> [log-score for each k in K_VALUES]
        self.reckless = {}                  # rival name -> log-odds of being reckless
        self.stay = {}                      # rival name -> [times stayed out, chances] (trade values only)
        self.value_rng = random.Random(1)   # fixed seed: same draws in paired test games

        # This month's data: filled before the auction, read after it
        self.rivals = []                    # rival names
        self.offered = []                   # every trade offered this month
        self.capable = {}                   # (rival name, trade key) -> True/False
        self.potential = {}                 # trade key -> [names of rivals that could serve it]
        self.rival_cost = {}                # (rival name, trade key) -> cheapest cost, or None
        self.our_bid = {}                   # trade key -> what we bid (set by Company1.inform)
        self.month = Counter()              # this month's counters, for the trace

        self.trace = []                     # one dict per month, for the report

    def _ensure_rival(self, name):
        """Give a rival its prior beliefs the first time we see it."""
        if name not in self.k_score:
            self.k_score[name] = [K_PRIOR] * len(K_VALUES)
            self.reckless[name] = RECKLESS_PRIOR
            self.stay[name] = [Q_PRIOR * STAY_PRIOR_WEIGHT, STAY_PRIOR_WEIGHT]

    def _q(self, name):
        """Learned chance that this rival stays out of a trade it could serve."""
        stayed, chances = self.stay[name]
        return stayed / chances

    # ---- before the auction ----

    def pre_auction(self, trades, deadline):
        """For every offered trade: which rivals could serve it, and their cheapest standalone cost.

        Trades reached after the deadline get no data: they get no trade value and the learning
        step skips them.
        """
        started = time.monotonic()
        self.offered = list(trades)
        self.capable, self.potential, self.rival_cost, self.our_bid = {}, {}, {}, {}
        self.month = Counter()
        companies = [c for c in self.agent.headquarters.get_companies() if c.name != self.agent.name]
        self.rivals = [c.name for c in companies]
        for name in self.rivals:
            self._ensure_rival(name)

        distances = {}                      # (start port, pickup port) -> distance, shared by all vessels
        for trade in trades:
            if time.monotonic() >= deadline:
                break
            key = trade_key(trade)
            self.potential[key] = []
            for company in companies:
                capable, cheapest = False, None
                for vessel in company.fleet:
                    if not self._is_feasible(vessel, trade, distances):
                        continue
                    capable = True
                    try:
                        cost = self.agent._standalone_trade_cost(vessel, trade)
                    except Exception:
                        cost = None
                    if cost is not None and math.isfinite(cost) and cost > 0:
                        cheapest = cost if cheapest is None else min(cheapest, cost)
                self.capable[(company.name, key)] = capable
                self.rival_cost[(company.name, key)] = cheapest
                if capable:
                    self.potential[key].append(company.name)
        self.month['pre_auction_ms'] = int(1000 * (time.monotonic() - started))

    def _is_feasible(self, vessel, trade, distances):
        """Can this vessel carry the trade and reach the pickup before the latest pickup time?"""
        try:
            if vessel.capacity(trade.cargo_type) < trade.amount:
                return False                                    # too small
            hq = self.agent.headquarters
            start = self.agent._vessel_ready_location(vessel)  # port now, or destination if at sea
            route = (getattr(start, 'name', str(start)), trade.origin_port.name)
            if route not in distances:
                distances[route] = hq.get_network_distance(start, trade.origin_port)
            distance = distances[route]
            if distance is None or not math.isfinite(distance):
                return True                                     # unknown: assume it can (counts as competition)
            return hq.current_time + vessel.get_travel_time(distance) <= trade.latest_pickup
        except Exception:
            return True                                         # unsure: assume it can

    def _p_no_other_bid(self, key):
        """Chance that no rival we think can't serve this trade bids on it anyway."""
        capable_names = set(self.potential[key])
        p = 1.0
        for name in self.rivals:
            if name not in capable_names:
                r = _sigmoid(self.reckless[name])
                p *= 1 - (r * P_BID_RECK + (1 - r) * P_BID_NORMAL)
        return p

    # ---- trade values for the planner (Company1.rank_by_value; assumes the reserve) ----

    def trade_values(self, trades, deadline):
        """{trade key: (expected revenue, win chance, our cost estimate)} for the pre-auction planner.

        Our cost estimate is the cheapest standalone cost over our vessels that can reach the
        pickup in time. Trades we can't value (no data, no vessel, out of time) are left out.
        """
        started = time.monotonic()
        values, distances = {}, {}
        for trade in trades:
            if time.monotonic() >= deadline:
                break
            key = trade_key(trade)
            if key not in self.potential:
                continue
            cost = None
            for vessel in self.agent.fleet:
                if not self._is_feasible(vessel, trade, distances):
                    continue
                try:
                    c = self.agent._standalone_trade_cost(vessel, trade)
                except Exception:
                    c = None
                if c is not None and math.isfinite(c) and c > 0:
                    cost = c if cost is None else min(cost, c)
            if cost is None:
                continue
            revenue, win = self._trade_value(key, cost, self.value_rng)
            values[key] = (revenue, win, cost)
        self.month['value_ms'] = int(1000 * (time.monotonic() - started))
        self.month['valued_trades'] = len(values)
        return values

    def _trade_value(self, key, cost, rng):
        """Imagine the auction VALUE_SAMPLES times with us bidding our cost and the reserve at 10,000.

        Returns the average revenue and how often we win. Each capable rival stays out with its
        learned rate (_q); else it bids k * its cost * noise, with k drawn from its archetype
        probabilities. With a reserve, a sole bidder is paid 10,000, and the reserve caps any
        payment at 10,000.
        """
        if cost >= RESERVE_PRICE:
            return 0.0, 0.0                                     # the reserve's 10,000 undercuts us
        capable = []
        for name in self.potential[key]:
            rival_cost = self.rival_cost.get((name, key))
            p = _softmax(self.k_score[name])
            # unknown rival cost: assume it is like ours; cumulative k probabilities for a quick draw
            capable.append((cost if rival_cost is None else rival_cost, self._q(name), p[0], p[0] + p[1]))
        p_no_other_bid = self._p_no_other_bid(key)

        revenue = wins = 0.0
        for _ in range(VALUE_SAMPLES):
            lowest = math.inf                                   # lowest bid among capable rivals
            for rival_cost, q, below_rational, below_conservative in capable:
                if rng.random() < q:
                    continue                                    # stays out (learned rate)
                u = rng.random()
                k = K_VALUES[0] if u < below_rational else K_VALUES[1] if u < below_conservative else K_VALUES[2]
                lowest = min(lowest, k * rival_cost * math.exp(SIGMA * rng.gauss(0, 1)))
            if lowest < math.inf:
                if lowest > cost:                               # we win, paid their bid (at most 10,000)
                    wins += 1
                    revenue += min(lowest, RESERVE_PRICE)
            elif rng.random() < p_no_other_bid:                 # nobody else bids: paid the reserve's 10,000
                wins += 1
                revenue += RESERVE_PRICE
            else:                                               # only rivals we think can't serve it bid
                wins += 1
                revenue += cost + M_UNKNOWN
        return revenue / VALUE_SAMPLES, wins / VALUE_SAMPLES

    # ---- after the auction ----

    def post_auction(self, ledger):
        """Read the results, update the reserve state, then (if learning is on) each rival's beliefs."""
        outcome = {}                                            # trade key -> (winner name, payment)
        for company, contracts in ledger.items():
            name = getattr(company, 'name', company)
            for contract in contracts:
                outcome[trade_key(contract.trade)] = (name, contract.payment)
        self._update_reserve(outcome)
        if self.learning:
            self._forget()
            self._learn(outcome)
            if self.reserve != 'absent':
                self._learn_stay_out(outcome)
        self._record(outcome)
        self.offered = []                                       # never reuse a month's trades

    def _update_reserve(self, outcome):
        """Trades nobody won are missing from outcome."""
        saw_10000 = False
        for trade in self.offered:
            key = trade_key(trade)
            if key not in outcome:
                self.reserve = 'absent'                         # nobody won it: a reserve would have
                continue
            winner, payment = outcome[key]
            if (winner == self.agent.name and payment < RESERVE_PRICE - PAY_TOL
                    and abs(payment - self.our_bid.get(key, -1)) <= PAY_TOL
                    and self.potential.get(key) == []):
                # Paid exactly our own bid: nobody bid against us, not even a reserve. Trusted only when
                # no rival could serve the trade, because a rival bidding exactly our amount (same cost
                # code, same ship position) gives the same payment. Seen with clones of our agent.
                self.reserve = 'absent'
            elif abs(payment - RESERVE_PRICE) <= PAY_TOL:
                saw_10000 = True
        if saw_10000 and self.reserve != 'absent':
            self.reserve = 'present'                            # evidence only: proof of absence always wins

    def _forget(self):
        """Pull every belief a little back towards the prior (rivals can change)."""
        for name in self.k_score:
            self.k_score[name] = [LAMBDA * (s - K_PRIOR) + K_PRIOR for s in self.k_score[name]]
            self.reckless[name] = LAMBDA * (self.reckless[name] - RECKLESS_PRIOR) + RECKLESS_PRIOR
            prior = (Q_PRIOR * STAY_PRIOR_WEIGHT, STAY_PRIOR_WEIGHT)
            self.stay[name] = [p + LAMBDA * (v - p) for v, p in zip(self.stay[name], prior)]

    def _learn_stay_out(self, outcome):
        """Count how often each capable rival stays out (needs the reserve; feeds the trade values only).

        Paid 10,000 (or more): nobody bid below the reserve, so every capable rival except the
        winner stayed out. Paid less: someone else bid exactly that. If it was us, skip the trade;
        otherwise we can't see who it was, so each capable rival gets its share of the blame from
        its current odds of bidding (expected counts).
        """
        q = {name: self._q(name) for name in self.stay}        # this month's rates, before updating
        for trade in self.offered:
            key = trade_key(trade)
            if key not in self.potential or key not in outcome:
                continue
            winner, payment = outcome[key]
            others = [name for name in self.potential[key] if name != winner]
            if not others:
                continue
            if payment >= RESERVE_PRICE - PAY_TOL:
                for name in others:
                    self.stay[name][0] += 1
                    self.stay[name][1] += 1
                continue
            if winner != self.agent.name and abs(payment - self.our_bid.get(key, -1)) <= PAY_TOL:
                continue                                        # we set the price: little news about the others
            p_all_out = 1.0
            for name in others:
                p_all_out *= q[name]
            if p_all_out >= 1.0:
                continue
            for name in others:
                p_bid = min(1.0, (1 - q[name]) / (1 - p_all_out))  # P(it bid | at least one of them did)
                self.stay[name][0] += 1 - p_bid
                self.stay[name][1] += 1

    def _learn(self, outcome):
        for trade in self.offered:
            key = trade_key(trade)
            if key not in self.potential:
                continue                                        # pre_auction ran out of time before it
            winner, payment = outcome.get(key, (None, None))
            for name in self.rivals:
                if self.capable.get((name, key)):
                    rival_cost = self.rival_cost.get((name, key))
                    if (winner is None or rival_cost is None or not payment or payment < 0
                            or payment >= RESERVE_PRICE - PAY_TOL):
                        continue                                # says nothing about k
                    ratio = math.log(payment / rival_cost)
                    for i, k in enumerate(K_VALUES):
                        z = (ratio - math.log(k)) / SIGMA
                        if name == winner:
                            likelihood = _phi(z)                               # Case A: its bid <= payment
                        else:
                            likelihood = Q_PRIOR + (1 - Q_PRIOR) * (1 - _phi(z))  # Case B: bid >= payment, or none
                        likelihood = (1 - EPS) * likelihood + EPS
                        self.k_score[name][i] += TEMPER * math.log(likelihood)
                elif name == winner:                            # won a trade it couldn't serve
                    self.reckless[name] += TEMPER * math.log(P_WIN_RECK / P_WIN_NORMAL)
                elif winner is None:                            # it did not bid
                    self.reckless[name] += TEMPER * math.log((1 - P_BID_RECK) / (1 - P_BID_NORMAL))
                else:                                           # it did not win
                    self.reckless[name] += TEMPER * math.log((1 - P_WIN_RECK) / (1 - P_WIN_NORMAL))

    def _record(self, outcome):
        """One row per month for the report: reserve state, payments, timings, each rival's beliefs."""
        self.trace.append({
            'month': len(self.trace) + 1,
            'reserve': self.reserve,
            'trades': len(self.offered),
            'unsold': sum(1 for t in self.offered if trade_key(t) not in outcome),
            'paid_10000': sum(1 for _, p in outcome.values() if abs(p - RESERVE_PRICE) <= PAY_TOL),
            'trades_without_data': len(self.offered) - len(self.potential),
            'pre_auction_ms': self.month['pre_auction_ms'],
            'value_ms': self.month['value_ms'],
            'valued_trades': self.month['valued_trades'],
            'rivals': {name: {'k': [round(p, 3) for p in _softmax(self.k_score[name])],
                              'reckless': round(_sigmoid(self.reckless[name]), 3),
                              'q': round(self._q(name), 3)}
                       for name in self.rivals},
        })
