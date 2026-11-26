"""Group 1 trading company: bidding, scheduling and cost estimation.

Monetary cost surface used by bidding/scheduling:
- schedule_operating_cost: fuel cost of executing a (remaining) schedule
- estimate_trade: (standalone, incremental) money quotes for adding a trade
- predict_cost: single quote for bids / rival proxies (incremental when possible)

Scheduling search stays greedy (lowest marginal cost across the fleet) for now;
costs use the estimators above.
"""
import math

from loguru import logger

from mable.cargo_bidding import TradingCompany
from mable.transport_operation import ScheduleProposal, Bid


class Company1(TradingCompany):
    def pre_inform(self, trades, time):
        pass

    def inform(self, trades, *args, **kwargs):
        proposed_scheduling = self.propose_schedules(trades)
        bids = []
        for trade in proposed_scheduling.scheduled_trades:
            cost = proposed_scheduling.costs.get(trade)
            if cost is None:
                # Recover assigned vessel and re-quote with the same estimator.
                for vessel, schedule in proposed_scheduling.schedules.items():
                    if trade in schedule.get_scheduled_trades():
                        cost = self.predict_cost(vessel, trade, schedule=vessel.schedule)
                        break
            if isinstance(cost, (int, float)) and math.isfinite(cost) and cost > 0:
                bids.append(Bid(amount=cost, trade=trade))
            else:
                logger.debug(f"No valid cost for {trade}; not bidding.")
        logger.debug(f"Bidding on {len(bids)} of {len(trades)} trades.")
        return bids

    def receive(self, contracts, auction_ledger=None, *args, **kwargs):
        trades = [one_contract.trade for one_contract in contracts]
        if not trades:
            return
        scheduling_proposal = self.propose_schedules(trades)
        unscheduled = [t for t in trades if t not in scheduling_proposal.scheduled_trades]
        if unscheduled:
            logger.warning(f"Won {len(unscheduled)} trade(s) that could not be scheduled.")
        self.apply_schedules(scheduling_proposal.schedules)



# Cost estimation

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

        Used by ScheduleProposal.costs and as a public rival-cost proxy.
        If vessel is None, returns None (caller should abstain).
        """
        if vessel is None:
            return None
        estimate = self.estimate_trade(vessel, trade, schedule=schedule)
        if estimate is None:
            return None
        return estimate[1]

    # ------------------------------------------------------------------
    # Scheduling
    # ------------------------------------------------------------------

    def propose_schedules(self, trades):
        """Greedy assignment with marginal-cost quotes for each accepted trade.

        Among vessels that can verify the appended trade, pick the lowest
        incremental cost. Costs dict is accumulated across all assignments.
        """
        schedules = {}
        scheduled_trades = []
        costs = {}
        for current_trade in trades:
            best = None  # (incremental, vessel, new_schedule, standalone)
            for current_vessel in self._fleet:
                current_vessel_schedule = schedules.get(
                    current_vessel, current_vessel.schedule)
                estimate = self.estimate_trade(
                    current_vessel, current_trade, schedule=current_vessel_schedule)
                if estimate is None:
                    continue
                standalone, incremental = estimate
                new_schedule = current_vessel_schedule.copy()
                new_schedule.add_transportation(current_trade)
                if not new_schedule.verify_schedule():
                    continue
                if best is None or incremental < best[0]:
                    best = (incremental, current_vessel, new_schedule, standalone)
            if best is not None:
                incremental, vessel, new_schedule, standalone = best
                schedules[vessel] = new_schedule
                scheduled_trades.append(current_trade)
                costs[current_trade] = incremental
                logger.debug(
                    f"Assigned {current_trade} to {getattr(vessel, 'name', vessel)}: "
                    f"incremental={incremental:.2f}, standalone={standalone:.2f}")
            else:
                logger.debug(f"No feasible vessel for {current_trade}.")
        return ScheduleProposal(schedules, scheduled_trades, costs)