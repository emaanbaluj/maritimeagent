"""Opponents for local tournament-style tests. Not submission code.

They stand in for the kinds of behaviour seen in the preliminary tournament:
- ReserveAgent: the organisers' Company0, bidding 10,000 on every trade.
- CostPlusAgent: bids an approximate cost times a fixed factor. The cost counts
  cargo handling and laden sailing only (no empty repositioning), so with a low
  factor it underbids, like several prelim agents did.
- RecklessAgent: like the prelim's Company4. Bids on every trade, including ones
  its ships cannot carry, then delivers what it can and takes the penalties.
"""
from mable.cargo_bidding import TradingCompany
from mable.transport_operation import Bid

RESERVE_BID = 10_000


class ReserveAgent(TradingCompany):
    def pre_inform(self, trades, time):
        pass

    def inform(self, trades, *args, **kwargs):
        return [Bid(amount=RESERVE_BID, trade=trade) for trade in trades]

    def receive(self, contracts, auction_ledger=None, *args, **kwargs):
        pass


class _SimpleCostAgent(TradingCompany):
    """Append-only feasible scheduling with a bounded number of trades per auction."""
    factor = 1.0
    max_trades_per_ship = 2

    def pre_inform(self, trades, time):
        pass

    def laden_cost(self, vessel, trade):
        handling = vessel.get_loading_time(trade.cargo_type, trade.amount)
        distance = self.headquarters.get_network_distance(trade.origin_port, trade.destination_port)
        travel = vessel.get_travel_time(distance)
        consumption = (vessel.get_loading_consumption(handling)
                       + vessel.get_unloading_consumption(handling)
                       + vessel.get_laden_consumption(travel, vessel.speed))
        return vessel.get_cost(consumption)

    def plan(self, trades):
        schedules, selected = {}, []
        for trade in trades:
            for vessel in self.fleet:
                if vessel.capacity(trade.cargo_type) < trade.amount:
                    continue
                schedule = schedules.get(vessel, vessel.schedule).copy()
                schedule.add_transportation(trade)
                if schedule.verify_schedule():
                    schedules[vessel] = schedule
                    selected.append((trade, vessel))
                    break
        return schedules, selected

    def candidates(self, trades):
        return list(trades)[:self.max_trades_per_ship * len(self.fleet)]

    def inform(self, trades, *args, **kwargs):
        _, selected = self.plan(self.candidates(trades))
        return [Bid(amount=self.laden_cost(vessel, trade) * self.factor, trade=trade)
                for trade, vessel in selected]

    def receive(self, contracts, auction_ledger=None, *args, **kwargs):
        schedules, _ = self.plan([contract.trade for contract in contracts])
        self.apply_schedules(schedules)


def cost_plus_agent(factor, shortest_first=False):
    """Make a CostPlusAgent class with the given bid factor."""
    class CostPlusAgent(_SimpleCostAgent):
        def candidates(self, trades):
            trades = list(trades)
            if shortest_first:
                trades.sort(key=lambda t: self.headquarters.get_network_distance(t.origin_port, t.destination_port))
            return trades[:self.max_trades_per_ship * len(self.fleet)]
    CostPlusAgent.factor = factor
    CostPlusAgent.__name__ = f'CostPlusAgent_{factor:g}{"_short" if shortest_first else ""}'
    return CostPlusAgent


class RecklessAgent(_SimpleCostAgent):
    """Bids on every trade at a cheap price using its biggest ship's costs."""
    factor = 1.0

    def inform(self, trades, *args, **kwargs):
        biggest = max(self.fleet, key=lambda vessel: vessel.capacity('Oil'))
        return [Bid(amount=self.laden_cost(biggest, trade) * self.factor, trade=trade) for trade in trades]
