from mable.cargo_bidding import TradingCompany
from mable.transport_operation import ScheduleProposal, Bid
from loguru import logger

## DEFAULT IMPLEMENTATION ##

class Company1(TradingCompany):
    def pre_inform(self, trades, time):
        pass

    def inform(self, trades, *args, **kwargs):
        proposed_scheduling = self.propose_schedules(trades)
        scheduled_trades = proposed_scheduling.scheduled_trades
        trades_and_costs = [
            (x, proposed_scheduling.costs[x]) if x in proposed_scheduling.costs
            else (x, 1000)
            for x in scheduled_trades]
        bids = [Bid(amount=cost, trade=one_trade) for one_trade, cost in trades_and_costs]
        return bids

    def receive(self, contracts, auction_ledger=None, *args, **kwargs):
        trades = [one_contract.trade for one_contract in contracts]
        scheduling_proposal = self.propose_schedules(trades)
        self.apply_schedules(scheduling_proposal.schedules)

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
