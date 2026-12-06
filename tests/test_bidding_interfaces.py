"""Real-MABLE regression for the bidding/cost interfaces after team integration."""
import math
import unittest

import group1
from tests.support import run_simulation


class ObservedLearnedCompany(group1.Company1):
    bidding_policy = 'learned'

    def __init__(self, fleet, name):
        super().__init__(fleet, name)
        self.checked_quotes = 0
        self.usable_rival_snapshots = 0
        self.model_prices = 0

    def _independent_bid_cost(self, vessel, trade, proposed_schedule):
        before = [(kind, group1.trade_key(t)) for kind, t in vessel.schedule.get_simple_schedule()]
        quote = super()._independent_bid_cost(vessel, trade, proposed_schedule)
        after = [(kind, group1.trade_key(t)) for kind, t in vessel.schedule.get_simple_schedule()]
        if before != after:
            raise AssertionError('Bid quoting mutated a live schedule')
        if quote is not None:
            self.checked_quotes += 1
        return quote

    def _snapshot_rival_costs(self, deadline):
        super()._snapshot_rival_costs(deadline)
        self.usable_rival_snapshots += sum(
            row['costs'] is not None and any(math.isfinite(c) for c in row['costs'].values())
            for row in self.snapshot)

    def _model_bid_price(self, index, costs, cost):
        self.model_prices += 1
        price = super()._model_bid_price(index, costs, cost)
        if not cost <= price <= 2 * cost:
            raise AssertionError('Model price escaped independent quote bounds')
        return price


class BiddingInterfaceTests(unittest.TestCase):
    def test_public_copies_produce_quotes_updates_and_real_model_prices(self):
        run = run_simulation(seed=1, trades_per_auction=6, auctions=2,
                             company_class=ObservedLearnedCompany)
        self.assertFalse([e for e in run.errors if 'exception' in e.lower()], run.errors)
        self.assertEqual(run.rejections, [])
        self.assertGreater(run.company.checked_quotes, 0)
        self.assertGreater(run.company.usable_rival_snapshots, 0)
        self.assertGreater(run.company.model_prices, 0)
        self.assertGreater(run.company.diagnostics['posterior_updates'], 0)


if __name__ == '__main__':
    unittest.main()
