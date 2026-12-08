"""Real-MABLE regression for the bidding/cost interfaces after team integration."""
import unittest

import group1
from tests.support import run_simulation


class ObservedCompany(group1.Company1):
    def __init__(self, fleet, name):
        super().__init__(fleet, name)
        self.checked_quotes = 0

    def _independent_bid_cost(self, vessel, trade, proposed_schedule):
        before = [(kind, group1.trade_key(t)) for kind, t in vessel.schedule.get_simple_schedule()]
        quote = super()._independent_bid_cost(vessel, trade, proposed_schedule)
        after = [(kind, group1.trade_key(t)) for kind, t in vessel.schedule.get_simple_schedule()]
        if before != after:
            raise AssertionError('Bid quoting mutated a live schedule')
        if quote is not None:
            self.checked_quotes += 1
        return quote


class BiddingInterfaceTests(unittest.TestCase):
    def test_real_quotes_never_mutate_live_schedules(self):
        run = run_simulation(seed=1, trades_per_auction=6, auctions=2,
                             company_class=ObservedCompany)
        self.assertFalse([e for e in run.errors if 'exception' in e.lower()], run.errors)
        self.assertEqual(run.rejections, [])
        self.assertGreater(run.company.checked_quotes, 0)
        self.assertGreater(run.company.diagnostics['bids'], 0)


if __name__ == '__main__':
    unittest.main()
