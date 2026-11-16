"""Construction (insertion positions, coverage, orderings), selection and positioning. Uses fakes."""
import unittest

import group1
from tests.support import FakeSchedule, FakeVessel, LogEntry, contract, search, trade


def candidate(complete, cost, income=0.0, positioning=(0, 0.0)):
    return group1.Candidate(None, complete, cost, income, positioning, 0.0)


class InsertionTest(unittest.TestCase):
    def test_never_before_leg_in_progress_and_live_order_kept(self):
        live = trade("A", "E")
        vessel = FakeVessel(location="A", schedule=FakeSchedule([("PICK_UP", live), ("DROP_OFF", live)]))
        awards = [contract(trade("A", "B")), contract(trade("B", "C"))]
        finder = search([vessel], awards)
        plan = finder.build_plan("receipt order", awards, budgeted=False)
        self.assertEqual(len(plan.assigned), 2)
        for _trade, pickup, drop_off in plan.insertions[0]:
            self.assertGreaterEqual(pickup, 2)
            self.assertLessEqual(pickup, drop_off)
        live_tasks = [task for task in plan.routes[0] if task.trade == live]
        self.assertEqual(tuple(live_tasks), finder.states[0].tasks)

    def test_empty_live_schedule_allows_first_position(self):
        awards = [contract(trade("C", "D")), contract(trade("A", "B"))]
        finder = search([FakeVessel(location="A")], awards)
        plan = finder.build_plan("receipt order", awards, budgeted=False)
        self.assertEqual(len(plan.assigned), 2)
        # A->B is on the way to C, so it is inserted before the earlier award.
        self.assertEqual([task.port for task in plan.routes[0]], ["A", "B", "C", "D"])

    def test_cheapest_vessel_wins(self):
        award = contract(trade("A", "B"))
        finder = search([FakeVessel(name="far", location="E"), FakeVessel(name="near", location="A")], [award])
        plan = finder.build_plan("receipt order", [award], budgeted=False)
        self.assertEqual(plan.assigned[0][1], 1)

    def test_each_award_at_most_once(self):
        awards = [contract(trade("A", "B")), contract(trade("B", "C")), contract(trade("C", "D"))]
        finder = search([FakeVessel(name="one", location="A"), FakeVessel(name="two", location="D")], awards)
        plan = finder.build_plan("receipt order", awards, budgeted=False)
        trades = [assigned.trade for assigned, _index in plan.assigned]
        self.assertEqual(len(trades), 3)
        self.assertEqual(len({id(t) for t in trades}), 3)
        self.assertEqual(sum(len(insertions) for insertions in plan.insertions), 3)

    def test_unsatisfiable_awards_are_reported(self):
        gas = contract(trade("A", "B", cargo_type="Gas"))
        too_late = contract(trade("E", "A", window=(None, 1, None, None)))
        finder = search([FakeVessel(location="A")], [gas, too_late])
        plan = finder.build_plan("receipt order", [gas, too_late], budgeted=False)
        reasons = {id(c): reason for c, reason in plan.unscheduled}
        self.assertIn("no vessel can carry", reasons[id(gas)])
        self.assertIn("no feasible insertion", reasons[id(too_late)])

    def test_empty_fleet(self):
        award = contract(trade("A", "B"))
        finder = search([], [award])
        plan = finder.build_plan("receipt order", [award], budgeted=False)
        self.assertEqual(plan.unscheduled[0][1], "no vessel available")
        self.assertFalse(finder.evaluate(plan).complete)

    def test_budget_exhaustion_returns_no_plan(self):
        award = contract(trade("A", "B"))
        finder = search([FakeVessel(location="A")], [award], deadline=0.0)
        self.assertIsNone(finder.build_plan("tightest", [award]))
        self.assertIsNotNone(finder.build_plan("receipt order", [award], budgeted=False))

    def test_dynamic_ordering_finds_complete_plan_receipt_order_misses(self):
        # X: both vessels can carry it; "big" (at B) is cheaper. Y: only "big" can carry it, and big cannot do both.
        x = contract(trade("B", "E", amount=10.0, window=(None, 15, 200, None)))
        y = contract(trade("D", "C", amount=50.0, window=(None, 25, None, 60)))
        big = FakeVessel(name="big", location="B", capacity=55.0)
        small = FakeVessel(name="small", location="A", capacity=20.0)
        finder = search([big, small], [x, y])
        receipt = finder.evaluate(finder.build_plan("receipt order", [x, y], budgeted=False))
        dynamic = finder.evaluate(finder.build_plan("fewest options first", [x, y], dynamic=True))
        self.assertFalse(receipt.complete)
        self.assertTrue(dynamic.complete)
        self.assertIs(group1.select([receipt, dynamic], group1.PostAuctionSettings()), dynamic)

    def test_sailing_vessel_pays_reissue_surcharge(self):
        live = trade("C", "D")
        sailing = FakeVessel(name="sailing", location="A", journey_log=[LogEntry(0.0)],
                             schedule=FakeSchedule([("PICK_UP", live), ("DROP_OFF", live)]))
        award = contract(trade("D", "E"))
        finder = search([sailing], [award], now=10.0)
        best, options = finder.best_insertion(finder.empty_plan("x"), award)
        self.assertGreater(options, 0)
        route_delta = (best.evaluation.cost - finder.base[0].cost
                       - finder.states[0].idle_rate * (best.evaluation.end_time - finder.base[0].end_time))
        self.assertAlmostEqual(best.delta, route_delta + finder.states[0].reissue_surcharge)


class OrderingTest(unittest.TestCase):
    def test_single_award_has_no_extra_orderings(self):
        award = contract(trade("A", "B"))
        self.assertEqual(search([FakeVessel()], [award]).orderings(), [])

    def test_orderings_are_distinct_and_bounded(self):
        awards = [contract(trade("A", "B", window=(None, 30 - i, None, None)), payment=i) for i in range(5)]
        starts = search([FakeVessel()], awards).orderings()
        self.assertTrue(starts[0][2])  # dynamic first
        static = [tuple(id(c) for c in ordering) for _label, ordering, dynamic in starts if not dynamic]
        self.assertEqual(len(static), len(set(static)))
        self.assertNotIn(tuple(id(c) for c in awards), static)  # receipt order is Stage A
        self.assertLessEqual(len(starts), group1.PostAuctionSettings().num_orderings - 1)


class SelectionTest(unittest.TestCase):
    settings = group1.PostAuctionSettings()

    def test_complete_beats_partial(self):
        partial = candidate(False, 0.0, income=1e9, positioning=(9, 0.0))
        complete = candidate(True, 1e6, income=-1e6)
        self.assertIs(group1.select([partial, complete], self.settings), complete)

    def test_lowest_cost_among_complete(self):
        cheap, dear = candidate(True, 100.0), candidate(True, 200.0)
        self.assertIs(group1.select([dear, cheap], self.settings), cheap)

    def test_positioning_only_within_near_tie_window(self):
        # window = max(0.5% of 100, 1.0) = 1.0
        base = candidate(True, 100.0, positioning=(0, 0.0))
        near = candidate(True, 100.9, positioning=(1, 0.0))
        far = candidate(True, 101.5, positioning=(5, 0.0))
        self.assertIs(group1.select([base, near, far], self.settings), near)
        self.assertIs(group1.select([base, far], self.settings), base)

    def test_partial_plans_ranked_by_income(self):
        low, high = candidate(False, 0.0, income=-50.0), candidate(False, 10.0, income=40.0)
        self.assertIs(group1.select([low, high], self.settings), high)


class PositioningTest(unittest.TestCase):
    def test_counts_reachable_forecasts_and_access_cost(self):
        finder = search([FakeVessel(name="west", location="A"), FakeVessel(name="east", location="E")], [])
        ends = finder.ends(finder.empty_plan("x"))
        reachable = trade("B", "C", window=(None, 20, None, None))  # west reaches B at 10
        unreachable = trade("D", "C", window=(None, 5, None, None))
        score = group1.positioning_score(finder.states, ends, [reachable, unreachable], 0.0, finder.ctx)
        self.assertEqual(score[0], 1)
        self.assertAlmostEqual(score[1], -10.0)  # ballast A->B: 0.005*100*10 = 5 -> cost 10

    def test_forecast_book_expires_with_its_auction(self):
        book = group1.ForecastBook()
        book.record([trade("A", "B")], 720)
        self.assertEqual(len(book.active(0)[0]), 1)
        self.assertEqual(book.active(720), ([], None))


class PenaltyTest(unittest.TestCase):
    def test_largest_oil_vessel_from_its_end_position(self):
        small = FakeVessel(name="small", location="A", capacity=10.0)
        big = FakeVessel(name="big", location="B", capacity=100.0)
        finder = search([small, big], [])
        ends = finder.penalty_ends(finder.empty_plan("x"))
        fuel = group1.estimated_default_fuel(trade("C", "D", amount=10.0), finder.states, ends, finder.ctx)
        # big at B: ballast B->C 10 h (5), loading 2 h twice (2 * 6), laden C->D 10 h (10) -> 27 * price 2.
        self.assertAlmostEqual(fuel, 54.0)


if __name__ == "__main__":
    unittest.main()
