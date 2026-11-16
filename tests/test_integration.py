"""Real-MABLE integration tests (each runs a full simulation in a temporary directory)."""
import unittest
from unittest import mock

import group1
from tests.support import run_simulation


class IntegrationTest(unittest.TestCase):
    def assert_clean(self, run):
        self.assertEqual(run.rejections, [], "MABLE rejected a schedule")
        self.assertFalse([e for e in run.errors if "exception" in e], run.errors)
        self.assertTrue(run.results, "receive() was never recorded")
        for result in run.results:
            self.assertEqual(result.rejections, [], f"model/MABLE mismatch at t={result.time}")

    def assert_nothing_concealed(self, run):
        """Every award is delivered, still scheduled at the end of the run, or was reported as unscheduled."""
        reported = [trade for result in run.results for trade, _reason, _fuel in result.unscheduled]
        reported += [trade for result in run.results for trade in result.expired]
        still_scheduled = [trade for vessel in run.company.fleet for trade in vessel.schedule.get_scheduled_trades()]
        for contract in run.contracts:
            self.assertTrue(contract.fulfilled or contract.trade in still_scheduled or contract.trade in reported,
                            f"award concealed: {contract.trade}")

    def test_competitive_run(self):
        run = run_simulation(seed=1, trades_per_auction=5, auctions=6)
        self.assert_clean(run)
        self.assert_nothing_concealed(run)
        self.assertGreater(len(run.contracts), 0)

    def test_solo_stress_long_schedules(self):
        run = run_simulation(seed=2, trades_per_auction=30, auctions=4, fleet=(2, 2, 2), competitors=False)
        self.assert_clean(run)
        self.assert_nothing_concealed(run)
        self.assertLess(max(result.runtime for result in run.results), 0.6 * 60)
        self.assertTrue(any(result.label not in ("receipt order", "nothing to schedule") for result in run.results),
                        "multi-start never improved on receipt order")

    def test_small_timeout_is_respected(self):
        run = run_simulation(seed=3, trades_per_auction=30, auctions=3, fleet=(2, 2, 2), competitors=False,
                             timeout=5)
        self.assert_clean(run)
        self.assertLess(max(result.runtime for result in run.results), 0.8 * 5)

    def test_failure_after_stage_a_keeps_verified_plan(self):
        with mock.patch.object(group1.Search, "orderings", side_effect=RuntimeError("injected failure")):
            run = run_simulation(seed=1, trades_per_auction=5, auctions=4)
        self.assertTrue(any("ran into an exception while operating 'receive'" in e for e in run.errors), run.errors)
        self.assertTrue(any("post-auction: receive() failed" in e for e in run.errors))
        self.assertEqual(run.rejections, [])
        self.assert_nothing_concealed(run)
        stage_a = [result for result in run.results if result.outstanding]
        self.assertTrue(stage_a)
        for result in stage_a:
            self.assertEqual(result.label, "receipt order")
            self.assertEqual(len(result.scheduled) + len(result.unscheduled), result.outstanding)

    def test_fallback_when_model_plan_fails_validation(self):
        original = group1.Publisher.problems

        def problems(publisher, plan, schedules):
            if plan.label == "receipt order":
                return ["injected mismatch"]
            return original(publisher, plan, schedules)

        with mock.patch.object(group1.Publisher, "problems", problems), \
                mock.patch.object(group1.Search, "orderings", lambda search: []):
            run = run_simulation(seed=1, trades_per_auction=5, auctions=4)
        self.assertEqual(run.rejections, [])
        self.assert_nothing_concealed(run)
        stage_a = [result for result in run.results if result.outstanding]
        self.assertTrue(stage_a)
        for result in stage_a:
            self.assertEqual(result.label, "fallback: append and verify")
            self.assertEqual(result.rejections, [("receipt order", ["injected mismatch"])])

    def test_only_changed_vessels_are_submitted(self):
        submissions = []
        original = group1.Company1.apply_schedules

        def apply_schedules(company, schedules):
            for vessel, schedule in schedules.items():
                submissions.append((len(schedule.get_simple_schedule()), len(vessel.schedule.get_simple_schedule())))
            original(company, schedules)

        with mock.patch.object(group1.Company1, "apply_schedules", apply_schedules):
            run = run_simulation(seed=2, trades_per_auction=15, auctions=4, fleet=(2, 2, 2), competitors=False)
        self.assert_clean(run)
        self.assertTrue(submissions)
        for new_length, live_length in submissions:
            self.assertGreater(new_length, live_length)


if __name__ == "__main__":
    unittest.main()
