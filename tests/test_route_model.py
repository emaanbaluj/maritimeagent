"""Route model, vessel snapshot (anchor rules) and incremental cost. Uses fakes from tests.support."""
import unittest

from mable.simulation_space.universe import OnJourney
from mable.transport_operation import CargoCapacity, CargoHold

import group1
from tests.support import FakeSchedule, FakeVessel, LogEntry, search, snapshot, trade

# FakeVessel defaults: speed 10, price 2, idle 0.1/h, ballast 0.005*v^2*t, laden 0.01*v^2*t, loading rate 5,
# loading 3/h, unloading 4/h. A trade B->C of 10 from a vessel at A costs: ballast A->B 10 h (5 -> 10),
# loading 2 h (6 -> 12), laden B->C 10 h (10 -> 20), unloading 2 h (8 -> 16) = 58 and ends at 24.


def route(one_trade):
    return group1.Task(one_trade, True), group1.Task(one_trade, False)


class RouteModelTest(unittest.TestCase):
    def setUp(self):
        self.states, self.ctx = snapshot([FakeVessel(location="A")])
        self.state = self.states[0]

    def test_empty_route(self):
        evaluation = group1.simulate_route(self.state, (), self.ctx)
        self.assertEqual((evaluation.cost, evaluation.end_time, evaluation.end_port), (0.0, 0.0, "A"))

    def test_cost_and_time_of_one_transport(self):
        evaluation = group1.simulate_route(self.state, route(trade("B", "C")), self.ctx)
        self.assertAlmostEqual(evaluation.cost, 58.0)
        self.assertAlmostEqual(evaluation.end_time, 24.0)
        self.assertEqual(evaluation.end_port, "C")

    def test_waits_for_earliest_pickup_and_bills_idle(self):
        evaluation = group1.simulate_route(self.state, route(trade("B", "C", window=(15, None, None, None))),
                                           self.ctx)
        self.assertAlmostEqual(evaluation.cost, 58.0 + 5 * 0.1 * 2.0)  # 5 h idle at 0.1/h, price 2
        self.assertAlmostEqual(evaluation.end_time, 29.0)

    def test_latest_bounds(self):
        late = trade("B", "C", window=(None, 9, None, None))  # arrival at B is 10
        self.assertIsNone(group1.simulate_route(self.state, route(late), self.ctx))
        just_in_time = trade("B", "C", window=(None, 10, None, None))
        self.assertIsNotNone(group1.simulate_route(self.state, route(just_in_time), self.ctx))
        late_drop = trade("B", "C", window=(None, None, None, 21))  # drop-off starts at 22
        self.assertIsNone(group1.simulate_route(self.state, route(late_drop), self.ctx))
        unbounded = trade("B", "C", window=(None, None, None, None))
        self.assertIsNotNone(group1.simulate_route(self.state, route(unbounded), self.ctx))

    def test_capacity_and_cargo_type(self):
        self.assertIsNone(group1.simulate_route(self.state, route(trade("B", "C", amount=150.0)), self.ctx))
        gas = trade("B", "C", cargo_type="Gas")
        self.assertIsNone(group1.simulate_route(self.state, route(gas), self.ctx))
        self.assertFalse(self.state.can_carry(gas))

    def test_two_cargoes_aboard_within_capacity(self):
        one, two = trade("A", "C", amount=60.0), trade("B", "C", amount=40.0)
        tasks = (group1.Task(one, True), group1.Task(two, True), group1.Task(one, False), group1.Task(two, False))
        self.assertIsNotNone(group1.simulate_route(self.state, tasks, self.ctx))
        three = trade("B", "C", amount=41.0)
        tasks = (group1.Task(one, True), group1.Task(three, True), group1.Task(one, False),
                 group1.Task(three, False))
        self.assertIsNone(group1.simulate_route(self.state, tasks, self.ctx))

    def test_cargo_arithmetic_mirrors_mable_exactly(self):
        states, context = snapshot([FakeVessel(location="A", capacity=1.0)])
        cases = [
            [(0.1, True), (0.2, True), (0.1, False), (0.2, False)],  # leaves 2.8e-17 aboard in MABLE
            [(0.1, True), (0.1, False)],
            [(0.5, True), (0.25, True), (0.25, False), (0.5, False)],
        ]
        for case in cases:
            trades = {}
            tasks = []
            for amount, is_pickup in case:
                one = trades.setdefault(amount, trade("A", "A", amount=amount))
                tasks.append(group1.Task(one, is_pickup))
            hold = CargoHold([CargoCapacity(cargo_type="Oil", capacity=1.0, loading_rate=5.0)])
            mable_ok = True
            try:
                for amount, is_pickup in case:
                    (hold.load_cargo if is_pickup else hold.unload_cargo)("Oil", amount)
            except ValueError:
                mable_ok = False
            mable_ok = mable_ok and hold.is_empty()
            model_ok = group1.simulate_route(states[0], tuple(tasks), context) is not None
            self.assertEqual(model_ok, mable_ok, case)

    def test_non_strict_mode_only_estimates(self):
        late = trade("B", "C", window=(None, 1, None, None))
        evaluation = group1.simulate_route(self.state, route(late), self.ctx, strict=False)
        self.assertAlmostEqual(evaluation.cost, 58.0)

    def test_counts_evaluations(self):
        before = self.ctx.evaluations
        group1.simulate_route(self.state, (), self.ctx)
        self.assertEqual(self.ctx.evaluations, before + 1)


class AnchorTest(unittest.TestCase):
    def test_idle_vessel(self):
        states, _ = snapshot([FakeVessel(location="B")], now=7.0)
        self.assertEqual(states[0].status, "idle")
        self.assertEqual((states[0].anchor.port, states[0].anchor.time), ("B", 7.0))
        self.assertEqual(states[0].reissue_surcharge, 0.0)

    def test_waiting_at_first_port(self):
        job = trade("C", "D")
        vessel = FakeVessel(location="C", schedule=FakeSchedule([("PICK_UP", job), ("DROP_OFF", job)]))
        states, _ = snapshot([vessel], now=7.0)
        self.assertEqual(states[0].status, "waiting")
        self.assertEqual((states[0].anchor.port, states[0].anchor.time), ("C", 7.0))
        self.assertEqual(states[0].reissue_surcharge, 0.0)

    def test_sailing_vessel_reports_port_it_left(self):
        job = trade("C", "D")
        vessel = FakeVessel(location="A", schedule=FakeSchedule([("PICK_UP", job), ("DROP_OFF", job)]),
                            journey_log=[LogEntry(0.0)])
        states, _ = snapshot([vessel], now=10.0)
        state = states[0]
        self.assertEqual(state.status, "sailing")
        self.assertEqual((state.anchor.port, state.anchor.time), ("A", 0.0))
        # Leg A->C: 200 in 20 h, 10 h elapsed. Re-issue: 200 in 10 h (speed 20: 0.005*400*10 = 20 -> 40)
        # + idle 10 h (1 -> 2) - original leg (0.005*100*20 = 10 -> 20) = 22.
        self.assertAlmostEqual(state.reissue_surcharge, 22.0)

    def test_on_journey(self):
        job = trade("C", "D")
        vessel = FakeVessel(location=OnJourney(origin="A", destination="C", start_time=3.0),
                            schedule=FakeSchedule([("PICK_UP", job), ("DROP_OFF", job)]))
        states, _ = snapshot([vessel], now=5.0)
        self.assertEqual(states[0].status, "sailing")
        self.assertEqual((states[0].anchor.port, states[0].anchor.time), ("A", 3.0))
        self.assertGreater(states[0].reissue_surcharge, 0.0)

    def test_handling_task_one(self):
        job = trade("A", "B")
        vessel = FakeVessel(location="A", schedule=FakeSchedule([("PICK_UP", job), ("DROP_OFF", job)], handling=True),
                            journey_log=[LogEntry(5.0)])
        states, context = snapshot([vessel], now=6.0)
        state = states[0]
        self.assertEqual(state.status, "handling")
        self.assertEqual(state.anchor.handling_start, 5.0)
        # 1 h of the 2 h loading elapsed: re-billed as idle (0.1 -> 0.2) instead of loading (3 -> 6).
        self.assertAlmostEqual(state.reissue_surcharge, -5.8)
        evaluation = group1.simulate_route(state, state.tasks, context)
        self.assertAlmostEqual(evaluation.end_time, 5.0 + 2 + 10 + 2)
        self.assertAlmostEqual(evaluation.cost, 12 + 20 + 16)  # no travel to task 1, no window check


class IncrementalCostTest(unittest.TestCase):
    def test_common_horizon_idle_fill(self):
        job = trade("B", "C")
        finder = search([FakeVessel(location="A")], [])
        evaluation = group1.simulate_route(finder.states[0], route(job), finder.ctx)
        # 58 of fuel, but 24 h less idling until the horizon (idle 0.1/h * price 2).
        self.assertAlmostEqual(finder.vessel_delta(0, evaluation, True), 58.0 - 4.8)
        self.assertEqual(finder.vessel_delta(0, evaluation, False), 0.0)

    def test_reissue_surcharge_is_added_once(self):
        live = trade("C", "D")
        vessel = FakeVessel(location="A", schedule=FakeSchedule([("PICK_UP", live), ("DROP_OFF", live)]),
                            journey_log=[LogEntry(0.0)])
        finder = search([vessel], [], now=10.0)
        state = finder.states[0]
        base = finder.base[0]
        self.assertAlmostEqual(finder.vessel_delta(0, base, True), state.reissue_surcharge)


if __name__ == "__main__":
    unittest.main()
