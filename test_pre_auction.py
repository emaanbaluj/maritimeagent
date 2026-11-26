
import math
import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import group1


class Trade:
    def __init__(self, origin, destination, amount=1):
        self.origin_port = origin
        self.destination_port = destination
        self.amount = amount
        self.cargo_type = "Oil"


class Vessel:
    def __init__(self, name, location):
        self.name = name
        self.location = location
        self.schedule = SimpleNamespace(get_insertion_points=lambda: [1])


class State:
    def __init__(self, vessel, index):
        self.vessel = vessel
        self.index = index
        self.tasks = ()
        self.idle_rate = 0.0
        self.reissue_surcharge = 0.0

    def can_carry(self, trade):
        return True


def evaluate(state, tasks, context):
    context.evaluations += 1
    positions = {"A": 0, "B": 10, "C": 11}
    position = positions[state.vessel.location]
    total = 0.0

    for task in tasks:
        destination = positions[task.port]
        total += abs(position - destination)
        position = destination

    return group1.RouteEval(total, len(tasks), position)


class PreAuctionTests(unittest.TestCase):
    def test_greedy_picks_cheaper_vessel(self):
        states = [
            State(Vessel("far", "A"), 0),
            State(Vessel("near", "B"), 1),
        ]
        context = SimpleNamespace(evaluations=0)
        request = Trade("B", "C")

        with patch.object(group1, "simulate_route", side_effect=evaluate):
            search = group1.PreAuctionSearch(
                states,
                context,
                group1.PreAuctionSettings(mode="greedy"),
                math.inf,
            )
            plan = search.construct([request], "greedy")

        self.assertEqual(plan.count, 1)
        self.assertEqual(len(plan.insertions[0]), 0)
        self.assertEqual(len(plan.insertions[1]), 1)
        self.assertEqual(
            [task.is_pickup for task in plan.routes[1]],
            [True, False],
        )

    def test_multi_start_orders(self):
        requests = [
            Trade("A", "B", 1),
            Trade("B", "C", 2),
            Trade("C", "A", 3),
        ]
        planner = group1.PreAuctionPlanner(
            group1.PreAuctionSettings(mode="multi_start", restarts=5)
        )
        orders = planner._orderings(requests, random.Random(4))

        self.assertEqual(len(orders), 5)
        self.assertEqual(orders[0][1], requests)
        self.assertEqual(orders[3][1], list(reversed(requests)))

    def test_annealing_neighbour(self):
        requests = [
            Trade("A", "B"),
            Trade("B", "C"),
            Trade("C", "A"),
        ]
        planner = group1.PreAuctionPlanner(
            group1.PreAuctionSettings(mode="annealing")
        )
        changed = planner._neighbour(requests, random.Random(4))

        self.assertCountEqual(requests, changed)
        self.assertNotEqual(requests, changed)


if __name__ == "__main__":
    unittest.main()
