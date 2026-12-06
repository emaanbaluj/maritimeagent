"""Auction-layer integration tests; do not prescribe the team's route algorithm."""
import math
import unittest
from dataclasses import dataclass, replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import group1 as agent


@dataclass(frozen=True)
class Port:
    name: str


@dataclass(frozen=True)
class Trade:
    origin_port: Port = Port('A')
    destination_port: Port = Port('B')
    cargo_type: str = 'Oil'
    amount: float = 10
    time: int = 0
    earliest_pickup: int = 0
    latest_pickup: int = 10
    earliest_drop_off: int = 0
    latest_drop_off: int = 20


class IntegrationTests(unittest.TestCase):
    def company(self, trades, quotes, policy='cost'):
        company = agent.Company1([], 'Candidate')
        company.bidding_policy = policy
        company.headquarters = SimpleNamespace(get_companies=lambda: [])
        schedule = SimpleNamespace(get_simple_schedule=lambda: [
            task for trade in trades for task in [('PICK_UP', trade), ('DROP_OFF', trade)]])
        company.propose_schedules = Mock(return_value=SimpleNamespace(
            scheduled_trades=trades, costs=quotes, schedules={object(): schedule}))
        company._independent_bid_cost = Mock(return_value=100)
        company.apply_schedules = Mock()
        # receive() hands awards to the post-auction planner, which is tested
        # in tests/; stub it here so these tests cover only the auction layer.
        company._post_auction = Mock(spec=agent.PostAuctionPlanner)
        company._post_auction.last_result = SimpleNamespace(unscheduled=[])
        return company

    def test_default_prices_only_scheduler_selected_work(self):
        a, b = Trade(), Trade(amount=20)
        company = self.company([a], {a: 100})
        bids = company.inform([a, b])
        self.assertEqual([(bid.trade, bid.amount) for bid in bids], [(a, 100)])
        company.propose_schedules.assert_called_once_with([a, b])
        self.assertEqual(company.bidding_policy, 'cost')

    def test_missing_cost_requires_independent_quote_on_assigned_vessel(self):
        trade, vessel = Trade(), object()
        company = self.company([trade], {})
        company.propose_schedules.return_value.schedules = {
            vessel: SimpleNamespace(get_simple_schedule=lambda: [('PICK_UP', replace(trade))])}
        company._independent_bid_cost = Mock(return_value=123)
        self.assertEqual(company.inform([trade])[0].amount, 123)
        company._independent_bid_cost.assert_called_once_with(
            vessel, trade, company.propose_schedules.return_value.schedules[vessel])

    def test_invalid_or_missing_quotes_abstain(self):
        trade = Trade()
        for value in (-1, math.nan, math.inf):
            company = self.company([trade], {trade: value})
            self.assertEqual(company.inform([trade]), [])
        company = self.company([trade], {})
        company._independent_bid_cost.return_value = None
        self.assertEqual(company.inform([trade]), [])

    def test_bundle_discount_and_zero_delta_do_not_create_underpriced_bids(self):
        trade = Trade()
        for mode, expected in (('cost', 11), ('markup', 22), ('learned', 22)):
            for bundled in (0, 1):
                company = self.company([trade], {trade: bundled}, mode)
                company._independent_bid_cost.return_value = 11
                self.assertEqual(company.inform([trade])[0].amount, expected)

    def test_bundle_quote_cannot_override_infeasible_singleton(self):
        trade = Trade()
        company = self.company([trade], {trade: 100})
        company._independent_bid_cost.return_value = None
        self.assertEqual(company.inform([trade]), [])

    def test_duplicate_trades_and_empty_auction_do_not_call_scheduler(self):
        trade = Trade()
        company = self.company([], {})
        self.assertEqual(company.inform([trade, replace(trade)]), [])
        self.assertEqual(company.inform([]), [])
        company.propose_schedules.assert_not_called()

    def test_explicit_pricing_modes_keep_scheduler_assignments(self):
        trade = Trade()
        for mode, expected in (('cost', 100), ('markup', 200), ('learned', 200)):
            company = self.company([trade], {trade: 100}, mode)
            # No rivals => sole bidder: model pricing should select its cap.
            self.assertEqual(company.inform([trade])[0].amount, expected)

    def test_no_awards_learns_without_touching_schedules(self):
        trade = Trade()
        company = self.company([], {})
        company.beliefs['Rival'] = agent.RivalBelief()
        company.snapshot = [{'trade': trade, 'costs': {'Rival': 100}, 'bid': None}]
        before = company.beliefs['Rival'].weights[:]
        company.receive([], {})
        self.assertNotEqual(before, company.beliefs['Rival'].weights)
        company._post_auction.receive.assert_called_once_with(company, [])
        company.apply_schedules.assert_not_called()
        company.propose_schedules.assert_not_called()

    def test_receive_delegates_awards_to_post_auction_planner(self):
        # Awards are scheduled by the post-auction planner, not by re-running
        # the pre-auction proposal, which assumed every bid would win.
        trade = Trade()
        company = self.company([trade], {trade: 100})
        contract = SimpleNamespace(trade=trade, payment=150)
        company.receive([contract], None)
        company._post_auction.receive.assert_called_once_with(company, [contract])
        company.propose_schedules.assert_not_called()
        self.assertEqual(company.diagnostics['unscheduled_awards'], 0)

    def test_unscheduled_awards_are_counted(self):
        trade = Trade()
        company = self.company([trade], {trade: 100})
        company._post_auction.last_result = SimpleNamespace(unscheduled=[trade])
        company.receive([SimpleNamespace(trade=trade, payment=150)], None)
        self.assertEqual(company.diagnostics['unscheduled_awards'], 1)

    def test_own_bid_equal_payment_is_not_used_as_winner_bid(self):
        trade = Trade()
        company = self.company([trade], {trade: 100})
        company.beliefs['Rival'] = agent.RivalBelief()
        company.snapshot = [{'trade': trade, 'costs': {'Rival': 100}, 'bid': 100}]
        contract = SimpleNamespace(trade=replace(trade), payment=100)
        company.receive([contract], {'Candidate': [contract]})
        self.assertEqual(company.diagnostics['posterior_updates'], 0)
        self.assertEqual(company.diagnostics['ambiguous_updates_skipped'], 1)

    def test_unknown_rival_quote_is_not_treated_as_abstention(self):
        trade = Trade()
        company = self.company([trade], {trade: 100})
        vessel = SimpleNamespace(capacity=lambda cargo: 100)
        company.headquarters.get_companies = lambda: [SimpleNamespace(name='Rival', fleet=[vessel])]
        company._standalone_trade_cost = Mock(return_value=math.nan)
        company.inform([trade])
        self.assertIsNone(company.snapshot[0]['costs'])
        company.receive([], {})
        self.assertEqual(company.diagnostics['posterior_updates'], 0)

    def test_capacity_incompatibility_and_preauction_snapshot(self):
        trade = Trade()
        company = self.company([trade], {trade: 100})
        vessel = SimpleNamespace(capacity=lambda cargo: 0)
        company.headquarters.get_companies = lambda: [SimpleNamespace(name='Rival', fleet=[vessel])]
        company._standalone_trade_cost = Mock(side_effect=AssertionError('incompatible vessel must not be priced'))
        company.inform([trade])
        self.assertEqual(company.snapshot[0]['costs'], {'Rival': math.inf})
        company._standalone_trade_cost = Mock(side_effect=AssertionError('no post-auction repricing'))
        company.receive([], {})

    def test_public_rival_proxy_never_accesses_schedule(self):
        class PublicVessel:
            def capacity(self, cargo):
                return 100

            @property
            def schedule(self):
                raise AssertionError('public rival schedule must never be read')

        trade = Trade()
        company = self.company([trade], {trade: 100})
        vessel = PublicVessel()
        company.headquarters.get_companies = lambda: [SimpleNamespace(name='Rival', fleet=[vessel])]
        company._standalone_trade_cost = Mock(return_value=90)
        company.predict_cost = Mock(side_effect=AssertionError('marginal estimator cannot price public copies'))
        company.inform([trade])
        self.assertEqual(company.snapshot[0]['costs'], {'Rival': 90})
        # A public win with our price below the payment supplies usable evidence.
        contract = SimpleNamespace(trade=replace(trade), payment=120)
        company.receive([contract], {'Candidate': [contract]})
        self.assertEqual(company.diagnostics['posterior_updates'], 1)

    def test_singleton_projection_preserves_commitments_and_live_schedule(self):
        old, first, second = Trade(amount=5), Trade(amount=10), Trade(amount=20)

        class Schedule:
            def __init__(self, tasks, valid=True):
                self.tasks, self.valid = list(tasks), valid
            def copy(self):
                return Schedule(self.tasks, self.valid)
            def get_simple_schedule(self):
                return self.tasks[:]
            def add_transportation(self, trade, pickup, delivery):
                self.tasks.insert(pickup - 1, ('PICK_UP', trade))
                self.tasks.insert(delivery, ('DROP_OFF', trade))
            def verify_schedule(self):
                return self.valid

        current = Schedule([('PICK_UP', old), ('DROP_OFF', old)])
        proposed = Schedule(current.tasks + [('PICK_UP', first), ('DROP_OFF', first),
                                             ('PICK_UP', second), ('DROP_OFF', second)])
        vessel = SimpleNamespace(schedule=current)
        company = agent.Company1([], 'Candidate')
        company.headquarters = SimpleNamespace(current_time=0)
        company._standalone_trade_cost = Mock(return_value=11)
        state = SimpleNamespace(tasks=tuple(agent.Task(t, k == 'PICK_UP') for k, t in current.tasks),
                                idle_rate=0, reissue_surcharge=3)
        with patch.object(agent, 'snapshot_vessel', return_value=state), \
                patch.object(agent, 'simulate_route', side_effect=[
                    agent.RouteEval(10, 1, None), agent.RouteEval(24, 2, None)]) as simulate:
            self.assertEqual(company._independent_bid_cost(vessel, second, proposed), 17)
            tasks = simulate.call_args_list[1].args[1]
            self.assertEqual([task.trade for task in tasks], [old, old, second, second])
        self.assertEqual(current.tasks, [('PICK_UP', old), ('DROP_OFF', old)])
        self.assertEqual(len(proposed.tasks), 6)
        current.valid = False
        self.assertIsNone(company._independent_bid_cost(vessel, second, proposed))

    def test_instances_do_not_share_beliefs(self):
        first, second = agent.Company1([], 'A'), agent.Company1([], 'B')
        first.beliefs['Rival'] = agent.RivalBelief()
        self.assertEqual(second.beliefs, {})

    def test_receive_reserves_callback_budget_for_learning(self):
        company = agent.Company1([], 'Candidate')
        defaults = agent.PostAuctionSettings()
        configured = company._post_auction.settings
        self.assertAlmostEqual(configured.search_fraction, .45)
        self.assertAlmostEqual(configured.finalise_fraction, .60)
        self.assertIsNone(configured.timeout_seconds)  # Still honours simulator timeout.
        self.assertEqual(defaults.search_fraction, .6)
        self.assertEqual(defaults.finalise_fraction, .8)


if __name__ == '__main__':
    unittest.main()
