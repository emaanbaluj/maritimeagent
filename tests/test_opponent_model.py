"""Unit tests for the opponent model (group1.OpponentModel) and value ranking in the pre-auction planner.

No MABLE game is run: each test builds an OpponentModel around a fake "us", fills in one month's
pre-auction data by hand (which rivals could serve each trade and at what cost), feeds it an auction
result in MABLE's ledger shape, and checks the beliefs or trade values that come out.
"""
import math
import random
import unittest
from collections import Counter
from types import SimpleNamespace

import group1
from group1 import (K_PRIOR, LAMBDA, Q_PRIOR, RECKLESS_PRIOR, RESERVE_PRICE, STAY_PRIOR_WEIGHT,
                    OpponentModel, _sigmoid, _softmax, trade_key)

US = 'Company1'


class FakeTrade:
    """Just the fields trade_key reads. Hashable by identity, like MABLE's trades."""
    _count = 0

    def __init__(self, amount=10.0):
        FakeTrade._count += 1
        n = FakeTrade._count
        self.origin_port = SimpleNamespace(name=f'Origin{n}')
        self.destination_port = SimpleNamespace(name=f'Destination{n}')
        self.cargo_type = 'Oil'
        self.amount = amount
        self.time = 0
        self.earliest_pickup, self.latest_pickup = 0, 100
        self.earliest_drop_off, self.latest_drop_off = 0, 200


def make_model(rivals=('R1', 'R2'), learning=True):
    model = OpponentModel(SimpleNamespace(name=US), learning=learning)
    model.rivals = list(rivals)
    for name in rivals:
        model._ensure_rival(name)
    return model


def new_month(model):
    """What pre_auction resets at the start of every month."""
    model.offered, model.capable, model.potential, model.rival_cost, model.our_bid = [], {}, {}, {}, {}
    model.month = Counter()


def offer(model, trade, capable=(), costs=None, our_bid=None):
    """Record one offered trade as pre_auction would: who could serve it, their costs, and our bid."""
    key = trade_key(trade)
    model.offered.append(trade)
    model.potential[key] = list(capable)
    for name in model.rivals:
        model.capable[(name, key)] = name in capable
        model.rival_cost[(name, key)] = (costs or {}).get(name) if name in capable else None
    if our_bid is not None:
        model.our_bid[key] = our_bid
    return key


def ledger(*results):
    """MABLE's auction ledger, {winner: [contracts]}, from (winner name, trade, payment) triples."""
    book = {}
    for winner, trade, payment in results:
        book.setdefault(winner, []).append(SimpleNamespace(trade=trade, payment=payment))
    return book


def q(model, name):
    return model._q(name)


# ---------------------------------------------------------------------------------------------------
# 1. Reserve detection
# ---------------------------------------------------------------------------------------------------

class ReserveDetectionTest(unittest.TestCase):

    def test_unsold_trade_proves_no_reserve(self):
        model = make_model()
        offer(model, FakeTrade(), capable=('R1',), costs={'R1': 1000})
        model.post_auction(ledger())                       # nobody won it
        self.assertEqual(model.reserve, 'absent')

    def test_payment_of_10000_means_reserve_present(self):
        model = make_model()
        trade = FakeTrade()
        offer(model, trade, capable=('R1',), costs={'R1': 1000})
        model.post_auction(ledger(('R1', trade, RESERVE_PRICE)))
        self.assertEqual(model.reserve, 'present')

    def test_proof_of_absence_beats_10000_evidence_and_sticks(self):
        model = make_model()
        paid, unsold = FakeTrade(), FakeTrade()
        offer(model, paid, capable=('R1',), costs={'R1': 1000})
        offer(model, unsold, capable=('R1',), costs={'R1': 1000})
        model.post_auction(ledger(('R1', paid, RESERVE_PRICE)))
        self.assertEqual(model.reserve, 'absent')
        new_month(model)                                   # a later 10,000 payment does not undo the proof
        later = FakeTrade()
        offer(model, later, capable=('R1',), costs={'R1': 1000})
        model.post_auction(ledger(('R1', later, RESERVE_PRICE)))
        self.assertEqual(model.reserve, 'absent')

    def test_paid_own_bid_with_no_capable_rival_proves_absence(self):
        model = make_model()
        trade = FakeTrade()
        offer(model, trade, capable=(), our_bid=2000)
        model.post_auction(ledger((US, trade, 2000)))
        self.assertEqual(model.reserve, 'absent')

    def test_paid_own_bid_with_capable_rival_stays_unknown(self):
        # A clone of us with the same cost would also produce "paid exactly our bid".
        model = make_model()
        trade = FakeTrade()
        offer(model, trade, capable=('R1',), costs={'R1': 2000}, our_bid=2000)
        model.post_auction(ledger((US, trade, 2000)))
        self.assertEqual(model.reserve, 'unknown')


# ---------------------------------------------------------------------------------------------------
# 2. Bidding-style beliefs (k-types)
# ---------------------------------------------------------------------------------------------------

class KTypeTest(unittest.TestCase):

    def test_winning_at_08_times_cost_points_to_aggressive(self):
        model = make_model(rivals=('R1',))
        for _ in range(3):
            new_month(model)
            trade = FakeTrade()
            offer(model, trade, capable=('R1',), costs={'R1': 1000})
            model.post_auction(ledger(('R1', trade, 800)))
        aggressive, rational, conservative = _softmax(model.k_score['R1'])   # K_VALUES = (0.8, 1.0, 1.4)
        # Strictly ahead and above 1/2: with no learning all three stay at 1/3, so a tie must not pass.
        self.assertGreater(aggressive, max(rational, conservative))
        self.assertGreater(aggressive, 0.5)

    def test_losing_when_paid_its_cost_points_to_conservative(self):
        # R2 could serve each trade at 1000 but lost to R1 paid 1000: R2 most likely bids above its cost.
        model = make_model(rivals=('R1', 'R2'))
        for _ in range(3):
            new_month(model)
            trade = FakeTrade()
            offer(model, trade, capable=('R1', 'R2'), costs={'R1': 1000, 'R2': 1000})
            model.post_auction(ledger(('R1', trade, 1000)))
        aggressive, rational, conservative = _softmax(model.k_score['R2'])
        self.assertGreater(conservative, max(aggressive, rational))
        self.assertGreater(conservative, 1 / 3 + 0.05)

    def test_payment_of_10000_teaches_nothing_about_k(self):
        model = make_model()
        trade = FakeTrade()
        offer(model, trade, capable=('R1', 'R2'), costs={'R1': 1000, 'R2': 1000})
        model.post_auction(ledger(('R1', trade, RESERVE_PRICE)))
        for name in ('R1', 'R2'):
            for score in model.k_score[name]:
                self.assertAlmostEqual(score, K_PRIOR)


# ---------------------------------------------------------------------------------------------------
# 3. Reckless belief
# ---------------------------------------------------------------------------------------------------

class RecklessTest(unittest.TestCase):

    def test_winning_a_trade_it_cannot_serve_raises_reckless(self):
        model = make_model()
        trade = FakeTrade()
        offer(model, trade, capable=('R2',), costs={'R2': 1000})
        model.post_auction(ledger(('R1', trade, 1500)))   # R1 won a trade we think it cannot serve
        self.assertGreater(_sigmoid(model.reckless['R1']), _sigmoid(RECKLESS_PRIOR))

    def test_not_bidding_on_trades_it_cannot_serve_lowers_reckless(self):
        # Two ways R1 shows it is not reckless: an unsold trade it skipped, and a trade someone else won.
        for winner in (None, 'R2'):
            with self.subTest(winner=winner):
                model = make_model()
                trade = FakeTrade()
                offer(model, trade, capable=('R2',), costs={'R2': 1000})
                model.post_auction(ledger() if winner is None else ledger((winner, trade, 1200)))
                self.assertLess(_sigmoid(model.reckless['R1']), _sigmoid(RECKLESS_PRIOR))


# ---------------------------------------------------------------------------------------------------
# 4. Stay-out rate
# ---------------------------------------------------------------------------------------------------

class StayOutTest(unittest.TestCase):
    RIVALS = ('R1', 'R2', 'R3')
    COSTS = {'R1': 1000, 'R2': 1000, 'R3': 1000}

    def test_10000_payment_means_capable_rivals_stayed_out(self):
        model = make_model(self.RIVALS)
        trade = FakeTrade()
        offer(model, trade, capable=self.RIVALS, costs=self.COSTS)
        model.post_auction(ledger(('R1', trade, RESERVE_PRICE)))
        prior = [Q_PRIOR * STAY_PRIOR_WEIGHT, STAY_PRIOR_WEIGHT]
        for name in ('R2', 'R3'):                          # stayed out: one more stay, one more chance
            self.assertEqual(model.stay[name], [prior[0] + 1, prior[1] + 1])
            self.assertGreater(q(model, name), Q_PRIOR)
        self.assertEqual(model.stay['R1'], prior)          # the winner bid: no stay-out news

    def test_lower_payment_blames_capable_rivals(self):
        model = make_model(self.RIVALS)
        trade = FakeTrade()
        offer(model, trade, capable=self.RIVALS, costs=self.COSTS, our_bid=2500)
        model.post_auction(ledger(('R1', trade, 3000)))   # someone (not us) bid 3000
        expected_bidders = 0.0
        for name in ('R2', 'R3'):
            stayed, chances = model.stay[name]
            self.assertEqual(chances, STAY_PRIOR_WEIGHT + 1)
            self.assertLess(q(model, name), Q_PRIOR)
            expected_bidders += 1 - (stayed - Q_PRIOR * STAY_PRIOR_WEIGHT)   # this rival's share of the blame
        self.assertGreaterEqual(expected_bidders, 1.0 - 1e-9)                # at least one of them bid

    def test_payment_equal_to_our_bid_skips_update(self):
        model = make_model(self.RIVALS)
        trade = FakeTrade()
        offer(model, trade, capable=self.RIVALS, costs=self.COSTS, our_bid=2500)
        model.post_auction(ledger(('R1', trade, 2500)))   # we set the price: no news about R2 and R3
        prior = [Q_PRIOR * STAY_PRIOR_WEIGHT, STAY_PRIOR_WEIGHT]
        for name in self.RIVALS:
            self.assertEqual(model.stay[name], prior)

    def test_no_stay_out_learning_without_reserve(self):
        model = make_model(self.RIVALS)
        unsold, sold = FakeTrade(), FakeTrade()
        offer(model, unsold, capable=self.RIVALS, costs=self.COSTS)
        offer(model, sold, capable=self.RIVALS, costs=self.COSTS)
        model.post_auction(ledger(('R1', sold, 3000)))    # the unsold trade proves there is no reserve
        self.assertEqual(model.reserve, 'absent')
        for name in self.RIVALS:
            self.assertEqual(model.stay[name], [Q_PRIOR * STAY_PRIOR_WEIGHT, STAY_PRIOR_WEIGHT])

    def test_forgetting_returns_beliefs_to_prior(self):
        model = make_model(('R1',))
        model.k_score['R1'] = [5.0, -5.0, 0.0]
        model.reckless['R1'] = 3.0
        model.stay['R1'] = [10.0, 11.0]
        for _ in range(300):
            model._forget()
        for score in model.k_score['R1']:
            self.assertAlmostEqual(score, K_PRIOR, places=6)
        self.assertAlmostEqual(model.reckless['R1'], RECKLESS_PRIOR, places=6)
        self.assertAlmostEqual(q(model, 'R1'), Q_PRIOR, places=6)
        self.assertLess(LAMBDA, 1.0)


# ---------------------------------------------------------------------------------------------------
# 5. Trade values and the planner
# ---------------------------------------------------------------------------------------------------

class TradeValueTest(unittest.TestCase):

    def test_cost_at_or_above_reserve_is_worth_nothing(self):
        model = make_model(('R1',))
        key = offer(model, FakeTrade(), capable=('R1',), costs={'R1': 1000})
        self.assertEqual(model._trade_value(key, RESERVE_PRICE, random.Random(0)), (0.0, 0.0))

    def test_alone_with_reserve_is_worth_10000(self):
        model = make_model(rivals=())
        key = offer(model, FakeTrade())
        self.assertEqual(model._trade_value(key, 1500, random.Random(0)), (RESERVE_PRICE, 1.0))

    def test_rival_that_stays_out_makes_trade_worth_more(self):
        model = make_model(('R1',))
        key = offer(model, FakeTrade(), capable=('R1',), costs={'R1': 1500})
        model.stay['R1'] = [9.0, 10.0]                     # stays out 90% of the time
        often_alone, _ = model._trade_value(key, 1500, random.Random(0))
        model.stay['R1'] = [1.0, 10.0]                     # stays out 10% of the time
        rarely_alone, _ = model._trade_value(key, 1500, random.Random(0))
        self.assertGreater(often_alone, rarely_alone + 3000)


class PlannerValueTest(unittest.TestCase):

    def setUp(self):
        self.planner = group1.PreAuctionPlanner()
        self.valuable, self.cheap_a, self.cheap_b = FakeTrade(), FakeTrade(), FakeTrade()
        self.values = {trade_key(self.valuable): (10000.0, 1.0, 1000.0),   # (revenue, win chance, our cost)
                       trade_key(self.cheap_a): (1200.0, 1.0, 1000.0),
                       trade_key(self.cheap_b): (1200.0, 1.0, 1000.0)}

    @staticmethod
    def plan(*trades):
        return SimpleNamespace(assigned=list(trades), marginal_costs={t: 1000.0 for t in trades},
                               count=len(trades), total_cost=1000.0 * len(trades))

    def test_value_ranking_prefers_profit_over_trade_count(self):
        one_valuable = self.plan(self.valuable)            # expected profit 9,000
        two_cheap = self.plan(self.cheap_a, self.cheap_b)  # expected profit 400, but more trades
        self.planner.trade_values = self.values
        self.assertIs(max([two_cheap, one_valuable], key=self.planner._rank), one_valuable)
        self.planner.trade_values = None                   # count ranking, as before value ranking
        self.assertIs(max([two_cheap, one_valuable], key=self.planner._rank), two_cheap)

    def test_value_first_ordering_comes_first(self):
        trades = [self.cheap_a, self.valuable, self.cheap_b]
        self.planner.trade_values = self.values
        orderings = self.planner._orderings(trades, random.Random(0))
        self.assertEqual(orderings[0][0], 'value first')
        self.assertIs(orderings[0][1][0], self.valuable)
        self.assertEqual(orderings[1][0], 'input order')
        self.planner.trade_values = None
        orderings = self.planner._orderings(trades, random.Random(0))
        self.assertEqual(orderings[0][0], 'input order')
        self.assertNotIn('value first', [label for label, _ in orderings])

    def test_submission_ranks_by_value(self):
        self.assertTrue(group1.Company1.rank_by_value)


if __name__ == '__main__':
    unittest.main()
