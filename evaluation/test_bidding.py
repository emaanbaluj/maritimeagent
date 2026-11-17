import math
import random
import unittest
from pathlib import Path
from unittest.mock import patch, PropertyMock
from types import SimpleNamespace
from bidding_agent import RivalBelief, distribution, outcome_likelihood, Company1, CompanyLearned
from mable.shipping_market import AuctionMarket
from mable.transport_operation import Bid


class AuctionMechanics(unittest.TestCase):
    def allocate(self, amounts):
        trade = object()
        companies = []
        for index, amount in enumerate(amounts):
            class FakeCompany:
                pass
            company = FakeCompany()
            company.name = str(index)
            company.inform = lambda trades, amount=amount: [] if amount is None else [Bid(amount=amount,trade=trades[0])]
            companies.append(company)
        ledger = AuctionMarket.distribute_trades(0,[trade],companies)
        return [(c.name,x.payment) for c in companies for x in ledger[c]]

    def test_actual_simulator_payments_and_ties(self):
        self.assertEqual(self.allocate([10]), [('0',10)])
        self.assertEqual(self.allocate([10,20]), [('0',20)])
        self.assertEqual(self.allocate([30,20,10]), [('2',20)])
        self.assertEqual(self.allocate([10,10]), [('0',10)])
        self.assertEqual(self.allocate([None,15]), [('1',15)])
        self.assertEqual(self.allocate([None,None]), [])


class ModelTests(unittest.TestCase):
    def test_defective_distribution(self):
        cdf,pdf,absent = distribution(100,0,.4,100)
        self.assertAlmostEqual(cdf,.2)
        self.assertAlmostEqual(absent,.6)
        self.assertGreater(pdf,0)
        self.assertEqual(distribution(math.inf,0,.5,100),(0,0,1))

    def test_likelihood_cases(self):
        stats = {'a':(.2,.01,.3), 'b':(.4,.02,.5)}
        self.assertAlmostEqual(outcome_likelihood(stats,None,None,None),.15)
        self.assertAlmostEqual(outcome_likelihood(stats,'self',50,100),.01*.6+.02*.8)
        self.assertAlmostEqual(outcome_likelihood(stats,'a',150,100),.2*.02)
        self.assertAlmostEqual(outcome_likelihood(stats,'a',None,100),.2*.02+.01*.5)
        self.assertIsNone(outcome_likelihood(stats,'a',100,100))
        self.assertIsNone(outcome_likelihood(stats,'self',100,100))
        self.assertEqual(outcome_likelihood(stats,'a',50,100),0)

    def test_minimum_density_against_simulation(self):
        rng = random.Random(31)
        n = 40000
        count = 0
        for _ in range(n):
            bids = [100*math.exp(rng.gauss(0,.35)) if rng.random()<.7 else math.inf for _ in range(2)]
            if 95 <= min(bids) <= 105:
                count += 1
        integral = sum(outcome_likelihood({'a':distribution(100,0,.7,x),'b':distribution(100,0,.7,x)},
                                         'self',50,x)*.1 for x in (95+.05+.1*i for i in range(100)))
        self.assertAlmostEqual(count/n,integral,delta=.01)

    def test_nonallocation_learns_abstention(self):
        belief = RivalBelief()
        initial = belief.predict(100,100)[2]
        for _ in range(5):
            belief.update([1-q for m,q in belief.grid])
        self.assertGreater(belief.predict(100,100)[2],initial)
        self.assertAlmostEqual(sum(belief.weights),1)
        belief.forget()
        self.assertAlmostEqual(sum(belief.weights),1)

    def test_exact_price_recovery(self):
        belief = RivalBelief()
        for _ in range(12):
            belief.update([distribution(100,m,q,150)[1] for m,q in belief.grid])
        mean = sum(w*m for w,(m,q) in zip(belief.weights,belief.grid))
        self.assertAlmostEqual(mean,math.log(1.5),delta=.12)

    def test_empty_awards_and_fresh_state(self):
        a,b = CompanyLearned([], 'a'), CompanyLearned([], 'b')
        a.beliefs['rival'] = RivalBelief()
        self.assertEqual(b.beliefs,{})
        a.apply_schedules = lambda schedules: self.assertEqual(schedules,{})
        a.receive([], {})
        plain = Company1([], 'plain')
        self.assertEqual(plain.inform([]),[])

    def test_submission_exports(self):
        from evaluation.package_agent import package
        source = Path('bidding_agent.py').read_text()
        for variant in ('robust','half','standalone','prior','learned'):
            namespace = {}
            exec(compile(package(variant,source),'export.py','exec'),namespace)
            instance = namespace['Company1']([], 'candidate')
            self.assertEqual(type(instance).__name__,'Company1')
            self.assertEqual(instance.model_mode, {'prior':'prior','learned':'learned'}.get(variant,'none'))

    def test_bid_floor_and_cap(self):
        agent = Company1([object()], 'test')
        agent.estimate_trade = lambda *a: (100,150)
        options = agent.candidate_plans([object()],math.inf,use_predictions=False)
        self.assertEqual(options[0][3],150)
        agent.estimate_trade = lambda *a: (100,201)
        self.assertEqual(agent.candidate_plans([object()],math.inf,use_predictions=False),[])

    def test_underway_vessel_is_not_rescheduled(self):
        from mable.simulation_space.universe import OnJourney
        vessel = SimpleNamespace(location=OnJourney('origin','destination',0))
        agent = Company1([vessel], 'test')
        def unexpected_quote(*args):
            self.fail('underway vessel must be excluded before quoting')
        agent.estimate_trade = unexpected_quote
        self.assertEqual(agent.candidate_plans([object()],math.inf,False),[])
        vessel.location = 'port still reported during a laden arrival'
        vessel.has_next_event = lambda: True
        self.assertEqual(agent.candidate_plans([object()],math.inf,False),[])

    def test_deadline_retains_verified_fallback(self):
        agent = CompanyLearned([], 'test')
        agent.candidate_plans = lambda *a,**kw: []
        trade = SimpleNamespace(origin_port=SimpleNamespace(name='a'),
            destination_port=SimpleNamespace(name='b'),cargo_type='Oil',amount=1,
            earliest_pickup=0,latest_pickup=10,earliest_drop_off=0,latest_drop_off=20)
        fallback = Bid(amount=100,trade=trade)
        agent.select_options = lambda *a: ([fallback],{})
        with patch('bidding_agent.time.monotonic',side_effect=[0,50]), \
             patch.object(CompanyLearned,'headquarters',new_callable=PropertyMock) as headquarters:
            headquarters.return_value = SimpleNamespace(get_companies=lambda: [])
            self.assertEqual(agent.inform([trade]),[fallback])
            self.assertEqual(agent.snapshot[0]['bid'],100)


if __name__ == '__main__':
    unittest.main()
