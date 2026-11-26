import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import strategy_agent as agent
from evaluation import prediction_audit as audit
from evaluation.campaign import manifest


class StrategyTests(unittest.TestCase):
    def test_no_model_control_ranks_quoted_margin(self):
        import strategy_agent_joint as joint
        company = joint.CompanyMarkupControl([], 'control')
        options = [(-10,0,object(),20),(-100,1,object(),200)]
        with patch.object(joint.Company1,'select_options',return_value=([],{})) as select:
            company.select_options(options,[],math.inf)
            self.assertEqual(select.call_args.args[0][0][1],1)
        self.assertEqual(company.model_mode,'none')

    def test_new_variants_export_and_old_source_rejects_missing_variant(self):
        from evaluation.package_agent import package
        for variant in ('slow','margin','prices','selective'):
            namespace = {}
            exec(compile(package(variant,Path('strategy_agent.py').read_text()),'export.py','exec'),namespace)
            self.assertEqual(namespace['Company1']([], 'candidate').name,'candidate')
        with self.assertRaisesRegex(ValueError,'not defined'):
            package('prices',Path('bidding_agent.py').read_text())
        namespace = {}
        exec(compile(package('learned_prices',Path('strategy_agent_joint.py').read_text()),'joint_export.py','exec'),namespace)
        joint = namespace['Company1']([], 'candidate')
        self.assertTrue(joint.optimise_prices)
        self.assertEqual(joint.model_mode,'learned')

    def test_markup_floor_cap_and_baseline(self):
        vessel = object()
        for cls,expected in ((agent.Company1,100),(agent.CompanyMargin,125)):
            company = cls([vessel],'test')
            company.estimate_trade = lambda *args:(100,100)
            self.assertEqual(company.candidate_plans([object()],math.inf,False)[0][3],expected)
        company.estimate_trade = lambda *args:(100,190)
        self.assertGreaterEqual(company.candidate_plans([object()],math.inf,False)[0][3],190)
        self.assertLessEqual(company.candidate_plans([object()],math.inf,False)[0][3],200)

    def test_price_search_uses_expected_profit_and_limits(self):
        vessel = object()
        company = agent.CompanyPriceSearch([vessel],'test')
        company.option_costs[0,id(vessel)] = (100,100)
        # A known competitive threshold: 150 is best, raising beyond it loses.
        company.market_score = lambda index,cost,bid: {100:1,125:3,150:9,200:0}[bid]
        self.assertEqual(company.price_option(0,vessel,100,100),(9,150))

    def test_soft_update_is_less_confident(self):
        full,slow = agent.RivalBelief(),agent.RivalBelief()
        likelihoods = [1-q for mu,q in full.grid]
        full.update(likelihoods)
        slow.update(likelihoods,.25)
        def qmean(b):
            return sum(w*q for w,(mu,q) in zip(b.weights,b.grid))
        self.assertLess(qmean(full),qmean(slow))
        self.assertLess(qmean(slow),.5)

    def test_abstention_filters_before_schedule_selection(self):
        trade = SimpleNamespace(origin_port=SimpleNamespace(name='a'),destination_port=SimpleNamespace(name='b'),
            amount=1,cargo_type='Oil',earliest_pickup=0,latest_pickup=10,earliest_drop_off=0,latest_drop_off=20)
        vessel = object()
        company = agent.CompanySelective([vessel],'test')
        company.headquarters = SimpleNamespace(get_companies=lambda: [])
        def plans(*args,**kwargs):
            company.option_costs[0,id(vessel)] = (100,100)
            return [(-100,0,vessel,100)]
        company.candidate_plans = plans
        company.price_option = lambda *args:(4,100)  # below 5% threshold
        selections = []
        company.select_options = lambda options,*args:(selections.append(options) or [],{})
        company.inform([trade])
        self.assertEqual(len(selections[0]),1)  # baseline first
        self.assertEqual(selections[1],[])      # model abstains

    def test_heldout_manifest_contains_explicit_insertion(self):
        for stage in ('validation','test'):
            data = manifest(stage)
            self.assertEqual(len(data['cases']),270)
            self.assertEqual(sum('insertion' in c['opponent_policies'] for c in data['cases']),90)


class AuditTests(unittest.TestCase):
    def test_frozen_forecasts_cannot_change_after_learning(self):
        trade = SimpleNamespace(origin_port=SimpleNamespace(name='a'),destination_port=SimpleNamespace(name='b'),
            amount=1,cargo_type='Oil',earliest_pickup=0,latest_pickup=10,earliest_drop_off=0,latest_drop_off=20)
        belief = agent.RivalBelief()
        company = SimpleNamespace(beliefs={'r':belief},round_number=1,snapshot=[
            {'trade':trade,'costs':{'r':100},'probe_bid':110,'probe_cost':100,'bid':110}])
        frozen = audit.freeze(company)
        original = frozen['beliefs']['r']['weights'][0]
        belief.weights[0] = 99
        company.snapshot[0]['costs']['r'] = 999
        self.assertEqual(frozen['beliefs']['r']['weights'][0],original)
        self.assertEqual(frozen['probes'][0]['costs']['r'],100)

    def test_real_participation_separates_sole_and_tie(self):
        self.assertEqual(audit.classify([('Candidate',100)]),'sole_bidder')
        self.assertEqual(audit.classify([('Candidate',100),('Rival',100)]),'competitive_tie')
        self.assertEqual(audit.classify([('Candidate',100),('Rival',150)]),'competitive')
        self.assertEqual(audit.classify([('Rival',100),('Rival',120)]),'duplicate_submission')

    def test_forecast_absence_and_known_distribution(self):
        belief = {'grid':[(0,1)],'weights':[1],'prior':[1]}
        f = audit.forecast({'Rival':100},{'Rival':belief},100)
        self.assertAlmostEqual(f['win_probability'],.5)
        self.assertEqual(f['sole_probability'],0)
        self.assertGreater(f['conditional_payment'],100)
        f = audit.forecast({'Rival':math.inf},{'Rival':belief},100)
        self.assertEqual((f['win_probability'],f['sole_probability'],f['conditional_payment']),(1,1,100))

    def test_actual_tie_uses_company_order(self):
        key = ('trade',)
        belief = {'grid':[(0,1)],'weights':[1],'prior':[1]}
        frozen = {0:{'round':1,'beliefs':{'Rival':belief},'probes':[
            {'key':key,'price':100,'costs':{'Rival':100},'submitted':True}]}}
        book = {0:{key:[('Candidate',100),('Rival',100)]}}
        for order,expected in [({'Candidate':0,'Rival':1},True),({'Candidate':1,'Rival':0},False)]:
            row = audit.evaluate(frozen,book,order)['rows'][0]
            self.assertEqual(row['win_at_probe'],expected)
            self.assertFalse(row['sole'])

    def test_actual_price_is_scored_separately_from_probe(self):
        belief = {'grid':[(0,1)],'weights':[1],'prior':[1]}
        frozen = {0:{'round':1,'beliefs':{'Rival':belief},'probes':[
            {'key':('trade',),'price':100,'submitted_bid':150,'costs':{'Rival':100},'submitted':True}]}}
        book = {0:{('trade',):[('Candidate',150),('Rival',120)]}}
        result = audit.evaluate(frozen,book,{'Candidate':0,'Rival':1})
        self.assertTrue(result['rows'][0]['win_at_probe'])
        self.assertFalse(result['actual_bid_rows'][0]['win_at_probe'])
        self.assertLess(result['actual_bid_rows'][0]['current']['win_probability'],result['rows'][0]['current']['win_probability'])

    def test_prior_equals_current_before_learning(self):
        belief = agent.RivalBelief()
        data = {'r':{'grid':belief.grid,'weights':belief.weights,'prior':belief.prior}}
        self.assertEqual(audit.forecast({'r':100},data,110),audit.forecast({'r':100},data,110,prior=True))
