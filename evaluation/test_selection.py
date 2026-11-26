import copy
import unittest
from evaluation.selection import gates


class SelectionTests(unittest.TestCase):
    def test_development_shortlist(self):
        from evaluation.advance import choose_model
        def report(rank,income,penalty=0):
            return {'rank':{'difference_candidate_minus_baseline':rank},
                    'mean_income_difference':income,'mean_penalty_difference':penalty}
        self.assertIsNone(choose_model({'prior':report(.1,20),'learned':report(-.1,-20)}))
        self.assertIsNone(choose_model({'prior':report(0,20),'learned':report(-.1,20,1)}))
        self.assertEqual(choose_model({'prior':report(-.2,20),'learned':report(-.1,40)}),'prior')

    def rows(self):
        rows = []
        for block in range(10):
            for family in ('selective','insertion'):
                case = {'block': block, 'opponent_policies':['cost',family], 'callback_timeout_seconds':60}
                base = {'case':case, 'metrics':{'income':100,'rank':2,'penalty':0,
                    'own_bid_payment_revenue':0,'callback_failures':[],
                    'callback_timings':[{'seconds':1}]}}
                candidate = copy.deepcopy(base)
                candidate['metrics'].update(income=120,rank=1)
                rows.append((base,candidate))
        return rows

    def test_positive_heldout_and_reject_development(self):
        rows = self.rows()
        self.assertTrue(gates(rows,'validation')['eligible'])
        self.assertFalse(gates(rows,'dev')['eligible'])

    def test_reject_each_failure_mode(self):
        changes = [{'penalty':1}, {'rank':2}, {'income':90},
                   {'own_bid_payment_revenue':30}, {'callback_failures':['error']},
                   {'callback_timings':[{'seconds':60}]}]
        for change in changes:
            rows = self.rows()
            for _,c in rows:
                c['metrics'].update(change)
            self.assertFalse(gates(rows,'validation')['eligible'],change)
        self.assertFalse(gates(self.rows()[:4],'validation')['eligible'])

    def test_single_weak_family_gain_rejected(self):
        rows = self.rows()
        for b,c in rows:
            if 'insertion' in b['case']['opponent_policies']:
                c['metrics']['income'] = 100
        self.assertFalse(gates(rows,'validation')['eligible'])
