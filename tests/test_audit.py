import unittest
import pandas as pd
from src.audit_datasets import sessions
from src.audit_weighting import summarize

class AuditTests(unittest.TestCase):
    def test_session_gaps_and_duplicates(self):
        d=pd.DataFrame({'evaluation_session_id':['a','a','b','b','c','c','d'],
                        'evaluation_order':[1,2,1,3,1,1,2],
                        'timestamp':pd.date_range('2025-01-01',periods=7,freq='h')})
        r=sessions(d)
        self.assertEqual(r['multirow_sessions_contiguous_from_1'],1)
        self.assertEqual(r['observed_adjacent_transitions_contiguous_sessions'],1)
        self.assertEqual(r['sessions_with_internal_order_gaps'],1)
        self.assertEqual(r['sessions_missing_order1'],1)
        self.assertEqual(r['duplicate_session_order_rows'],1)
    def test_equal_weight_changes_estimand(self):
        d=pd.DataFrame({'g':['a','a','a','a','b','c','d'],
                        'winner':['model_a']*4+['model_b','tie','both_bad']})
        r=summarize(d,'g',rep=10)
        self.assertAlmostEqual(r['vote_weighted']['model_a']['percent'],400/7)
        self.assertAlmostEqual(r['equal_group_weight']['model_a']['percent'],25)
        self.assertAlmostEqual(sum(x['percent'] for x in r['equal_group_weight'].values()),100)

if __name__=='__main__':unittest.main()
