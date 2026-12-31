import unittest
import numpy as np
import pandas as pd
from src.robustness_step4 import extra,matrix,FEATURES,NEW
class TestRobustness(unittest.TestCase):
    def test_code_exclusion(self):
        s="Answer.\n```python\n# let me know\n# for example\n```"
        x=extra(s,set())
        self.assertEqual(x['offer_terminal']+x['offer_other'],0)
        self.assertEqual(x['example_prose'],0)
    def test_terminal(self):
        x=extra("A lengthy response with many words. Let me know.",set())
        self.assertEqual(x['offer_terminal'],1)
        self.assertEqual(x['offer_other'],0)
    def test_pair_symmetry(self):
        r={'a':'model1','b':'model2','code':True,'prompt_length':3,'example_request':0}
        for f in FEATURES+NEW:r[f+'_a']=1;r[f+'_b']=0
        s={**r,'a':'model2','b':'model1'}
        for f in FEATURES+NEW:s[f+'_a']=0;s[f+'_b']=1
        d=pd.DataFrame([r,s])
        x,_,_=matrix(d,'decisive',True,True)
        self.assertTrue(np.allclose(x.toarray()[0],-x.toarray()[1]))
        x,_,_=matrix(d,'reject',True,True)
        self.assertTrue(np.allclose(x.toarray()[0],x.toarray()[1]))
if __name__=='__main__':unittest.main()
