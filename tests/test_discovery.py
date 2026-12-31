import unittest
from types import SimpleNamespace
from src.discover_features import feats, content_words, design, FEATURES

class FeatureTest(unittest.TestCase):
    def test_markers(self):
        f=feats("Sure!\n## Answer\n- Mercury is a planet.\nFor example, 3.",content_words("What is Mercury?"))
        self.assertEqual(f['preamble'],1);self.assertEqual(f['heading'],1)
        self.assertEqual(f['list'],1);self.assertEqual(f['example_marker'],1)
        self.assertEqual(f['number'],1);self.assertEqual(f['prompt_coverage'],10.)
        self.assertEqual(f['uncertainty'],0)
    def test_repeat(self):
        self.assertAlmostEqual(feats("test test test test",set())['bigram_repeat'],20/3)
        self.assertEqual(feats("word",set())['bigram_repeat'],0.)
    def test_side_swap(self):
        r={'a':'m1','b':'m2','code':False,'prompt_length':3}
        for k in FEATURES:r[k+'_a']=1.;r[k+'_b']=0.
        s={**r,'a':'m2','b':'m1'}
        for k in FEATURES:s[k+'_a']=r[k+'_b'];s[k+'_b']=r[k+'_a']
        a,b=design(__import__('pandas').Series(r),'full','decisive'),design(__import__('pandas').Series(s),'full','decisive')
        self.assertTrue(all(a[k]==-b[k] for k in a))
        self.assertEqual(design(__import__('pandas').Series(r),'full','reject'),design(__import__('pandas').Series(s),'full','reject'))
if __name__=='__main__':unittest.main()
