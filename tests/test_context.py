import unittest
from src.context_audit import flags
from src.summarize_context import wilson
class TestContext(unittest.TestCase):
    def test_group_definitions(self):
        a=flags('This answer contains many words and provides sufficient context before the closing sentence. Let me know.')
        self.assertTrue(a[0])
        b=flags('One option, such as a bicycle.')
        self.assertFalse(b[2]);self.assertTrue(b[3])
    def test_wilson(self):
        lo,hi=wilson(22,24)
        self.assertLess(lo,22/24);self.assertGreater(hi,22/24)
if __name__=='__main__':unittest.main()
