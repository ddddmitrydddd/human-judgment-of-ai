import unittest
from src.pilot import cue
class TestCue(unittest.TestCase):
    def test_examples(self):
        for text, expected in [('Be concise.','brevity'),('Explain in detail.','detail'),('Be brief but explain step-by-step.','mixed'),('What is memory?','neither')]:
            self.assertEqual(cue(text),expected)
if __name__=='__main__': unittest.main()
