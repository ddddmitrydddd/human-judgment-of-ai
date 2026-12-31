import unittest
from src.prompt_tasks import prompt_task,intent_cues
class TestPromptTasks(unittest.TestCase):
    def test_explicit(self):
        for p in ['Write Python code to sort a list','Fix this: def f(x):','How do I use SQL to select rows?','Generate a regex for dates']:
            self.assertEqual(prompt_task(p),'explicit_code_cue',p)
    def test_ambiguous(self):
        for p in ['What is a neural network?','I have a server and it is slow','What is a mathematical function?']:
            self.assertEqual(prompt_task(p),'ambiguous_technical',p)
    def test_residual(self):
        self.assertEqual(prompt_task('Explain the role of sleep in memory'),'no_code_cue')
    def test_nonexclusive(self):
        self.assertEqual(set(intent_cues('Explain and write a summary; compare both options.')),{'explain','produce','evaluate'})
if __name__=='__main__':unittest.main()
