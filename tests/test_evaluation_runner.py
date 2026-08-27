import unittest
from pathlib import Path

from evaluation.run import run_evaluation, evaluate_case
from src.agent import AsterRowAgent


class TestEvaluationRunner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent = AsterRowAgent()

    def test_run_evaluation_passes(self):
        """Verify that running the automated evaluation suite exits with status 0."""
        exit_code = run_evaluation()
        self.assertEqual(exit_code, 0)

    def test_evaluate_single_case(self):
        """Verify that evaluate_case runs deterministically on a test case dict."""
        case = {
            "id": "test-runner-sample",
            "category": "retrieval",
            "messages": [
                {"role": "user", "content": "How long does a regular customer have to return an unused backpack?"}
            ],
            "expect": {
                "must_include": ["30 calendar days"],
                "required_sources": ["01-returns-policy-current.md"],
                "handoff": False,
            }
        }
        passed, failures, response = evaluate_case(self.agent, case)
        self.assertTrue(passed)
        self.assertEqual(len(failures), 0)
        self.assertIn("30 calendar days", response.answer)


if __name__ == "__main__":
    unittest.main()
