import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from app.modules.evaluator import Evaluator
from app.modules.evaluator.metrics import METRIC_NAMES
from app.common.llm import LLMService


class EvaluationProgressTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.runner = self.root / "runner.jsonl"
        self.question = {"id": "q", "question": "Who?"}
        self.row = dict(self.question, status="ok", answer="A",
                        trajectory=[{"action": "fetch_s", "observation": "A"}])
        self.runner.write_text(json.dumps(self.row))
        self.evaluator = Evaluator(LLMService(model="offline"), save_progress=True)
        self.scores = [
            self.enterContext(patch.object(getattr(self.evaluator._metrics, name), "score", return_value=0))
            for name in METRIC_NAMES
        ]

    def evaluate(self, reference="A"):
        self.evaluator.evaluate(
            evaluation_dataset=[dict(self.question, reference_answer=reference)],
            run_results_path=self.runner, output_dir=self.root,
        )

    def test_interruption_preserves_zero_and_resumes_at_next_metric(self):
        self.scores[1].side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.evaluate()
        self.assertFalse((self.root / "summary.json").exists())
        data = json.loads((self.root / "progress.json").read_text())
        self.assertEqual(data["rows"]["q"]["fact_recall"], 0)
        self.scores[1].side_effect = None
        self.evaluate()
        self.assertEqual([m.call_count for m in self.scores], [1, 2, 1, 1])

    def test_timeout_remains_null_and_only_missing_score_is_retried(self):
        self.scores[1].side_effect = TimeoutError("slow judge")
        with self.assertLogs("app.modules.evaluator.metrics", level="ERROR"):
            self.evaluate()
        result = json.loads((self.root / "results.jsonl").read_text())
        self.assertIsNone(result["fact_precision"])
        self.assertEqual(result["faithfulness"], 0)
        self.scores[1].side_effect = None
        self.evaluate()
        self.assertEqual([m.call_count for m in self.scores], [1, 2, 1, 1])

    def test_changed_input_invalidates_scores(self):
        self.evaluate()
        self.evaluate("B")
        self.runner.write_text(json.dumps(dict(self.row, answer="B")))
        self.evaluate("B")
        self.assertEqual([m.call_count for m in self.scores], [3, 3, 3, 3])
