"""Version selection uses paired question scores, not two independent means."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from app.modules.evaluator import compare_evaluations
from app.modules.evaluator.report import write_evaluation_report
from app.modules.orchestrator.models import ExperimentConfig
from app.modules.orchestrator.orchestrator import Orchestrator
from app.modules.orchestrator.storage import copy_agent, SKIM_PROMPT, FULL_ANSWER_RULE


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def score(key, value, status="ok"):
    return {"id": key, "status": status, "fact_recall": value}


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()

    def compare(self, parent, candidate, metric="fact_recall"):
        return compare_evaluations(
            write_rows(self.root / "parent.jsonl", parent),
            write_rows(self.root / "candidate.jsonl", candidate),
            expected_ids=["a", "b"], metric=metric,
        )

    def test_order_and_zero_scores(self):
        result = self.compare([score("a", 0), score("b", 0.56)], [score("b", 0.6), score("a", 0)])
        self.assertEqual(result.paired_count, 2)
        self.assertEqual(result.improvement, 0.02)

    def test_only_target_metric_is_required(self):
        rows = [dict(score(key, None), faithfulness=0.9) for key in ("a", "b")]
        self.assertEqual(self.compare(rows, rows, "faithfulness").improvement, 0)

    def test_missing_and_failed_scores_in_either_version(self):
        full = [score("a", 0.1), score("b", 0.8)]
        for row in (score("a", None), score("a", 1, "error")):
            partial = [row, score("b", 1)]
            for left, right in ((partial, full), (full, partial), (partial, partial)):
                result = self.compare(left, right)
                self.assertEqual(result.reason, "incomplete_scores")
                self.assertEqual(result.paired_count, 1)
                self.assertIsNone(result.improvement)

    def test_equal_counts_but_different_questions(self):
        result = self.compare([score("a", 0), score("b", 0)], [score("b", 1), score("c", 1)])
        self.assertEqual(result.reason, "different_ids")
        self.assertIsNone(result.improvement)
        partial = [score("a", 1)]
        self.assertEqual(self.compare(partial, partial).reason, "different_ids")

    def test_invalid_data_is_not_a_score(self):
        for row in (score(" a ", 1), score("b", True), score("b", float("nan")), score("b", 2)):
            with self.subTest(row=row), self.assertRaises(ValueError):
                self.compare([score("a", 1), row], [score("a", 1), score("b", 1)])

    def test_auto_rejects_partial_results_and_keeps_last_accepted_version(self):
        source = self.root / "source"
        prompt = source / SKIM_PROMPT
        prompt.parent.mkdir(parents=True)
        prompt.write_text(FULL_ANSWER_RULE, encoding="utf-8")
        questions = [{"id": key, "question": key, "reference_answer": "X"} for key in ("a", "b")]
        config = ExperimentConfig(
            agent_path=source, evaluation_dataset_path=write_rows(self.root / "data.jsonl", questions),
            corpus_path=write_rows(self.root / "docs.jsonl", [{"id": "d", "text": "X"}]),
            final_agent_dir=self.root / "out", optimizer_type="prompt", stopping_mode="auto",
            improvement_threshold=0.02, target_metric="fact_recall",
        )
        orch = Orchestrator(config=config, project_root=self.root, llm_service=None, work_dir="test")
        values = iter([(0.28, 0.28), (0.30, 0.30), (1, None), (None, None)])

        def run(*, agent_path, output_dir):
            return write_rows(output_dir / "results.jsonl", [
                {"id": key, "question": key, "answer": "X", "status": "ok",
                 "trajectory": [{"action": "fetch_s", "observation": "X"}]} for key in ("a", "b")
            ])

        def evaluate(*, output_dir, **kwargs):
            a, b = next(values)
            write_evaluation_report(output_dir, [score("a", a), score("b", b)])

        def propose(*, current_agent_path, candidate_agent_path, output_dir, **kwargs):
            path = copy_agent(current_agent_path, candidate_agent_path)
            (path / SKIM_PROMPT).write_text(path.parent.name, encoding="utf-8")
            return path, output_dir / "patch.json", output_dir / "prompt.patch"

        with patch.object(orch, "_run_agent", run), patch.object(orch, "_optimize_agent", propose), \
                patch("app.modules.orchestrator.orchestrator.Evaluator") as evaluator:
            evaluator.return_value.evaluate.side_effect = evaluate
            state = orch.run()
        self.assertEqual([it.accepted for it in state.iterations], [True, False, False])
        self.assertEqual([it.improvement for it in state.iterations], [0.02, None, None])
        self.assertEqual(state.failed_attempts, 2)
        self.assertEqual(state.final.target_metric_value, 0.30)
        self.assertEqual((state.final.final_agent_dir / SKIM_PROMPT).read_text(), "iteration_001")
        for it, version in zip(state.iterations, ("baseline", "iteration_001", "iteration_001"), strict=True):
            summary = json.loads(it.diagnostics_summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["run_id"], state.run_id)
            self.assertEqual(summary["version_id"], version)
        saved = json.loads(orch.experiment_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["iterations"][1]["comparison"]["paired_count"], 1)
        self.assertEqual(saved["iterations"][2]["comparison"]["reason"], "incomplete_scores")
