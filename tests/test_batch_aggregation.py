"""Global artifact contracts for a frozen sample, without external services."""

import csv
import json
import shutil
import threading
import unittest
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from app.modules.diagnostics import diagnose, diagnose_run, load_diagnostic_cases
from app.modules.evaluator import Evaluator, compare_evaluations
from app.modules.evaluator.metrics import METRIC_NAMES
from app.modules.evaluator.report import write_evaluation_report
from app.common.llm import LLMService
from app.modules.orchestrator.batching import BatchResult, merge_batch_results, run_batches, split_batches
from app.modules.optimizer.diagnostic_report import load_diagnosis_reports


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class AggregationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.output = self.root / "baseline"
        for name in ("runner", "evaluator"):
            (self.output / name).mkdir(parents=True)
        self.service = LLMService(model="offline")
        self.ids = ["z", "10", "failed", "a", "2"]
        self.questions = [
            {"id": key, "question": f"Вопрос {key}?", "reference_answer": f" answer {key} "}
            for key in self.ids
        ]
        self.batches = split_batches(self.questions, 3)
        self.runner = [
            {"id": row["id"], "question": row["question"], "status": "ok", "answer": row["id"],
             "trajectory": [{"action": "fetch_s", "observation": f"Evidence {i}"}]}
            for i, row in enumerate(self.questions)
        ]
        self.runner[2].update(status="error", answer=None, error="timeout", trajectory=None)
        self.evaluation = [
            {"id": key, "status": "ok", "fact_recall": score, "fact_precision": precision,
             "retrieval_fact_recall": 1, "duration_ms": i + 1}
            for i, (key, score, precision) in enumerate(zip(
                self.ids, [0, 1, None, 0.2, None], [None, 0, None, 1, 1], strict=True,
            ))
        ]
        self.evaluation[2].update(status="error", retrieval_fact_recall=None)
        del self.evaluation[4]["fact_recall"]
        self.results = []
        for number, positions in enumerate(((2, 0, 1), (4, 3)), start=1):
            folder = self.output / "batches" / f"batch_{number:03d}"
            runner = folder / "runner/results.jsonl"
            evaluator = folder / "evaluator/results.jsonl"
            runner.parent.mkdir(parents=True)
            evaluator.parent.mkdir()
            write_rows(runner, [self.runner[i] for i in positions])
            write_evaluation_report(evaluator.parent, [self.evaluation[i] for i in reversed(positions)])
            (evaluator.parent / "progress.json").write_text('{"key":"local","rows":{}}', encoding="utf-8")
            diagnosis = diagnose_run(
                run_results_path=runner, evaluation_results_path=evaluator,
                output_dir=folder / "diagnostics", run_id="run", version_id="baseline",
            )
            self.results.append(BatchResult(number, runner, evaluator, diagnosis))

    def merge(self, results=None, *, diagnostics=True, output=None):
        return merge_batch_results(
            self.results if results is None else results, batches=self.batches,
            output_dir=output or self.output, model=self.service.model, base_url=self.service.base_url,
            run_id="run", version_id="baseline", with_diagnostics=diagnostics,
        )

    def local_files(self):
        return {p: p.read_bytes() for p in (self.output / "batches").rglob("*") if p.is_file()}

    def assert_unpublished(self):
        self.assertEqual(set(self.output.iterdir()), {self.output / d for d in ("runner", "evaluator", "batches")})
        for name in ("runner", "evaluator"):
            self.assertFalse(any((self.output / name).iterdir()))

    def test_out_of_order_completion_and_unequal_batches_match_single_report(self):
        local = self.local_files()
        finished = []
        second = threading.Event()

        def complete(number, rows):
            if number == 1:
                self.assertTrue(second.wait(5))
            result = self.results[number - 1]
            finished.append(result)
            if number == 2:
                second.set()
            return result

        ordered = run_batches(self.batches, max_workers=2, process_batch=complete)
        self.assertEqual(ordered, self.results)
        self.assertEqual(finished, self.results[::-1])
        merged = self.merge(finished)
        self.assertEqual(read_rows(merged.runner_results_path), self.runner)
        self.assertEqual(read_rows(merged.evaluation_results_path), self.evaluation)
        summary = json.loads(merged.evaluation_summary_path.read_text(encoding="utf-8"))
        self.assertEqual(summary["total_questions"], 5)
        self.assertEqual(summary["successful_questions"], 4)
        self.assertEqual(summary["failed_questions"], 1)
        self.assertEqual(summary["fact_recall"]["count"], 3)
        self.assertAlmostEqual(summary["fact_recall"]["mean"], 0.4)
        self.assertEqual(summary["faithfulness"], {"count": 0, "mean": None})
        self.assertEqual(summary["duration_ms"], {"count": 4, "mean": 3.0})
        expected = self.root / "single"
        expected.mkdir()
        write_evaluation_report(expected, self.evaluation)
        for file in expected.iterdir():
            self.assertEqual((self.output / "evaluator" / file.name).read_bytes(), file.read_bytes())
        with (self.output / "evaluator/results.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["fact_recall"] for r in rows], ["0", "1", "", "0.2", ""])
        comparison = compare_evaluations(merged.evaluation_results_path, merged.evaluation_results_path,
                                         metric="fact_recall", expected_ids=self.ids)
        self.assertEqual((comparison.reason, comparison.paired_count), ("incomplete_scores", 3))
        self.assertEqual(self.local_files(), local)

    def test_global_diagnosis_patterns_evidence_and_optimizer_input(self):
        with patch("app.modules.diagnostics.artifacts.diagnose", side_effect=AssertionError("repeated diagnosis")):
            merged = self.merge(self.results[::-1])
        cases = load_diagnostic_cases(merged.runner_results_path, merged.evaluation_results_path)
        expected = diagnose(cases, run_id="run", version_id="baseline")
        self.assertEqual(merged.diagnosis_result, expected)
        directory = self.output / "diagnostics"
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary, asdict(expected.summary))
        self.assertEqual(summary["report_indices"], list(range(5)))
        pattern = next(p for p in summary["patterns"] if p["rule_id"] == "answer_coverage_gap")
        self.assertEqual(pattern["report_indices"], [0, 3])
        reports = load_diagnosis_reports(directory / "diagnoses.jsonl")
        self.assertEqual([r["case_id"] for r in reports], self.ids)
        self.assertEqual(reports, [asdict(report) for report in expected.reports])
        for case, report in zip(cases, reports, strict=True):
            for source in [report, *report["signals"]]:
                for ref in source["evidence_refs"]:
                    value = case
                    for part in ref["path"]:
                        value = value[part]

    def test_global_progress_reuses_zero_and_retries_only_missing_scores(self):
        merged = self.merge()
        directory = self.root / "replay"
        directory.mkdir()
        progress = merged.evaluation_results_path.with_name("progress.json")
        shutil.copyfile(progress, directory / "progress.json")
        saved = json.loads(progress.read_text(encoding="utf-8"))
        self.assertNotEqual(saved["key"], "local")
        self.assertNotIn("failed", saved["rows"])
        self.assertEqual(saved["rows"]["z"]["fact_recall"], 0)
        self.assertIsNone(saved["rows"]["z"]["fact_precision"])
        with ExitStack() as stack:
            evaluator = Evaluator(self.service, save_progress=True, resources=stack)
            scores = {name: stack.enter_context(patch.object(getattr(evaluator._metrics, name), "score",
                                                            return_value=0.9)) for name in METRIC_NAMES}
            evaluator.evaluate(evaluation_dataset=self.questions, run_results_path=merged.runner_results_path,
                               output_dir=directory)
        self.assertEqual({name: score.call_count for name, score in scores.items()}, {
            "fact_recall": 1, "fact_precision": 1, "retrieval_fact_recall": 0, "faithfulness": 4,
        })
        self.assertEqual(read_rows(directory / "results.jsonl")[0]["fact_recall"], 0)

    def test_candidate_without_diagnostics(self):
        output = self.root / "iteration_001"
        merged = self.merge([replace(r, diagnosis_result=None) for r in self.results],
                            diagnostics=False, output=output)
        self.assertIsNone(merged.diagnosis_result)
        self.assertFalse((output / "diagnostics").exists())
        self.assertEqual(read_rows(merged.runner_results_path), self.runner)

    def test_candidate_preserves_existing_parent_diagnostics(self):
        output = self.root / "iteration_002"
        parent = output / "diagnostics/diagnoses.jsonl"
        parent.parent.mkdir(parents=True)
        parent.write_bytes(b"existing parent diagnosis")
        self.merge([replace(r, diagnosis_result=None) for r in self.results],
                   diagnostics=False, output=output)
        self.assertEqual(parent.read_bytes(), b"existing parent diagnosis")

    def test_single_failed_question_has_empty_progress_and_no_fabricated_scores(self):
        self.batches = [[self.questions[2]]]
        result = self.results[0]
        write_rows(result.runner_results_path, [self.runner[2]])
        write_rows(result.evaluation_results_path, [self.evaluation[2]])
        merged = self.merge([replace(result, diagnosis_result=None)], diagnostics=False)
        summary = json.loads(merged.evaluation_summary_path.read_text(encoding="utf-8"))
        self.assertEqual(summary["failed_questions"], 1)
        self.assertEqual(summary["successful_questions"], 0)
        for metric in METRIC_NAMES:
            self.assertEqual(summary[metric], {"count": 0, "mean": None})
        progress = merged.evaluation_results_path.with_name("progress.json")
        self.assertEqual(json.loads(progress.read_text(encoding="utf-8"))["rows"], {})

    def test_duplicate_in_frozen_sample_across_batches(self):
        self.batches[-1][-1] = dict(self.questions[-1], id=" z ")
        with self.assertRaisesRegex(ValueError, "Повторяющийся id"):
            self.merge()
        self.assert_unpublished()

    def test_missing_duplicate_and_unknown_batches(self):
        first, last = self.results
        for results in ([], [first], [first, first], [first, replace(last, batch_id=3)]):
            with self.subTest(ids=[r.batch_id for r in results]), self.assertRaises(ValueError):
                self.merge(results)
            self.assert_unpublished()

    def test_invalid_runner_and_evaluator_ids_are_rejected_before_publication(self):
        last = self.results[-1]
        for path in (last.runner_results_path, last.evaluation_results_path):
            rows = read_rows(path)
            for problem, changed in (
                ("missing", rows[:1]), ("duplicate", rows + [dict(rows[0], id=f" {rows[0]['id']} ")]),
                ("unknown", [rows[0], dict(rows[1], id="alien")]),
                ("wrong batch", [rows[0], dict(rows[1], id="z")]),
                ("bool", [rows[0], dict(rows[1], id=True)]),
            ):
                with self.subTest(path=path, problem=problem):
                    write_rows(path, changed)
                    before = self.local_files()
                    with self.assertRaises(ValueError):
                        self.merge()
                    self.assert_unpublished()
                    self.assertEqual(self.local_files(), before)
            write_rows(path, rows)

    def test_wrong_question_and_inconsistent_status(self):
        path = self.results[0].runner_results_path
        rows = read_rows(path)
        for changes in ({"question": "wrong"}, {"status": "error"}):
            with self.subTest(changes=changes):
                write_rows(path, [rows[0], dict(rows[1], **changes), rows[2]])
                with self.assertRaises(ValueError):
                    self.merge()
                self.assert_unpublished()

    def test_diagnostics_require_exact_ids_run_and_version(self):
        first, last = self.results
        diagnosis = last.diagnosis_result
        a, b = diagnosis.reports
        for reports in ([a], [a, a], [a, replace(b, case_id="alien")], [a, replace(b, case_id=None)],
                        [a, replace(b, version_id="candidate")], [a, replace(b, run_id="other")]):
            with self.subTest(reports=[r.case_id for r in reports]), self.assertRaises(ValueError):
                self.merge([first, replace(last, diagnosis_result=replace(diagnosis, reports=reports))])
            self.assert_unpublished()
        with self.assertRaises(ValueError):
            self.merge([first, replace(last, diagnosis_result=None)])
        self.assert_unpublished()

    def test_failed_chain_never_publishes_or_removes_local_files(self):
        before = self.local_files()

        def fail_second(number, rows):
            if number == 2:
                raise RuntimeError("batch failed")
            return self.results[0]

        with self.assertRaisesRegex(RuntimeError, "batch failed"):
            self.merge(run_batches(self.batches, max_workers=2, process_batch=fail_second))
        self.assert_unpublished()
        self.assertEqual(self.local_files(), before)

    def test_write_and_publish_failures_leave_no_partial_reports(self):
        before = self.local_files()
        with patch("app.modules.orchestrator.batching.write_diagnosis_result", side_effect=OSError("write failed")), \
                self.assertRaisesRegex(OSError, "write failed"):
            self.merge()
        self.assert_unpublished()
        original = Path.replace
        published = []

        def fail_second(path, target):
            if target.parent == self.output:
                published.append(target)
                if len(published) == 2:
                    raise OSError("publish failed")
            return original(path, target)

        with patch.object(Path, "replace", fail_second), self.assertRaisesRegex(OSError, "publish failed"):
            self.merge()
        self.assert_unpublished()
        self.assertEqual(self.local_files(), before)

    def test_existing_reports_are_preserved(self):
        self.merge()
        before = {p: p.read_bytes() for p in self.output.rglob("*") if p.is_file()}
        with self.assertRaises(FileExistsError):
            self.merge()
        self.assertEqual({p: p.read_bytes() for p in self.output.rglob("*") if p.is_file()}, before)
