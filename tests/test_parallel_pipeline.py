"""Full optimization with real worker processes and deterministic offline judgments."""

import json
import logging
import math
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext, redirect_stdout
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent
from unittest.mock import patch

from openai import OpenAI

from app.modules.diagnostics import diagnose_run
from app.modules.evaluator.metrics import ContextRecall, FactualCorrectnessPatched, FaithfulnessPatched
from app.common.llm import LLMService
from app.modules.orchestrator.models import ExperimentConfig
from app.modules.optimization_pipeline import run_pipeline
from app.modules.orchestrator.orchestrator import Orchestrator
from app.modules.orchestrator.storage import (
    FULL_ANSWER_RULE, SKIM_PROMPT, apply_patch, prepare_outputs, write_experiment_state,
)
from app.modules.optimizer import PromptOptimizer
from app.modules.runner import SkimSearchAdapter
from examples import run_pipeline as cli


MODULE = "app.modules.orchestrator.orchestrator"
IDS = ["z", "10", "1", "b", "3"]
PROMPT = f"""Research locally.
# How to work
- Verify evidence using method 0.

# Answer
<answer>...</answer> {FULL_ANSWER_RULE}
"""


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def snapshot(directory):
    return {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()}


class ParallelPipelineTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        source = self.root / "source"
        prompt = source / SKIM_PROMPT
        prompt.parent.mkdir(parents=True)
        prompt.write_text(PROMPT, encoding="utf-8")
        (source / "agent_search/__init__.py").write_text(dedent("""\
            from pathlib import Path

            def as_units(docs):
                return docs

            class Agent:
                def index(self, units):
                    assert units == [{"id": "d", "text": "Evidence"}]

                def search(self, question, k):
                    path = Path(__file__).parent / "tasks/research/prompt.md"
                    method = path.read_text(encoding="utf-8").split("method ")[1].split(".")[0]
                    self.last_trajectory_meta = {
                        "final_answer": method + "|" + question,
                        "trajectory": [{"action": "fetch_s", "observation": "Evidence for " + question}],
                        "stopped": "answer",
                    }
                    return ["d"]

            def build_agent(*args, **kwargs):
                return Agent()
        """), encoding="utf-8")
        self.config = ExperimentConfig(
            agent_path=source, evaluation_dataset_path=self.root / "data.jsonl",
            corpus_path=self.root / "docs.jsonl", final_agent_dir=self.root / "unused",
            optimizer_type="prompt", stopping_mode="max_iterations", max_iterations=1,
            target_metric="fact_recall", batch_size=2, max_workers=2, sample_size=5,
        )
        self.config.corpus_path.write_text('{"id":"d","text":"Evidence"}\n', encoding="utf-8")
        self.write_sample(IDS)
        self.llm = LLMService(model="offline")
        self.scores = {0: [0.3] * 5, 1: [0.4] * 4 + [0], 2: [0.1] * 5, 3: [0.2] * 5}
        self.proposals = []
        self.classifications = []
        self.judgments = []
        self.lock = threading.Lock()
        self.invalid_patch = False

        def score(metric, *, response, reference):
            method, key = response.split("|")
            self.assertEqual(reference, "secret-" + key)
            if metric.mode == "precision":
                return 1
            with self.lock:
                self.judgments.append((int(method), key))
            return self.scores[int(method)][self.ids.index(key)]

        self.enterContext(patch.object(FactualCorrectnessPatched, "score", score))
        for metric in (ContextRecall, FaithfulnessPatched):
            self.enterContext(patch.object(metric, "score", return_value=1))
        self.enterContext(patch.object(self.llm, "chat", self.chat))

    def write_sample(self, ids):
        self.ids = ids
        self.config.evaluation_dataset_path.write_text("".join(
            json.dumps({"id": key, "question": key, "reference_answer": "secret-" + key}) + "\n"
            for key in [*ids, "outside-sample"]
        ), encoding="utf-8")

    def chat(self, messages, **kwargs):
        payload = json.loads(messages[1]["content"])
        if "rules" not in payload:
            with self.lock:
                self.classifications.append(payload)
            return '{"failure_type":"INCOMPLETE_ANSWER"}'
        self.proposals.append(payload)
        method = len(self.proposals)
        after = "- Replace {{tools}}" if self.invalid_patch else f"- Verify evidence using method {method}."
        return json.dumps({
            **payload["hypotheses"][0], "rule_index": 0, "after": after,
            "rationale": "Check the evidence.",
        })

    def experiment(self, name="run", *, source=None, **changes):
        return run_pipeline(self.llm, config=replace(self.config, **changes),
                            work_dir=self.root / name, reuse_baseline=source)

    def test_equivalent_to_sequential_and_one_patch_after_global_publication(self):
        sequential = self.experiment("serial", batch_size=None, max_workers=1)
        self.assertFalse((self.root / "serial/baseline/batches").exists())
        self.proposals.clear()
        self.classifications.clear()
        self.judgments.clear()
        root = self.root / "run"
        owner = threading.get_ident()
        stages = []

        def save(state, *args):
            self.assertEqual(threading.get_ident(), owner)
            stages.append(state.current_stage)
            write_experiment_state(state, *args)

        def optimize(optimizer, *, diagnosis_path, **kwargs):
            self.assertEqual(threading.get_ident(), owner)
            self.assertEqual(diagnosis_path, root / "iteration_001/diagnostics/diagnoses.jsonl")
            self.assertEqual([r["case_id"] for r in rows(diagnosis_path)], IDS)
            self.assertEqual(snapshot(diagnosis_path.parent), snapshot(root / "baseline/diagnostics"))
            self.assertEqual(len(rows(root / "baseline/evaluator/results.jsonl")), 5)
            self.assertEqual(len(list(root.glob("baseline/batches/*/diagnostics/summary.json"))), 3)
            return original(optimizer, diagnosis_path=diagnosis_path, **kwargs)

        original = PromptOptimizer.optimize
        with patch.object(PromptOptimizer, "optimize", autospec=True, side_effect=optimize) as optimizer, \
                patch(MODULE + ".apply_patch", wraps=apply_patch) as apply, \
                patch(MODULE + ".diagnose_run", wraps=diagnose_run) as diagnose, \
                patch(MODULE + ".write_experiment_state", save), \
                self.assertLogs("app.modules.orchestrator", "INFO") as logs:
            parallel = self.experiment()

        self.assertEqual(optimizer.call_count, 1)
        self.assertEqual(apply.call_count, 1)
        self.assertEqual(diagnose.call_count, 3)
        self.assertEqual(len(self.classifications), 5)
        self.assertEqual(len(self.proposals), 1)
        self.assertEqual(self.proposals[0]["reports_count"], 5)
        self.assertNotIn("secret-", str(self.proposals))
        self.assertLess(stages.index("baseline_batches"), stages.index("optimizer"))
        self.assertLess(stages.index("patch"), stages.index("candidate_batches"))
        self.assertIn("decision", stages)
        self.assertEqual(stages[-1], "completed")
        for label in ("Версия baseline", "Версия iteration_001", "суммарное время батчей",
                      "Агрегация baseline", "batch_002/evaluator", "общее время"):
            self.assertIn(label, "\n".join(logs.output))

        before, after = sequential.iterations[0], parallel.iterations[0]
        self.assertEqual(before.comparison, after.comparison)
        self.assertEqual(after.comparison.paired_count, 5)
        self.assertEqual(after.improvement, 0.02)
        self.assertTrue(after.accepted)
        self.assertEqual(before.patch_path.read_bytes(), after.patch_path.read_bytes())
        self.assertEqual(parallel.final.target_metric_value, sequential.final.target_metric_value)
        self.assertEqual(snapshot(parallel.final.final_agent_dir), snapshot(sequential.final.final_agent_dir))
        self.assertEqual([dict(r, run_id=None) for r in rows(before.diagnostics_results_path)],
                         [dict(r, run_id=None) for r in rows(after.diagnostics_results_path)])
        for old, new in ((sequential.baseline, parallel.baseline), (before, after)):
            for field in ("runner_results_path", "evaluation_results_path"):
                expected = rows(getattr(old, field))
                actual = rows(getattr(new, field))
                self.assertEqual([r["id"] for r in actual], IDS)
                self.assertEqual([dict(r, duration_ms=None) for r in actual],
                                 [dict(r, duration_ms=None) for r in expected])
            batches = sorted((new.agent_path.parent / "batches").iterdir())
            self.assertEqual([[r["id"] for r in rows(b / "runner/results.jsonl")] for b in batches],
                             [IDS[:2], IDS[2:4], IDS[4:]])
        self.assertFalse(list(root.glob("iteration_001/batches/*/diagnostics")))
        self.assertEqual(len(self.judgments), 10)

    def test_stress_100_questions_matches_sequential(self):
        self.write_sample([f"q-{i * 37 % 100}" for i in range(100)])
        self.scores = {0: [0.1 + (i % 7) / 20 for i in range(100)],
                       1: [0.5 + (i % 3) / 10 for i in range(100)]}
        expected = self.run_stress_case(None, 1)
        for size, workers in ((17, 1), (10, 2), (7, 5), (10, 10)):
            with self.subTest(size=size, workers=workers):
                self.assertEqual(self.run_stress_case(size, workers), expected)

    def run_stress_case(self, size, workers):
        self.proposals.clear()
        self.classifications.clear()
        self.judgments.clear()
        processes, clients = [], []
        gate = threading.Barrier(workers, timeout=15)
        first_wave = set(self.ids[::size or 100][:workers])
        second_done = threading.Event()
        ask = SkimSearchAdapter.ask

        def observe(adapter, question):
            if adapter._next_id == 0:
                with self.lock:
                    processes.append((adapter.process, adapter._reader))
                if question in first_wave:
                    gate.wait()
                    # The next version starts only after this first batch has finished.
                    if workers > 1 and question == self.ids[0]:
                        self.assertTrue(second_done.wait(15))
                        second_done.clear()
            return ask(adapter, question)

        def client(**kwargs):
            instance = OpenAI(**kwargs)
            with self.lock:
                clients.append(instance)
            return instance

        def completion(record):
            if "/batch_002: завершён за " in record.getMessage():
                second_done.set()
            return True

        logger = logging.getLogger(MODULE)
        logger.addFilter(completion)
        original = PromptOptimizer.optimize
        try:
            with self.assertLogs(logger, "INFO") as logs, \
                    patch.object(SkimSearchAdapter, "ask", observe), \
                    patch("app.modules.evaluator.ragas_llm.OpenAI", client), \
                    patch.object(PromptOptimizer, "optimize", autospec=True, side_effect=original) as optimize:
                state = self.experiment(f"stress_{size}_{workers}", sample_size=100,
                                        batch_size=size, max_workers=workers)
        finally:
            logger.removeFilter(completion)

        count = 2 * math.ceil(100 / (size or 100))
        self.assertEqual(len(processes), count)
        self.assertTrue(all(p.poll() is not None and not t.is_alive() for p, t in processes))
        self.assertFalse(any(t.name.startswith("batch_") for t in threading.enumerate()))
        self.assertEqual(len(set(clients)), count)
        self.assertTrue(all(c.is_closed() for c in clients))
        self.assertEqual(optimize.call_count, 1)
        self.assertEqual(len(self.proposals), 1)
        self.assertEqual(self.proposals[0]["reports_count"], 100)
        self.assertEqual(len(self.classifications), 100)
        self.assertCountEqual(self.judgments, [(m, key) for m in (0, 1) for key in self.ids])
        candidate, = state.iterations
        self.assertTrue(candidate.accepted)
        self.assertEqual(candidate.comparison.paired_count, 100)
        result = [candidate.comparison, candidate.patch_path.read_bytes(), snapshot(state.final.final_agent_dir)]
        for version in (state.baseline, candidate):
            name = version.agent_path.parent.name
            if workers > 1:
                log = "\n".join(logs.output)
                self.assertLess(log.index(name + "/batch_002: завершён"), log.index(name + "/batch_001: завершён"))
            for path in (version.runner_results_path, version.evaluation_results_path):
                records = rows(path)
                self.assertEqual([r["id"] for r in records], self.ids)
                self.assertTrue(all(r["status"] == "ok" for r in records))
                result.append([dict(r, duration_ms=None) for r in records])
            summary = read_json(version.evaluation_summary_path)
            del summary["duration_ms"]
            result.append(summary)
        reports = rows(candidate.diagnostics_results_path)
        self.assertEqual([r["case_id"] for r in reports], self.ids)
        result.append([dict(r, run_id=None) for r in reports])
        summary = read_json(candidate.diagnostics_summary_path)
        for record in [summary, *summary["patterns"]]:
            record["run_id"] = None
        result.append(summary)
        return result

    def local_service(self, respond, timeout=5):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                self.send_response(200 if self.path == "/v1/models" else 404)
                self.end_headers()

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                result = respond(body["messages"])
                if result is None:
                    return  # Drop the connection without a reply.
                status, payload = result
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        server = self.enterContext(ThreadingHTTPServer(("127.0.0.1", 0), Handler))
        server.daemon_threads = False
        thread = threading.Thread(target=server.serve_forever, args=(0.02,))
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        return LLMService(model="offline", base_url=f"http://127.0.0.1:{server.server_port}/v1",
                          request_timeout=timeout, api_key="local-test-key")

    def test_http_parallel_diagnostics_then_429_and_503_retry_only_optimizer(self):
        gate = threading.Barrier(2, timeout=4)
        proposals, questions = [], []

        def respond(messages):
            payload = json.loads(messages[-1]["content"])
            if "rules" in payload:
                proposals.append(payload)
                if len(proposals) < 3:
                    return (429 if len(proposals) == 1 else 503), {"error": "temporarily unavailable"}
            else:
                with self.lock:
                    questions.append(payload)
                    wait = len(questions) <= 2
                if wait:
                    gate.wait()
            return 200, {"choices": [{"message": {"content": self.chat(messages)}}],
                         "provider": "loopback", "usage": {"prompt_tokens": 13, "completion_tokens": 5, "cost": 0.01}}

        with self.local_service(respond) as self.llm, self.assertLogs("app", "INFO") as logs, \
                patch(MODULE + ".apply_patch", wraps=apply_patch) as apply:
            state = self.experiment()
        self.assertTrue(state.iterations[0].accepted)
        self.assertEqual(len(questions), 5)
        self.assertEqual(proposals, self.proposals * 3)
        self.assertEqual(len(proposals), 3)
        self.assertEqual(apply.call_count, 1)
        self.assertCountEqual(self.judgments, [(m, key) for m in (0, 1) for key in IDS])
        messages = "\n".join(logs.output)
        self.assertIn("LLM HTTP 429", messages)
        self.assertIn("LLM HTTP 503", messages)
        self.assertNotIn("local-test-key", messages)
        usage = [line for line in logs.output if "LLM request:" in line]
        self.assertEqual(len(usage), 6)
        for line in usage:
            self.assertRegex(line, r"model=offline provider=loopback duration=\d+\.\d+s "
                                   r"prompt_tokens=13 completion_tokens=5 cost=0\.01$")

    def test_http_failures_do_not_break_other_requests_or_expose_key(self):
        gate = threading.Barrier(2, timeout=3)
        release = threading.Event()

        def respond(messages):
            prompt = messages[-1]["content"]
            if prompt == "slow":
                release.wait(5)
                return None
            if prompt == "disconnect":
                return None
            if prompt == "error":
                return 502, {"error": "local-test-key " + "x" * 2048}
            gate.wait()
            return 200, {"choices": [{"message": {"content": prompt}}]}

        with self.local_service(respond, timeout=0.5) as service, ThreadPoolExecutor(4) as pool:
            try:
                calls = {q: pool.submit(service.ask, q) for q in ("slow", "disconnect", "one", "two")}
                for q in ("one", "two"):
                    self.assertEqual(calls[q].result(timeout=4), q)
                for q in ("slow", "disconnect"):
                    with self.assertRaisesRegex(RuntimeError, "LLM request failed"):
                        calls[q].result(timeout=4)
                with self.assertRaisesRegex(RuntimeError, "HTTP 502") as failure:
                    service.ask("error")
                self.assertTrue(failure.exception.__cause__.closed)
                self.assertNotIn("local-test-key", str(failure.exception))
            finally:
                release.set()

    def test_auto_uses_last_accepted_parent_after_rejection(self):
        state = self.experiment(stopping_mode="auto", max_iterations=None, improvement_threshold=0.02)
        self.assertEqual([it.accepted for it in state.iterations], [True, False, False])
        self.assertEqual([it.improvement for it in state.iterations], [0.02, -0.22, -0.12])
        self.assertEqual(state.stop_reason, "improvement_threshold")
        self.assertEqual(state.failed_attempts, 2)
        self.assertEqual(len(self.proposals), 3)
        self.assertEqual(self.proposals[1]["rules"], self.proposals[2]["rules"])
        self.assertEqual(len(self.judgments), 20)
        self.assertEqual(state.current_accepted_agent_path, state.iterations[0].agent_path)
        self.assertEqual(snapshot(state.final.final_agent_dir), snapshot(state.iterations[0].agent_path))
        for it, parent in zip(state.iterations, ("baseline", "iteration_001", "iteration_001"), strict=True):
            self.assertEqual(it.parent_agent_path.parent.name, parent)
            self.assertEqual(read_json(it.diagnostics_summary_path)["version_id"], parent)
            self.assertEqual(read_json(it.optimizer_result_path)["reports_count"], 5)
            self.assertEqual([r["case_id"] for r in rows(it.diagnostics_results_path)], IDS)
            self.assertEqual(len(list(it.agent_path.parent.glob("batches/*/runner/results.jsonl"))), 3)

    def test_partial_target_rejects_high_mean_candidate(self):
        self.scores[1] = [1, 1, None, 1, 1]
        state = self.experiment()
        candidate, = state.iterations
        self.assertEqual(candidate.target_metric_value, 1)
        self.assertEqual(candidate.comparison.reason, "incomplete_scores")
        self.assertEqual(candidate.comparison.paired_count, 4)
        self.assertFalse(candidate.accepted)
        self.assertEqual(state.current_accepted_agent_path, state.baseline.agent_path)
        self.assertEqual(state.final.target_metric_value, 0.3)

    def test_baseline_without_target_never_starts_optimization(self):
        self.scores[0] = [None] * 5
        with patch.object(PromptOptimizer, "optimize") as optimizer, \
                self.assertLogs("app.modules.orchestrator", "ERROR"), self.assertRaisesRegex(RuntimeError, "целевой метрики"):
            self.experiment()
        optimizer.assert_not_called()
        root = self.root / "run"
        self.assertEqual(read_json(root / "experiment.json")["stop_reason"], "baseline_batches_error")
        self.assertEqual(read_json(root / "baseline/evaluator/summary.json")["fact_recall"]["count"], 0)
        self.assertFalse((root / "final_agent").exists())

    def test_one_worker_and_one_large_batch_keep_the_same_decision(self):
        for size, workers, count in ((2, 1, 3), (10, 8, 1)):
            with self.subTest(size=size, workers=workers):
                self.proposals.clear()
                state = self.experiment(f"size_{size}", batch_size=size, max_workers=workers)
                iteration, = state.iterations
                self.assertTrue(iteration.accepted)
                self.assertEqual(iteration.improvement, 0.02)
                self.assertEqual(len(self.proposals), 1)
                for version in (state.baseline, iteration):
                    self.assertEqual(len(list(version.agent_path.parent.glob("batches/batch_*"))), count)

    def test_no_hypothesis_or_invalid_patch_never_runs_candidate(self):
        self.scores[0] = [1] * 5
        skipped = self.experiment("skipped")
        self.assertEqual(skipped.stop_reason, "no_candidate")
        self.assertFalse(self.proposals)
        self.scores[0] = [0.3] * 5
        self.invalid_patch = True
        rejected = self.experiment("rejected", max_workers=1)
        self.assertEqual(rejected.stop_reason, "rejected_proposal")
        self.assertEqual(len(self.proposals), 1)
        for state in (skipped, rejected):
            self.assertIsNone(state.iterations[0].agent_path)
            self.assertFalse((state.final.final_agent_dir.parent / "iteration_001/batches").exists())

    def test_final_batch_error_stops_baseline_or_candidate_without_export(self):
        original = Orchestrator._evaluate
        for version, stage in (("baseline", "baseline_batches"), ("iteration_001", "candidate_batches")):
            root = self.root / stage
            attempts = []

            def fail(orch, *, output_dir, **kwargs):
                if output_dir == root / version / "batches/batch_002/evaluator":
                    attempts.append(output_dir)
                    raise RuntimeError("evaluation stopped")
                return original(orch, output_dir=output_dir, **kwargs)

            with self.subTest(stage=stage), patch.object(Orchestrator, "_evaluate", fail), \
                    patch(MODULE + ".compare_evaluations") as compare, \
                    self.assertLogs("app.modules.orchestrator", "WARNING"), \
                    self.assertRaisesRegex(RuntimeError, "batch_002/evaluator"):
                self.experiment(stage)
            self.assertEqual(len(attempts), 3)
            compare.assert_not_called()
            saved = read_json(root / "experiment.json")
            self.assertEqual(saved["status"], "failed")
            self.assertEqual(saved["stop_reason"], stage + "_error")
            self.assertFalse((root / "final_agent").exists())
            self.assertTrue((root / version / "batches/batch_002/runner/results.jsonl").exists())
            self.assertFalse((root / version / "runner/results.jsonl").exists())
            self.assertFalse((root / version / "evaluator/summary.json").exists())
            if version == "baseline":
                self.assertFalse(self.proposals)
                self.assertFalse(saved["iterations"])
                self.assertIsNone(saved["baseline"]["runner_results_path"])
            else:
                self.assertEqual(len(self.proposals), 1)
                self.assertEqual(saved["iterations"][0]["status"], "failed")
                self.assertIsNone(saved["iterations"][0]["comparison"])

    def test_cli_reuses_parallel_baseline_in_new_directory(self):
        source = self.root / "source_run"
        self.experiment(source.name)
        original = snapshot(source)
        self.proposals.clear()
        self.judgments.clear()
        config = read_json(cli.PROJECT_ROOT / "data/optimization_config_example.json")
        config["skim_python"] = None
        config_path = self.root / "config.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        args = ["pipeline", "--from-baseline", str(source), "--model", "offline",
                "--config", str(config_path), "--batch-size", "3", "--max-workers", "2"]
        with patch("sys.argv", args), patch.object(cli, "PROJECT_ROOT", self.root), \
                patch.object(cli, "LLMService", return_value=nullcontext(self.llm)), \
                patch.object(cli, "logging"), redirect_stdout(StringIO()):
            cli.main()

        output, = (self.root / "runs").glob("*/experiment")
        saved = read_json(output / "experiment.json")
        self.assertEqual(saved["status"], "completed")
        self.assertTrue(saved["iterations"][0]["accepted"])
        self.assertFalse((output / "baseline/batches").exists())
        self.assertEqual((output / "baseline/runner/results.jsonl").read_bytes(),
                         (source / "baseline/runner/results.jsonl").read_bytes())
        self.assertEqual(read_json(output / "baseline/evaluator/progress.json"),
                         read_json(source / "baseline/evaluator/progress.json"))
        self.assertCountEqual(self.judgments, [(1, key) for key in IDS])
        batches = sorted(output.glob("iteration_001/batches/*/runner/results.jsonl"))
        self.assertEqual([[r["id"] for r in rows(path)] for path in batches], [IDS[:3], IDS[3:]])
        self.assertEqual(snapshot(source), original)
        self.assertEqual(len(self.proposals), 1)

    def test_legacy_baseline_resumes_only_missing_metric_then_batches_candidate(self):
        self.experiment("legacy", batch_size=None, max_workers=1)
        source = self.root / "legacy"
        state = read_json(source / "experiment.json")
        for field in ("max_workers", "batch_size"):
            del state["config"][field]
        (source / "experiment.json").write_text(json.dumps(state), encoding="utf-8")
        path = source / "baseline/evaluator/progress.json"
        progress = read_json(path)
        progress["rows"]["z"]["fact_recall"] = None
        path.write_text(json.dumps(progress), encoding="utf-8")
        before = snapshot(source)
        self.proposals.clear()
        self.judgments.clear()
        self.config.evaluation_dataset_path.unlink()
        self.config.corpus_path.unlink()
        original = Orchestrator._run_agent
        with patch.object(Orchestrator, "_run_agent", autospec=True, side_effect=original) as runner:
            replay = self.experiment("replay", source=source)
        self.assertEqual(runner.call_count, 3)
        for call in runner.call_args_list:
            self.assertEqual(call.kwargs["agent_path"], replay.iterations[0].agent_path)
        self.assertCountEqual(self.judgments, [(0, "z"), *((1, key) for key in IDS)])
        self.assertEqual(replay.reused_baseline, source)
        self.assertEqual(snapshot(source), before)
        self.assertTrue(replay.iterations[0].accepted)

    def test_existing_experiment_or_unfinished_output_cannot_be_overwritten(self):
        self.experiment()
        root = self.root / "run"
        before = snapshot(root)
        with self.assertLogs("app.modules.orchestrator", "ERROR"):
            for name, source in (("run", None), ("run", root), ("run/new", root)):
                with self.subTest(name=name, source=source), self.assertRaises(FileExistsError):
                    self.experiment(name, source=source)
        self.assertEqual(snapshot(root), before)
        self.assertFalse((root / "new").exists())
        partial = self.root / "partial"
        artifact = partial / "baseline/evaluator/progress.json"
        artifact.parent.mkdir(parents=True)
        artifact.write_bytes(b"unfinished")
        with self.assertLogs("app.modules.orchestrator", "ERROR"), self.assertRaises(FileExistsError):
            self.experiment("partial")
        self.assertEqual(snapshot(partial), {artifact.relative_to(partial): b"unfinished"})

    def test_another_run_claiming_empty_directory_keeps_its_state(self):
        def claim_after_check(directory):
            prepare_outputs(directory)
            (directory / "inputs").mkdir()
            (directory / "experiment.json").write_bytes(b"another run")

        with patch(MODULE + ".prepare_outputs", claim_after_check), \
                self.assertLogs("app.modules.orchestrator", "ERROR"), self.assertRaises(FileExistsError):
            self.experiment()
        self.assertEqual((self.root / "run/experiment.json").read_bytes(), b"another run")
        self.assertFalse(self.proposals)

    def test_publication_conflict_stops_before_optimizer_and_keeps_batches(self):
        root = self.root / "run"
        existing = root / "baseline/evaluator/summary.json"
        original = Orchestrator._run_batches

        def create_conflict(orch, **kwargs):
            results = original(orch, **kwargs)
            existing.write_bytes(b"previous result")
            return results

        with patch.object(Orchestrator, "_run_batches", create_conflict), \
                patch.object(PromptOptimizer, "optimize") as optimizer, \
                self.assertLogs("app.modules.orchestrator", "ERROR"), self.assertRaises(FileExistsError):
            self.experiment()
        optimizer.assert_not_called()
        self.assertEqual(existing.read_bytes(), b"previous result")
        self.assertFalse((root / "baseline/runner/results.jsonl").exists())
        self.assertEqual(len(list(root.glob("baseline/batches/*/evaluator/summary.json"))), 3)
        self.assertFalse((root / "final_agent").exists())
        saved = read_json(root / "experiment.json")
        self.assertEqual(saved["status"], "failed")
        self.assertIsNone(saved["baseline"]["evaluation_summary_path"])
