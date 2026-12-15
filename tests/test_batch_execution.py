"""Offline concurrency, isolation and failure checks for local batch chains."""

import json
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent
from unittest.mock import patch

import httpx
from openai import OpenAI
from ragas.llms import InstructorLLM

from app.modules.diagnostics import diagnose_run
from app.modules.evaluator import Evaluator
from app.modules.evaluator.metrics import METRIC_NAMES, RagasMetrics
from app.modules.evaluator.ragas_llm import create_ragas_llm
from app.common.llm import LLMService
from app.modules.orchestrator.batching import BatchResult, run_batches
from app.modules.orchestrator.models import ExperimentConfig
from app.modules.orchestrator.orchestrator import Orchestrator
from app.modules.orchestrator.storage import FULL_ANSWER_RULE, SKIM_PROMPT
from app.modules.runner import AgentRunner, SkimSearchAdapter


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class SchedulingTests(unittest.TestCase):
    def test_limit_and_worker_reuse(self):
        for count, limit in ((3, 1), (6, 2), (2, 8)):
            with self.subTest(count=count, limit=limit):
                workers = min(count, limit)
                gate = threading.Barrier(workers, timeout=5)
                lock = threading.Lock()
                active = peak = 0

                def process(number, rows):
                    nonlocal active, peak
                    with lock:
                        active += 1
                        peak = max(active, peak)
                    if number <= workers:
                        gate.wait()
                    with lock:
                        active -= 1
                    return BatchResult(number, Path("runner"), Path("evaluator"), None)

                with patch("app.modules.orchestrator.batching.ThreadPoolExecutor", wraps=ThreadPoolExecutor) as pool:
                    results = run_batches([[{"id": i}] for i in range(count)],
                                          max_workers=limit, process_batch=process)
                self.assertEqual(pool.call_args.kwargs["max_workers"], workers)
                self.assertEqual(peak, workers)
                self.assertEqual([r.batch_id for r in results], list(range(1, count + 1)))

    def test_failure_does_not_schedule_remaining_batches(self):
        started = []

        def fail(number, rows):
            started.append(number)
            raise RuntimeError("batch failed")

        with self.assertRaisesRegex(RuntimeError, "batch failed"):
            run_batches([[{"id": i}] for i in range(4)], max_workers=1, process_batch=fail)
        self.assertEqual(started, [1])


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        source = self.root / "source"
        prompt = source / SKIM_PROMPT
        prompt.parent.mkdir(parents=True)
        prompt.write_text(FULL_ANSWER_RULE, encoding="utf-8")
        (source / "agent_search/__init__.py").write_text(dedent("""\
            import os
            import time

            def as_units(docs):
                return docs

            class Agent:
                def index(self, units):
                    assert units == [{"id": "d", "text": "Evidence"}]

                def search(self, question, k):
                    if question == "slow":
                        time.sleep(10)
                    if question == "error":
                        raise RuntimeError("agent failure")
                    self.last_trajectory_meta = {
                        "final_answer": question,
                        "trajectory": [{"action": "fetch_s", "observation": "Evidence"}],
                        "stopped": "answer",
                    }
                    return [str(os.getpid())]

            def build_agent(*args, **kwargs):
                return Agent()
        """), encoding="utf-8")
        self.config = ExperimentConfig(
            agent_path=source, evaluation_dataset_path=self.root / "questions.jsonl",
            corpus_path=self.root / "docs.jsonl", final_agent_dir=self.root / "final",
            optimizer_type="prompt", stopping_mode="max_iterations", max_iterations=1,
            target_metric="fact_recall", max_workers=2, batch_size=1,
        )
        self.config.corpus_path.write_text('{"id":"d","text":"Evidence"}\n', encoding="utf-8")
        self.llm = LLMService(model="offline")
        self.output = self.root / "experiment/baseline"

    def prepare(self, *questions):
        self.config.evaluation_dataset_path.write_text("".join(
            json.dumps({"id": f"id{i}", "question": q, "reference_answer": f"secret{i}"}) + "\n"
            for i, q in enumerate(questions)
        ), encoding="utf-8")
        self.orch = Orchestrator(config=self.config, project_root=self.root,
                                 work_dir="experiment", llm_service=self.llm)
        self.orch._prepare_experiment()

    def run_local(self, diagnostics=True):
        return self.orch._run_batches(agent_path=self.output / "agent", output_dir=self.output,
                                      with_diagnostics=diagnostics)

    def test_independent_stages_and_no_shared_state_writes(self):
        self.prepare("first", "second", "third")
        state = deepcopy(self.orch.state)
        dataset = deepcopy(self.orch._evaluation_dataset)
        saved = self.orch.experiment_path.read_bytes()
        both_running = threading.Barrier(2, timeout=5)
        second_diagnosed = threading.Event()
        third_started = threading.Event()
        lock = threading.Lock()
        runners, adapters, metrics = [], [], []
        references = {row["question"]: row["reference_answer"] for row in dataset}
        original_run = AgentRunner.run
        original_ask = SkimSearchAdapter.ask

        def run(runner, questions, *args, **kwargs):
            with lock:
                runners.append(runner)
            self.assertEqual(set(questions[0]), {"id", "question"})
            return original_run(runner, questions, *args, **kwargs)

        def ask(adapter, question):
            with lock:
                adapters.append((adapter, adapter.process))
            if question == "third":
                third_started.set()
            else:
                both_running.wait()
            if question == "first":
                # A cross-batch barrier after Runner or Evaluator would deadlock here.
                if not second_diagnosed.wait(5) or not third_started.wait(5):
                    raise RuntimeError("another batch could not progress")
            return original_ask(adapter, question)

        def score(instance, *, answer, reference_answer, **kwargs):
            with lock:
                metrics.append(instance)
            self.assertEqual(reference_answer, references[answer])
            return dict.fromkeys(METRIC_NAMES, 1.0)

        def diagnose(**kwargs):
            result = diagnose_run(**kwargs)
            if result.reports[0].case_id == "id1":
                second_diagnosed.set()
            return result

        with patch.object(AgentRunner, "run", run), patch.object(SkimSearchAdapter, "ask", ask), \
                patch.object(RagasMetrics, "calculate", score), \
                patch("app.modules.orchestrator.orchestrator.diagnose_run", diagnose), \
                patch.object(self.orch, "_save_state") as save, \
                patch.object(self.llm, "start") as start, patch.object(self.llm, "stop") as stop:
            results = self.run_local()
        for method in (save, start, stop):
            method.assert_not_called()
        self.assertEqual(self.orch.state, state)
        self.assertEqual(self.orch._evaluation_dataset, dataset)
        self.assertEqual(self.orch.experiment_path.read_bytes(), saved)
        self.assertEqual(len(set(runners)), 3)
        self.assertEqual(len(set(metrics)), 3)
        self.assertEqual(len({a for a, _ in adapters}), 3)
        self.assertTrue(all(a._startup_lock is self.orch._index_startup_lock for a, _ in adapters))
        self.assertEqual(len({p.pid for _, p in adapters}), 3)
        self.assertTrue(all(a.process is None and p.poll() is not None for a, p in adapters))
        self.assertEqual([r.batch_id for r in results], [1, 2, 3])
        for i, result in enumerate(results):
            directory = self.output / "batches" / f"batch_{i+1:03d}"
            self.assertEqual(result.runner_results_path, directory / "runner/results.jsonl")
            self.assertEqual(result.evaluation_results_path, directory / "evaluator/results.jsonl")
            row, = read_rows(result.runner_results_path)
            self.assertNotIn("reference_answer", row)
            self.assertEqual(row["answer"], dataset[i]["question"])
            report, = result.diagnosis_result.reports
            self.assertEqual((report.case_id, report.run_id, report.version_id),
                             (f"id{i}", state.run_id, "baseline"))
            self.assertTrue((directory / "diagnostics/summary.json").is_file())
        self.assertFalse((self.output / "runner/results.jsonl").exists())

    def test_real_ragas_score_in_two_workers_and_client_cleanup(self):
        self.prepare("Alice directed a film.", "Bob directed a film.")
        gate = threading.Barrier(2, timeout=5)
        clients = []
        lock = threading.Lock()

        def track_client(**kwargs):
            client = OpenAI(**kwargs)
            with lock:
                clients.append(client)
            return client

        def generate(model, prompt, response_model):
            # Exercise score(), ascore() and agenerate(), replacing only the SDK request.
            gate.wait()
            fact = "A director made a film."
            payload = {
                "ClaimDecompositionOutput": {"claims": [fact]},
                "NLIStatementOutput": {"statements": [{"statement": fact, "verdict": 1, "reason": "ok"}]},
                "ContextRecallOutput": {"classifications": [{"statement": fact, "attributed": 1, "reason": "ok"}]},
                "StatementGeneratorOutput": {"statements": [fact]},
            }[response_model.__name__]
            return response_model.model_validate(payload)

        with patch("app.modules.evaluator.ragas_llm.OpenAI", track_client), \
                patch.object(InstructorLLM, "_generate_sync", generate):
            results = self.run_local(diagnostics=False)
        self.assertEqual(len(set(clients)), 2)
        self.assertTrue(all(client.is_closed() for client in clients))
        for result in results:
            self.assertIsNone(result.diagnosis_result)
            row, = read_rows(result.evaluation_results_path)
            self.assertEqual([row[name] for name in METRIC_NAMES], [1.0] * 4)
            self.assertTrue(result.evaluation_results_path.with_name("progress.json").exists())
            self.assertFalse((result.runner_results_path.parents[1] / "diagnostics").exists())

    def test_ragas_sdk_transient_errors_retry_only_the_affected_request(self):
        gate = threading.Barrier(2, timeout=5)
        clients = []
        requests = {}
        lock = threading.Lock()

        def client(**kwargs):
            with lock:
                status = (429, 503)[len(clients)]
                requests[status] = []

                def respond(request):
                    requests[status].append(json.loads(request.content))
                    if len(requests[status]) == 1:
                        gate.wait()
                        return httpx.Response(status, headers={"retry-after-ms": "1"},
                                              json={"error": {"message": "retry"}})
                    answer = {"classifications": [{"statement": "A", "attributed": 1, "reason": "yes"}]}
                    return httpx.Response(200, json={
                        "id": "test", "object": "chat.completion", "created": 1, "model": "offline",
                        "choices": [{"index": 0, "finish_reason": "stop",
                                     "message": {"role": "assistant", "content": json.dumps(answer)}}],
                    })

                sdk = OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(respond)))
                clients.append(sdk)
                return sdk

        def score(question):
            with ExitStack() as stack:
                metrics = RagasMetrics(create_ragas_llm(self.llm, resources=stack))
                return metrics.retrieval_fact_recall.score(
                    user_input=question, retrieved_contexts=["A"], reference="A",
                ).value

        with patch("app.modules.evaluator.ragas_llm.OpenAI", client), ThreadPoolExecutor(2) as pool:
            self.assertEqual(list(pool.map(score, ["case-one", "case-two"])), [1, 1])
        self.assertFalse(gate.broken)
        self.assertEqual(set(requests), {429, 503})
        for first, retry in requests.values():
            self.assertEqual(first, retry)
        self.assertNotEqual(requests[429][0], requests[503][0])
        self.assertTrue(all(c.is_closed() for c in clients))

    def test_timeout_restart_holds_startup_lock_through_ready(self):
        self.config.batch_size = 3
        self.config.question_timeout = 0.25
        self.prepare("slow", "recovered", "error")
        lock = self.orch._index_startup_lock
        ready = []
        read = SkimSearchAdapter._read_json

        def observe(adapter, timeout):
            response = read(adapter, timeout)
            if response.get("ready"):
                ready.append((adapter.process, lock.locked()))
            else:
                self.assertFalse(lock.locked())
            return response

        with patch.object(SkimSearchAdapter, "_read_json", observe), \
                patch.object(RagasMetrics, "calculate", return_value=dict.fromkeys(METRIC_NAMES, 1)):
            result, = self.run_local()
        self.assertEqual(len(ready), 2)
        self.assertTrue(all(held and proc.poll() is not None for proc, held in ready))
        self.assertFalse(lock.locked())
        slow, recovered, error = read_rows(result.runner_results_path)
        self.assertIn("TimeoutError", slow["error"])
        self.assertEqual(recovered["answer"], "recovered")
        self.assertEqual(recovered["ranking"], [str(ready[1][0].pid)])
        self.assertEqual(error["status"], "error")
        self.assertEqual([r["status"] for r in read_rows(result.evaluation_results_path)], ["error", "ok", "error"])
        self.assertEqual(len(result.diagnosis_result.reports), 3)

    def test_worker_exit_between_questions_reopens_index_before_next_request(self):
        adapter = SkimSearchAdapter(self.config.corpus_path, agent_path=self.config.agent_path,
                                    index_dir=self.root / "index")
        self.addCleanup(adapter.stop)
        adapter.start()
        first = adapter.process
        self.assertEqual(adapter.ask("first")["answer"], "first")
        first.terminate()
        first.wait(timeout=5)
        self.assertEqual(adapter.ask("next")["answer"], "next")
        self.assertIsNot(adapter.process, first)
        self.assertTrue(first.stdout.closed and first.stdin.closed)

    def test_broken_pipe_does_not_resend_question_or_reuse_damaged_channel(self):
        adapter = SkimSearchAdapter(self.config.corpus_path, agent_path=self.config.agent_path,
                                    index_dir=self.root / "index")
        self.addCleanup(adapter.stop)
        adapter.start()
        first = adapter.process
        with patch.object(first.stdin, "write", side_effect=BrokenPipeError) as write, \
                self.assertRaisesRegex(RuntimeError, "Could not send question"):
            adapter.ask("lost")
        write.assert_called_once()
        self.assertEqual(adapter.ask("next")["answer"], "next")
        self.assertIsNot(adapter.process, first)
        self.assertIsNotNone(first.poll())
        adapter.stop()
        with self.assertRaisesRegex(RuntimeError, "not running"):
            adapter.ask("after stop")

    def test_failed_restart_after_timeout_does_not_poison_remaining_questions(self):
        self.config.batch_size = 4
        self.config.question_timeout = 0.25
        self.prepare("slow", "unavailable", "next", "last", "other batch")
        read = SkimSearchAdapter._read_json
        processes = []
        lock = self.orch._index_startup_lock

        def interrupt_restart(adapter, timeout):
            response = read(adapter, timeout)
            if response.get("ready"):
                processes.append((adapter.process, adapter._reader, lock.locked()))
                if adapter._next_id == 1 and not getattr(adapter, "interrupted", False):
                    adapter.interrupted = True
                    raise OSError("index temporarily unavailable")
            return response

        with patch.object(SkimSearchAdapter, "_read_json", interrupt_restart), \
                patch.object(RagasMetrics, "calculate", return_value=dict.fromkeys(METRIC_NAMES, 1)):
            first, second = self.run_local()
        slow, failed, recovered, last = read_rows(first.runner_results_path)
        self.assertIn("TimeoutError", slow["error"])
        self.assertIn("index temporarily unavailable", failed["error"])
        self.assertEqual([recovered["answer"], last["answer"]], ["next", "last"])
        self.assertEqual(read_rows(second.runner_results_path)[0]["answer"], "other batch")
        self.assertEqual(len(processes), 4)
        self.assertTrue(all(held and p.poll() is not None and not t.is_alive() for p, t, held in processes))

    def test_retries_are_local_to_each_stage(self):
        self.prepare("one")
        original = Evaluator.evaluate
        attempts = []
        processes = []
        start = SkimSearchAdapter.start

        def flaky_start(adapter):
            start(adapter)
            processes.append(adapter.process)
            if len(processes) == 1:
                raise RuntimeError("startup interrupted")

        def flaky_evaluation(evaluator, **kwargs):
            attempts.append(kwargs["run_results_path"].read_bytes())
            if len(attempts) == 1:
                raise RuntimeError("evaluation interrupted")
            original(evaluator, **kwargs)

        def flaky_diagnose(**kwargs):
            if diagnostic.call_count < 3:
                raise RuntimeError("diagnosis interrupted")
            return diagnose_run(**kwargs)

        with patch.object(SkimSearchAdapter, "start", flaky_start), \
                patch.object(Evaluator, "evaluate", flaky_evaluation), \
                patch.object(RagasMetrics, "calculate", return_value=dict.fromkeys(METRIC_NAMES, 1)) as score, \
                patch("app.modules.orchestrator.orchestrator.diagnose_run", side_effect=flaky_diagnose) as diagnostic, \
                self.assertLogs("app.modules.orchestrator", "WARNING"):
            result, = self.run_local()
        self.assertEqual(len(processes), 2)
        self.assertTrue(all(proc.poll() is not None for proc in processes))
        self.assertEqual(attempts, [result.runner_results_path.read_bytes()] * 2)
        self.assertEqual(score.call_count, 1)
        self.assertEqual(diagnostic.call_count, 3)

    def test_failure_waits_for_other_live_worker_and_releases_processes(self):
        self.prepare("failing", "active")
        active = threading.Event()
        failed = threading.Event()
        lock = threading.Lock()
        processes = {}
        ask = SkimSearchAdapter.ask

        def guarded_ask(adapter, question):
            with lock:
                processes[question] = adapter.process
            if question == "active":
                active.set()
                if not failed.wait(5):
                    raise RuntimeError("other batch did not fail")
            return ask(adapter, question)

        def evaluate(*, evaluation_dataset, **kwargs):
            if evaluation_dataset[0]["question"] == "failing":
                self.assertTrue(active.wait(5))
                failed.set()
                raise NotImplementedError("permanent failure")
            return original(evaluation_dataset=evaluation_dataset, **kwargs)

        original = self.orch._evaluate
        with patch.object(SkimSearchAdapter, "ask", guarded_ask), \
                patch.object(self.orch, "_evaluate", evaluate), \
                patch.object(RagasMetrics, "calculate", return_value=dict.fromkeys(METRIC_NAMES, 1)), \
                self.assertRaisesRegex(RuntimeError, "batch_001/evaluator.*permanent failure"):
            self.run_local()
        self.assertEqual(set(processes), {"failing", "active"})
        self.assertTrue(all(proc.poll() is not None for proc in processes.values()))
        path = self.output / "batches/batch_002/evaluator/results.jsonl"
        self.assertEqual(read_rows(path)[0]["status"], "ok")
        self.assertFalse((self.output / "evaluator/summary.json").exists())

    def test_exhausted_retries_close_clients_and_keep_runner_artifacts(self):
        self.prepare("one")
        clients = []

        def client(**kwargs):
            clients.append(OpenAI(**kwargs))
            return clients[-1]

        with patch("app.modules.evaluator.ragas_llm.OpenAI", client), \
                patch.object(Evaluator, "evaluate", side_effect=RuntimeError("failed")), \
                patch.object(self.orch, "_run_agent", wraps=self.orch._run_agent) as runner, \
                patch("app.modules.orchestrator.orchestrator.diagnose_run") as diagnostic, \
                self.assertLogs("app.modules.orchestrator", "WARNING"), \
                self.assertRaisesRegex(RuntimeError, "batch_001/evaluator"):
            self.run_local()
        self.assertEqual(runner.call_count, 1)
        diagnostic.assert_not_called()
        self.assertEqual(len(clients), 3)
        self.assertTrue(all(c.is_closed() for c in clients))
        self.assertTrue((self.output / "batches/batch_001/runner/results.jsonl").exists())
        self.assertFalse((self.output / "evaluator/summary.json").exists())
