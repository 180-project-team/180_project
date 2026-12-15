"""Offline checks for the Skim prompt, patch and orchestration contracts."""

import json
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent
from unittest.mock import patch

from app.common.llm import LLMService
from app.modules.orchestrator.models import ExperimentConfig
from app.modules.optimization_pipeline import run_pipeline
from app.modules.orchestrator.storage import FULL_ANSWER_RULE, SKIM_PROMPT, apply_patch, build_agent_code
from app.modules.optimizer import PromptOptimizer, SourcePromptPatch


BEFORE = "- Check each clue."
AFTER = "- Verify each clue in the retrieved text and include all intermediate facts."
PROMPT = f"""Research locally.
# How to work
{BEFORE}
- Budget: {{{{step_budget}}}} calls.

# Tools
{{{{tools}}}} {{{{tool_names}}}} {{{{tool_rules}}}}
# Answer
<answer>...</answer> {FULL_ANSWER_RULE}

{{{{tool_manuals}}}}
"""


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.source = self.root / "source"
        path = self.source / SKIM_PROMPT
        path.parent.mkdir(parents=True)
        path.write_text(PROMPT, encoding="utf-8")
        (self.source / "agent_search/__init__.py").write_text(dedent("""\
            from pathlib import Path

            def as_units(docs):
                return docs

            class Agent:
                def index(self, units):
                    assert units == [{"id": "d", "text": "Evidence"}]

                def search(self, question, k):
                    assert question == "Who?"
                    path = Path(__file__).parent / "tasks/research/prompt.md"
                    changed = "Verify each clue" in path.read_text(encoding="utf-8")
                    self.last_trajectory_meta = {
                        "final_answer": "Full" if changed else "Short",
                        "trajectory": [{"action": "fetch_s", "observation": "Evidence"}],
                        "stopped": "answer",
                    }
                    return ["d"]

            def build_agent(*args, **kwargs):
                return Agent()
        """), encoding="utf-8")
        self.config = ExperimentConfig(
            agent_path=self.source, evaluation_dataset_path=self.root / "questions.jsonl",
            corpus_path=self.root / "docs.jsonl", final_agent_dir=self.root / "unused",
            optimizer_type="prompt", stopping_mode="max_iterations", max_iterations=1,
            target_metric="fact_recall",
        )
        self.config.evaluation_dataset_path.write_text(
            '{"id":"q","question":"Who?","reference_answer":"Hidden reference"}\n', encoding="utf-8",
        )
        self.config.corpus_path.write_text('{"id":"d","text":"Evidence"}\n', encoding="utf-8")
        self.llm = LLMService(model="offline")
        self.before_score, self.after_score = 0.4, 1
        self.proposal = AFTER
        self.calls = 0
        self.enterContext(patch.object(self.llm, "chat", self.chat))
        self.judge = self.enterContext(patch("app.modules.evaluator.metrics.RagasMetrics.calculate", side_effect=self.score))

    def chat(self, messages, **options):
        payload = json.loads(messages[1]["content"])
        if "rules" not in payload:
            return '{"failure_type":"INCOMPLETE_ANSWER"}'
        self.calls += 1
        self.assertEqual(payload["rules"], [BEFORE])
        self.assertNotIn("Hidden reference", str(payload))
        if self.proposal is None:
            raise RuntimeError("offline model error")
        return json.dumps({
            **payload["hypotheses"][0], "rule_index": 0, "after": self.proposal,
            "rationale": "Link facts from multiple sources.",
        })

    def score(self, *, answer, **kwargs):
        self.assertEqual(kwargs["reference_answer"], "Hidden reference")
        self.assertIn(answer, ("Short", "Full"))
        return {
            "fact_recall": self.before_score if answer == "Short" else self.after_score,
            "fact_precision": 1, "faithfulness": 1, "retrieval_fact_recall": 1,
        }

    def run_experiment(self, name="run"):
        return run_pipeline(self.llm, config=self.config, work_dir=self.root / name)

    def test_patch_inside_git_checkout_and_independent_runs(self):
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        first = self.run_experiment()
        iteration, = first.iterations
        self.assertTrue(iteration.accepted)
        self.assertEqual(iteration.optimizer_status, "proposed")
        self.assertIn(f"+++ b/{SKIM_PROMPT.as_posix()}", iteration.patch_path.read_text())
        self.assertEqual(first.stop_reason, "max_iterations")
        self.assertEqual((first.final.final_agent_dir / SKIM_PROMPT).read_text(), PROMPT.replace(BEFORE, AFTER))
        self.assertEqual((first.baseline.agent_path / SKIM_PROMPT).read_text(), PROMPT)
        self.assertEqual((self.source / SKIM_PROMPT).read_text(), PROMPT)
        self.after_score = 0.1
        second = self.run_experiment("other")
        self.assertNotEqual(first.run_id, second.run_id)
        self.assertFalse(second.iterations[0].accepted)
        self.assertEqual((second.final.final_agent_dir / SKIM_PROMPT).read_text(), PROMPT)
        self.assertIn(AFTER, (first.final.final_agent_dir / SKIM_PROMPT).read_text())

    def test_no_prompt_hypothesis_exports_baseline_without_calling_optimizer_model(self):
        self.before_score = 1
        state = self.run_experiment()
        self.assertEqual(state.stop_reason, "no_candidate")
        self.assertEqual(self.calls, 0)
        self.assertEqual(state.iterations[0].optimizer_status, "skipped")
        self.assertIsNone(state.iterations[0].agent_path)
        self.assertEqual(self.judge.call_count, 1)
        self.assertEqual((state.final.final_agent_dir / SKIM_PROMPT).read_text(), PROMPT)

    def test_invalid_proposal_does_not_run_candidate(self):
        self.proposal = "- Rewrite {{tools}}"
        state = self.run_experiment()
        self.assertEqual(state.stop_reason, "rejected_proposal")
        self.assertEqual(state.iterations[0].optimizer_status, "rejected")
        self.assertEqual(self.judge.call_count, 1)
        self.assertEqual(state.final.target_metric_value, self.before_score)

    def test_optimizer_failure_is_retried_and_not_exported(self):
        self.proposal = None
        with self.assertLogs("app.modules.orchestrator", "WARNING"), self.assertRaisesRegex(RuntimeError, "offline model"):
            self.run_experiment()
        self.assertEqual(self.calls, 3)
        self.check_failure("optimizer_error")

    def check_failure(self, reason):
        saved = json.loads((self.root / "run/experiment.json").read_text())
        self.assertEqual(saved["status"], "failed")
        self.assertEqual(saved["stop_reason"], reason)
        self.assertEqual(saved["iterations"][0]["status"], "failed")
        self.assertTrue(saved["iterations"][0]["optimizer_result_path"])
        self.assertFalse((self.root / "run/final_agent").exists())
        self.assertTrue((self.root / "run/baseline/evaluator/results.jsonl").is_file())

    def test_retry_uses_clean_copy(self):
        versions = []

        def flaky_apply(version, path):
            versions.append(version)
            self.assertEqual((version / SKIM_PROMPT).read_text(), PROMPT)
            apply_patch(version, path)
            if len(versions) == 1:
                raise RuntimeError("interrupted")

        with patch("app.modules.orchestrator.orchestrator.apply_patch", flaky_apply), self.assertLogs("app.modules.orchestrator"):
            state = self.run_experiment()
        self.assertEqual(len(set(versions)), 2)
        self.assertTrue(state.iterations[0].accepted)
        self.assertEqual(self.calls, 1)

    def test_silent_patch_skip_fails_without_export(self):
        with patch("app.modules.orchestrator.orchestrator.apply_patch") as apply, self.assertLogs("app.modules.orchestrator"):
            with self.assertRaisesRegex(RuntimeError, "не совпадает"):
                self.run_experiment()
        self.assertEqual(apply.call_count, 3)
        self.assertFalse((self.root / "run/iteration_001/agent").exists())
        self.check_failure("patch_error")

    def test_only_plain_guidance_is_editable(self):
        snapshot = build_agent_code(self.source)
        for before, after in (
            (BEFORE, "- Change\n# Tools"), (BEFORE, "- Use <tool_call>"),
            (BEFORE, "- Remove {{tools}}"), ("- Budget: {{step_budget}} calls.", AFTER),
            ("<answer>...</answer> " + FULL_ANSWER_RULE, AFTER), ("# Tools", AFTER),
        ):
            with self.subTest(before=before, after=after), self.assertRaises(ValueError):
                SourcePromptPatch.create(snapshot, before=before, after=after, report_index=0,
                                         hypothesis_id="h", evidence_refs=[], rationale="Advice")

    def test_stale_patch_is_removed_after_rejection(self):
        result = self.run_experiment().iterations[0]
        self.assertTrue(result.patch_path.is_file())
        self.proposal = BEFORE
        repeated = PromptOptimizer(self.llm).optimize(
            result.diagnostics_results_path, result.patch_path.parent, build_agent_code(self.source),
        )
        self.assertEqual(repeated.status, "rejected")
        self.assertIsNone(repeated.patch_path)
        self.assertFalse(result.patch_path.exists())

    def test_repeat_from_saved_baseline_runs_only_the_candidate(self):
        self.before_score = 1
        self.run_experiment()
        source = self.root / "run"
        state_file = source / "experiment.json"
        # Older pilot runs have no model field or progress file.
        old = json.loads(state_file.read_text())
        old.pop("model")
        old["status"] = "running"
        old["current_stage"] = "baseline_evaluator"
        state_file.write_text(json.dumps(old))
        before = state_file.read_bytes()
        self.llm.model = "qwen3:8b"
        self.before_score = 0.4
        self.config.evaluation_dataset_path.unlink()
        self.config.corpus_path.unlink()
        (self.source / SKIM_PROMPT).unlink()
        index = source / "skim_indexes"
        index.mkdir()
        (index / "marker").write_text("frozen")
        from app.modules.orchestrator.orchestrator import Orchestrator
        original = Orchestrator._run_agent
        with patch.object(Orchestrator, "_run_agent", autospec=True, side_effect=original) as run:
            replay = run_pipeline(
                self.llm, config=self.config, work_dir=self.root / "new", reuse_baseline=source,
            )
        self.assertEqual(run.call_count, 1)
        self.assertEqual(run.call_args.kwargs["agent_path"], replay.iterations[0].agent_path)
        self.assertTrue(replay.iterations[0].accepted)
        self.assertEqual((self.root / "new/skim_indexes/marker").read_text(), "frozen")
        self.assertEqual(state_file.read_bytes(), before)
        self.assertEqual(replay.baseline.runner_results_path.read_bytes(),
                         (source / "baseline/runner/results.jsonl").read_bytes())
