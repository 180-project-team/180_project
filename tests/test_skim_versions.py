"""Verify that two isolated Skim processes share inputs and read their own prompts."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent

from app.common.llm import LLMService
from app.modules.orchestrator.models import ExperimentConfig
from app.modules.orchestrator.orchestrator import Orchestrator
from app.modules.orchestrator.storage import FULL_ANSWER_RULE, SKIM_PROMPT, copy_agent


class SkimVersionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.source = self.root / "source"
        prompt = self.source / SKIM_PROMPT
        prompt.parent.mkdir(parents=True)
        prompt.write_text(
            "# Answer\nUse <answer>...</answer>. Put only the short answer span inside the tags "
            "(the entity, number or date), not a sentence and not an explanation.\n{{tool_manuals}}\n",
            encoding="utf-8",
        )
        (self.source / "agent_search" / "__init__.py").write_text(dedent("""\
            from pathlib import Path

            def as_units(docs):
                return docs

            class Agent:
                def __init__(self, path):
                    self.path = path

                def index(self, units):
                    assert units == [{"id": "doc", "text": "original"}]
                    self.path.mkdir(exist_ok=True, parents=True)

                def search(self, question, k):
                    assert question == "Where?"
                    prompt = Path(__file__).parent / "tasks" / "research" / "prompt.md"
                    self.last_trajectory_meta = {
                        "final_answer": prompt.read_text(encoding="utf-8"),
                        "trajectory": [{"action": "fetch_s", "observation": "original"}],
                        "stopped": "answer",
                    }
                    return ["doc"]

            def build_agent(strategy, **options):
                assert strategy == "sieve_bm25" and options["model"] == "local"
                assert options["api_base"] == "http://localhost:9876/v1"
                return Agent(Path(options["index_root"]))
        """), encoding="utf-8")
        self.corpus = self.root / "docs.jsonl"
        self.corpus.write_text('{"id":"doc","text":"original","source_roles":["gold_support"]}\n', encoding="utf-8")
        self.questions = self.root / "questions.jsonl"
        self.questions.write_text(
            '{"id":"abc","question":"Where?","reference_answer":"Secret"}\n'
            '{"id":"def","question":"When?","reference_answer":"Later"}\n',
            encoding="utf-8",
        )
        self.config = ExperimentConfig(
            agent_path=self.source, evaluation_dataset_path=self.questions,
            corpus_path=self.corpus, final_agent_dir=self.root / "out",
            optimizer_type="prompt", stopping_mode="max_iterations", max_iterations=1,
            target_metric="fact_recall", sample_size=1,
        )

    def test_versions_share_the_snapshot_and_use_separate_prompts(self):
        work = self.root / "experiment"
        orchestrator = Orchestrator(
            config=self.config, project_root=self.root, work_dir=work,
            llm_service=LLMService(model="local", base_url="http://localhost:9876/v1"),
        )
        orchestrator._prepare_experiment()
        baseline = orchestrator.state.baseline.agent_path
        candidate = copy_agent(baseline, work / "iteration_001" / "agent")
        prompt = candidate / SKIM_PROMPT
        prompt.write_text("Check all clues.\n" + prompt.read_text(encoding="utf-8"), encoding="utf-8")
        self.corpus.unlink()
        self.questions.unlink()
        for version in (baseline, candidate):
            output = orchestrator._run_agent(agent_path=version, output_dir=version.parent / "runner")
            row = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(row["status"], "ok", row)
            self.assertEqual(row["id"], "abc")
            self.assertNotIn("reference_answer", row)
            self.assertEqual(row["answer"], (version / SKIM_PROMPT).read_text(encoding="utf-8"))
            self.assertIn(FULL_ANSWER_RULE, row["answer"])
            self.assertIn("{{tool_manuals}}", row["answer"])
            self.assertEqual(row["ranking"], ["doc"])
            self.assertTrue(orchestrator.index_dir.is_dir())
        self.assertNotIn(FULL_ANSWER_RULE, (self.source / SKIM_PROMPT).read_text(encoding="utf-8"))

    def test_config_preserves_the_virtual_environment_interpreter(self):
        python = self.root.resolve() / "python"
        python.symlink_to(sys.executable)
        config = json.loads((Path(__file__).parents[1] / "data/optimization_config_example.json").read_text())
        config["skim_python"] = "python"
        path = self.root / "config.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        self.assertEqual(ExperimentConfig.from_json(path, self.root).skim_python, python)
