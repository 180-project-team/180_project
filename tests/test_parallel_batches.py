"""Offline checks for batch configuration and the frozen sample."""

import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from app.modules.orchestrator.batching import split_batches
from app.modules.orchestrator.models import ExperimentConfig
from app.modules.orchestrator.orchestrator import Orchestrator
from app.modules.orchestrator.storage import FULL_ANSWER_RULE, SKIM_PROMPT
from examples import run_pipeline as cli


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(cli, "logging"))
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.path = self.root / "config.json"
        example = cli.PROJECT_ROOT / "data/optimization_config_example.json"
        self.data = json.loads(example.read_text(encoding="utf-8"))
        self.data.update(agent_path=str(self.root / "agent"), skim_python=None)
        prompt = self.root / "agent" / SKIM_PROMPT
        prompt.parent.mkdir(parents=True)
        prompt.write_text(FULL_ANSWER_RULE, encoding="utf-8")
        (self.root / "agent/agent_search/__init__.py").touch()

    def load(self, **changes):
        self.path.write_text(json.dumps({**self.data, **changes}), encoding="utf-8")
        return ExperimentConfig.from_json(self.path, self.root)

    def test_example_and_legacy_defaults(self):
        example = self.load()
        self.assertIsNone(example.batch_size)
        self.assertEqual(example.max_workers, 1)
        del self.data["batch_size"], self.data["max_workers"]
        self.assertEqual(self.load(), example)
        self.assertEqual(self.load(batch_size=3), replace(example, batch_size=3))
        self.assertEqual(self.load(max_workers=8), replace(example, max_workers=8))

    def test_invalid_config(self):
        for name in ("batch_size", "max_workers"):
            for value in (0, -1, 1.0, 1.5, True, False, "2"):
                with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                    self.load(**{name: value})
        with self.assertRaisesRegex(ValueError, "max_workers"):
            self.load(max_workers=None)

    def test_split_preserves_rows_and_order(self):
        for count, size, lengths in (
            (100, 10, [10] * 10), (23, 10, [10, 10, 3]), (3, 1, [1, 1, 1]),
            (3, 8, [3]), (3, None, [3]), (0, None, []),
        ):
            with self.subTest(count=count, size=size):
                rows = [{"id": f"q{count-i}", "question": str(i), "reference_answer": "A"}
                        for i in range(count)]
                original = deepcopy(rows)
                batches = split_batches(rows, size)
                self.assertEqual([len(batch) for batch in batches], lengths)
                self.assertEqual([row for batch in batches for row in batch], original)
                if batches:
                    batches[0].clear()
                self.assertEqual(rows, original)

    def test_invalid_split_size(self):
        for value in (0, -1, True, False, 2.5, "1"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                split_batches([{"id": "q"}], value)

    def test_sample_before_split_and_saved_config(self):
        rows = [{"id": str(i), "question": f"Q{i}", "reference_answer": "A"} for i in range(7)]
        (self.root / "questions.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        (self.root / "corpus.jsonl").write_text('{"id":"d","text":"A"}', encoding="utf-8")
        for size, workers, lengths in ((None, 1, [5]), (2, 1, [2, 2, 1]), (2, 2, [2, 2, 1]),
                                       (2, 9, [2, 2, 1]), (10, 3, [5])):
            with self.subTest(size=size, workers=workers):
                config = self.load(evaluation_dataset_path="questions.jsonl", corpus_path="corpus.jsonl",
                                   sample_size=5, batch_size=size, max_workers=workers)
                orch = Orchestrator(config=config, project_root=self.root, llm_service=None,
                                    work_dir=f"experiment_{size}_{workers}")
                orch._prepare_experiment()
                self.assertEqual([len(batch) for batch in orch._batches], lengths)
                self.assertEqual([row for batch in orch._batches for row in batch], rows[:5])
                saved = json.loads(orch.experiment_path.read_text(encoding="utf-8"))["config"]
                self.assertEqual(saved["batch_size"], size)
                self.assertEqual(saved["max_workers"], workers)

    def test_cli_overrides_only_explicit_options(self):
        self.load(batch_size=4, max_workers=3)
        args = ["pipeline", "--config", str(self.path), "--from-baseline", str(self.root / "old")]
        (self.root / "old/baseline").mkdir(parents=True)
        (self.root / "old/baseline/agent").symlink_to(self.root / "agent", target_is_directory=True)
        for options, expected in (([], (4, 3)), (["--batch-size", "2"], (2, 3)),
                                  (["--max-workers", "1"], (4, 1)),
                                  (["--batch-size", "7", "--max-workers", "5"], (7, 5))):
            with self.subTest(options=options), patch("sys.argv", args + options), \
                    patch.object(cli, "LLMService"), patch.object(cli, "run_pipeline") as run, \
                    redirect_stdout(StringIO()):
                cli.main()
                config = run.call_args.kwargs["config"]
                self.assertEqual((config.batch_size, config.max_workers), expected)

    def test_invalid_cli_before_service_start(self):
        self.load()
        for option in ("--batch-size", "--max-workers"):
            for value in ("0", "-2", "1.5"):
                args = ["pipeline", "archive.zip", "--config", str(self.path), option, value]
                with self.subTest(option=option, value=value), patch("sys.argv", args), \
                        patch.object(cli, "LLMService") as service, redirect_stderr(StringIO()) as error:
                    with self.assertRaises(SystemExit) as exc:
                        cli.main()
                    self.assertEqual(exc.exception.code, 2)
                    self.assertIn(option[2:].replace("-", "_"), error.getvalue().replace("-", "_"))
                    service.assert_not_called()
