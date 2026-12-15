"""Resumable per-metric progress for a single frozen Runner report."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


class EvaluationProgress:
    def __init__(self, path: Path, runner: Path, dataset: dict, model: str, base_url: str):
        self.path = path
        # Bump the schema key if the scoring prompts or metric definitions change.
        identity = json.dumps(["v1", model, base_url, dataset], sort_keys=True).encode()
        digest = hashlib.sha256(identity)
        with runner.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        self.key = digest.hexdigest()
        self.rows = {}
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved["key"] == self.key:
                self.rows = saved["rows"]

    def scores(self, question_id: str) -> dict[str, float]:
        return {
            name: score for name, score in self.rows.get(question_id, {}).items()
            if type(score) in (float, int) and 0 <= score <= 1
        }

    def save(self, question_id: str, values: dict) -> None:
        self.rows[question_id] = dict(values)
        self._write()

    def save_all(self, rows: dict[str, dict]) -> None:
        """Publish scores for a complete frozen input in a single write."""
        self.rows = {key: dict(values) for key, values in rows.items()}
        self._write()

    def _write(self) -> None:
        data = json.dumps({"key": self.key, "rows": self.rows}, allow_nan=False, indent=2)
        with NamedTemporaryFile(dir=self.path.parent, delete=False, mode="w", encoding="utf-8") as file:
            file.write(data + "\n")
        Path(file.name).replace(self.path)
