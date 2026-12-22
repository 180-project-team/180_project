"""Launch SkimSearchAgent in its own Python environment."""

from __future__ import annotations

import os
import sys
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any

from app.modules.runner.adapters.subprocess import SubprocessJSONLAdapter


class SkimSearchAdapter(SubprocessJSONLAdapter):
    """Run one Skim worker and reuse its corpus index for the whole batch."""

    def __init__(
        self,
        corpus_path: str | Path,
        *,
        index_dir: str | Path,
        agent_path: str | Path | None = None,
        python: str | Path = sys.executable,
        strategy: str = "sieve_bm25",
        model: str | None = None,
        api_base: str = "http://127.0.0.1:8000/v1",
        api_key: str | None = None,
        max_steps: int = 50,
        startup_timeout: float = 180.0,
        question_timeout: float = 300.0,
        shutdown_timeout: float = 5.0,
        startup_lock: AbstractContextManager | None = None,
    ) -> None:
        if max_steps < 1:
            raise ValueError("Skim max_steps must be positive")
        self._startup_lock = startup_lock if startup_lock is not None else nullcontext()

        executable = os.fspath(python)
        if os.path.dirname(executable):
            executable = os.path.abspath(executable)
        command = [
            executable, "-B", "-u", "-m", "app.modules.runner.adapters._skim_worker",
            "--corpus", str(Path(corpus_path).resolve()),
            "--index-dir", str(Path(index_dir).resolve()),
            "--strategy", strategy,
            "--api-base", api_base,
            "--max-steps", str(max_steps),
        ]
        if agent_path is not None:
            command.extend(["--agent-path", str(Path(agent_path).resolve())])
        if model is not None:
            command.extend(["--model", model])

        super().__init__(
            command,
            cwd=Path(__file__).resolve().parents[4],
            env={"OPENAI_API_KEY": api_key} if api_key is not None else None,
            startup_timeout=startup_timeout,
            question_timeout=question_timeout,
            shutdown_timeout=shutdown_timeout,
        )

    def start(self) -> None:
        # Both initial startup and timeout recovery must wait for Lucene's
        # writer to finish. The worker sends ready only after agent.index().
        with self._startup_lock:
            super().start()

    def stop(self) -> None:
        super().stop()
        self._broken = False

    def ask(self, question: str) -> dict[str, Any]:
        # A late reply after a timeout belongs to the old worker.
        if self._broken or (self.process is not None and self.process.poll() is not None):
            self.stop()
            try:
                self.start()
            except Exception:
                # Startup cleanup removed the process. Retry on the next question only.
                self._broken = True
                raise
        return super().ask(question)
