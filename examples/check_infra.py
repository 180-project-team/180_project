"""Check the database, volume permissions and real Skim search without an LLM."""

import json
import os
import subprocess
from pathlib import Path
from tempfile import mkdtemp

from app.modules.runner import AgentRunner, SkimSearchAdapter


def main() -> None:
    if os.getuid() == 0:
        raise SystemExit("The app must run as a non-root user")

    subprocess.run(
        ["psql", "-X", "-w", "-v", "ON_ERROR_STOP=1", "-c", "SELECT 1"],
        env={**os.environ, "PGCONNECT_TIMEOUT": "5"},
        check=True,
        stdout=subprocess.DEVNULL,
    )
    work = Path(mkdtemp(prefix="check-", dir=os.environ["ARTIFACT_ROOT"]))
    corpus = work / "corpus.jsonl"
    document = {
        "id": "python",
        "title": "Python",
        "text": "Python was created by Guido van Rossum.",
    }
    corpus.write_text(json.dumps(document) + "\n", encoding="utf-8")
    results = work / "results.jsonl"

    def adapter(_: Path) -> SkimSearchAdapter:
        return SkimSearchAdapter(
            corpus,
            agent_path=os.environ["AGENT_ROOT"],
            python=os.environ["SKIM_PYTHON"],
            index_dir=Path(os.environ["INDEX_ROOT"]) / "check",
        )

    runner = AgentRunner(adapter)
    questions = [{"id": "1", "question": "Who created Python?"}]
    (row,) = runner.run(questions, work, results_path=results, continue_on_error=False)
    if (
        row["status"] != "ok"
        or row.get("ranking") != ["python"]
        or not row.get("trajectory")
    ):
        raise RuntimeError("Skim did not retrieve the test document")
    if json.loads(results.read_text(encoding="utf-8")) != row:
        raise RuntimeError("Saved Runner output does not match the result")

    print(f"OK uid={os.getuid()} PostgreSQL, Skim/Lucene, results={results}")


if __name__ == "__main__":
    main()
