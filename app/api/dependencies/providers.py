"""Dependencies for deployment metadata and database health."""

import os
from pathlib import Path

from fastapi import Request

from app.modules.runner.questions import load_questions

DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[3] / "data" / "2wiki"


def load_question_count() -> int | None:
    """Count questions in the deployed 2Wiki profile when its files are present."""
    data_root = Path(os.environ.get("DATA_ROOT") or DEFAULT_DATA_ROOT)
    try:
        if not (data_root / "selected_documents.jsonl").is_file():
            return None
        questions = load_questions(data_root / "selected_questions_expanded.jsonl")
    except (OSError, ValueError):
        return None

    ids: set[str] = set()
    for row in questions:
        raw_id = row.get("id")
        reference = row.get("reference_answer")
        if raw_id is None or not isinstance(reference, str) or not reference.strip():
            return None
        question_id = str(raw_id).strip()
        if not question_id or question_id in ids:
            return None
        ids.add(question_id)
    return len(ids) or None


def get_available_questions(request: Request) -> int | None:
    return getattr(request.app.state, "available_questions", None)


def check_database_health() -> bool:
    """Report unavailability until a bounded database probe is connected."""
    return False
