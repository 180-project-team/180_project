"""Load the deployment profile for the existing optimization pipeline."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from app.modules.experiments.entities import ExperimentUnavailable, SkimProfile
from app.modules.runner.questions import load_questions

if TYPE_CHECKING:
    from app.modules.orchestrator.entities import ExperimentConfig

PROJECT_ROOT = Path(__file__).resolve().parents[3]
QUESTIONS_FILE = "selected_questions_expanded.jsonl"
CORPUS_FILE = "selected_documents.jsonl"


def get_data_root() -> Path:
    return Path(
        os.environ.get("DATA_ROOT") or PROJECT_ROOT / "data" / "2wiki"
    ).resolve()


def get_artifact_root() -> Path:
    try:
        return Path(
            os.environ.get("ARTIFACT_ROOT") or PROJECT_ROOT / "runs" / "experiments"
        ).resolve()
    except (OSError, ValueError, RuntimeError) as exc:
        raise ExperimentUnavailable from exc


def get_skim_python() -> Path:
    """Return the trusted interpreter path without resolving venv symlinks."""
    setting = os.environ.get("SKIM_PYTHON", "").strip()
    if not setting:
        raise ExperimentUnavailable
    python = Path(setting).absolute()
    try:
        if not python.is_file():
            raise ExperimentUnavailable
    except OSError as exc:
        raise ExperimentUnavailable from exc
    return python


def forward_endpoint(base_url: str) -> str | None:
    """Return a model endpoint that is safe to persist without credentials."""
    try:
        parts = urlsplit(base_url)
    except ValueError:
        return None
    if (
        parts.scheme not in ("http", "https")
        or not parts.hostname
        or parts.username is not None
        or parts.query
        or parts.fragment
    ):
        return None
    return base_url.rstrip("/")


def load_model_endpoint() -> tuple[str, str, str]:
    """Validate the effective Skim endpoint and return model, base URL and key."""
    model = os.environ.get("LLM_MODEL", "").strip()
    endpoint = forward_endpoint(os.environ.get("LLM_BASE_URL", "").strip())
    if not model or endpoint is None:
        raise ExperimentUnavailable

    api_key = os.environ.get("LLM_API_KEY") or "EMPTY"
    # Skim 4794575 checks these prefixes before its OpenAI-compatible backend.
    # OpenRouter model IDs are provider-qualified and use the explicit endpoint.
    model_name = model.lower()
    if model_name.startswith(("gpt-", "o1", "o3", "o4", "chatgpt")):
        if endpoint != "https://api.openai.com/v1":
            raise ExperimentUnavailable
    elif model_name.startswith("gemini"):
        if (
            endpoint != "https://generativelanguage.googleapis.com/v1beta/openai"
            or os.environ.get("GEMINI_API_KEY") != api_key
        ):
            raise ExperimentUnavailable
    return model, endpoint, api_key


def load_question_count(data_root: Path) -> int | None:
    """Count questions in the deployed 2Wiki profile when its files are present."""
    try:
        with (data_root / CORPUS_FILE).open("rb") as corpus:
            if not corpus.read(1):
                return None
        questions = load_questions(data_root / QUESTIONS_FILE)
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


@dataclass(frozen=True)
class ExperimentRuntime:
    config: ExperimentConfig
    artifact_root: Path
    model: str
    base_url: str
    api_key: str = field(repr=False)
    request_timeout: float
    skim_revision: str | None

    def skim_profile(self) -> SkimProfile:
        return SkimProfile(
            model=self.model,
            api_base=self.base_url,
            max_steps=self.config.max_steps,
            question_timeout=self.config.question_timeout,
            skim_revision=self.skim_revision,
        )


def load_runtime(data_root: Path) -> ExperimentRuntime:
    from app.modules.orchestrator.entities import ExperimentConfig

    model, base_url, api_key = load_model_endpoint()
    try:
        agent = Path(os.environ["AGENT_ROOT"]).resolve(strict=True)
        skim_python = get_skim_python()
        artifact_root = get_artifact_root()
        request_timeout = float(os.environ.get("LLM_TIMEOUT_SECONDS", "180"))
        if (
            not (agent / "agent_search" / "__init__.py").is_file()
            or artifact_root.is_relative_to(agent)
            or not math.isfinite(request_timeout)
            or request_timeout <= 0
        ):
            raise ExperimentUnavailable

        # The existing experiment.json serializer requires paths on the same drive on Windows.
        for path in (artifact_root, data_root, agent, skim_python):
            os.path.relpath(path, PROJECT_ROOT)
        artifact_root.mkdir(parents=True, exist_ok=True)
        base_config = ExperimentConfig.from_json(
            PROJECT_ROOT / "data" / "optimization_config_example.json", PROJECT_ROOT
        )
        config = replace(
            base_config,
            agent_path=agent,
            skim_python=skim_python,
            corpus_path=data_root / CORPUS_FILE,
            evaluation_dataset_path=data_root / QUESTIONS_FILE,
            index_dir=None,
        )
    except (KeyError, OSError, ValueError) as exc:
        raise ExperimentUnavailable from exc

    return ExperimentRuntime(
        config=config,
        artifact_root=artifact_root,
        model=model,
        base_url=base_url,
        api_key=api_key,
        request_timeout=request_timeout,
        skim_revision=os.environ.get("SKIM_REVISION") or None,
    )
