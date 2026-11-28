from __future__ import annotations

from pathlib import Path

from app.llm import LLMService
from app.orchestrator.models import ExperimentConfig, ExperimentState
from app.orchestrator.orchestrator import Orchestrator


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OPTIMIZATION_CONFIG_PATH = PROJECT_ROOT / "data" / "optimization_config.json"


def run_pipeline(llm_service: LLMService) -> ExperimentState:
    if not OPTIMIZATION_CONFIG_PATH.is_file():
        raise FileNotFoundError(
            "Не найден data/optimization_config.json. "
        )

    config = ExperimentConfig.from_json(
        OPTIMIZATION_CONFIG_PATH,
        project_root=PROJECT_ROOT,
    )
    orchestrator = Orchestrator(
        config=config,
        llm_service=llm_service,
        project_root=PROJECT_ROOT,
    )
    return orchestrator.run()
