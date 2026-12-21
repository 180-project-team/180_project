from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from app.common.llm import LLMService
from app.modules.orchestrator.entities import ExperimentConfig, ExperimentState
from app.modules.orchestrator.service import Orchestrator


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OPTIMIZATION_CONFIG_PATH = PROJECT_ROOT / "data" / "optimization_config.json"


def run_pipeline(
    llm_service: LLMService,
    *,
    config: ExperimentConfig | None = None,
    work_dir: str | Path | None = None,
    reuse_baseline: Path | None = None,
    on_checkpoint: Callable[[ExperimentState], None] | None = None,
) -> ExperimentState:
    if config is None:
        config = ExperimentConfig.from_json(
            OPTIMIZATION_CONFIG_PATH,
            project_root=PROJECT_ROOT,
        )
    orchestrator = Orchestrator(
        config=config,
        llm_service=llm_service,
        project_root=PROJECT_ROOT,
        work_dir=work_dir,
        on_checkpoint=on_checkpoint,
    )
    return orchestrator.run(reuse_baseline=reuse_baseline)
