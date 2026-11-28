from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ExperimentConfig:
    agent_path: Path
    evaluation_dataset_path: Path
    final_agent_dir: Path
    optimizer_type: str
    stopping_mode: str
    target_metric: str
    max_iterations: int | None = None
    improvement_threshold: float | None = None

    @classmethod
    def from_json(
        cls,
        path: str | Path,
        project_root: str | Path,
    ) -> "ExperimentConfig":
        config_path = Path(path)
        with config_path.open(encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, dict):
            raise ValueError("Файл конфигурации должен содержать JSON-объект")

        root = Path(project_root).resolve()

        def required_text(name: str) -> str:
            value = data.get(name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"В файле конфигурации не заполнено поле {name}")
            return value.strip()

        def resolve_path(value: str) -> Path:
            path_value = Path(value).expanduser()
            if not path_value.is_absolute():
                path_value = root / path_value
            return path_value.resolve()

        stopping_mode = required_text("stopping_mode")
        max_iterations = data.get("max_iterations")
        improvement_threshold = data.get("improvement_threshold")

        if stopping_mode == "max_iterations":
            if type(max_iterations) is not int or not 1 <= max_iterations <= 5:
                raise ValueError("Для max_iterations нужно задать целое число от 1 до 5")
        elif stopping_mode == "auto":
            if not isinstance(improvement_threshold, (int, float)) or isinstance(
                improvement_threshold,
                bool,
            ):
                raise ValueError("Для auto нужно задать improvement_threshold")
            improvement_threshold = float(improvement_threshold)
            if improvement_threshold <= 0:
                raise ValueError("improvement_threshold должен быть больше нуля")
        else:
            raise ValueError(f"Неизвестный stopping_mode: {stopping_mode}")

        return cls(
            agent_path=resolve_path(required_text("agent_path")),
            evaluation_dataset_path=resolve_path(
                required_text("evaluation_dataset_path")
            ),
            final_agent_dir=resolve_path(required_text("final_agent_dir")),
            optimizer_type=required_text("optimizer_type"),
            stopping_mode=stopping_mode,
            target_metric=required_text("target_metric"),
            max_iterations=max_iterations,
            improvement_threshold=improvement_threshold,
        )


@dataclass
class BaselineState:
    agent_path: Path
    runner_results_path: Path | None = None
    evaluation_results_path: Path | None = None
    evaluation_summary_path: Path | None = None
    target_metric_value: float | None = None


@dataclass
class IterationState:
    iteration: int
    parent_agent_path: Path
    status: str = "running"
    diagnostics_results_path: Path | None = None
    diagnostics_summary_path: Path | None = None
    optimizer_result_path: Path | None = None
    patch_path: Path | None = None
    agent_path: Path | None = None
    runner_results_path: Path | None = None
    evaluation_results_path: Path | None = None
    evaluation_summary_path: Path | None = None
    target_metric_value: float | None = None
    improvement: float | None = None
    accepted: bool | None = None


@dataclass
class FinalState:
    final_agent_dir: Path
    target_metric_value: float


@dataclass
class ExperimentState:
    config: ExperimentConfig
    status: str = "running"
    current_stage: str = "preparation"
    current_accepted_agent_path: Path | None = None
    current_target_metric_value: float | None = None
    current_runner_results_path: Path | None = None
    current_evaluation_results_path: Path | None = None
    current_evaluation_summary_path: Path | None = None
    iteration: int = 0
    failed_attempts: int = 0
    baseline: BaselineState | None = None
    iterations: list[IterationState] = field(default_factory=list)
    final: FinalState | None = None
    stop_reason: str | None = None
    error: str | None = None
