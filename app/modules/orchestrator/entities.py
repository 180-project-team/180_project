from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from app.common.metrics import METRIC_NAMES
from app.modules.evaluator.comparison import Comparison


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
    corpus_path: Path | None = None
    index_dir: Path | None = None
    skim_python: Path | None = None
    max_steps: int = 50
    question_timeout: float = 300.0
    sample_size: int | None = None
    batch_size: int | None = None
    max_workers: int = 1

    def __post_init__(self) -> None:
        if self.target_metric not in METRIC_NAMES:
            raise ValueError(f"Неизвестная метрика качества: {self.target_metric}")
        stopping_mode = self.stopping_mode
        max_iterations = self.max_iterations
        improvement_threshold = self.improvement_threshold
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
            if not math.isfinite(improvement_threshold) or improvement_threshold <= 0:
                raise ValueError("improvement_threshold должен быть больше нуля")
        else:
            raise ValueError(f"Неизвестный stopping_mode: {stopping_mode}")

        for name, value in (("sample_size", self.sample_size), ("batch_size", self.batch_size)):
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{name} должен быть положительным целым числом")
        if type(self.max_workers) is not int or self.max_workers < 1:
            raise ValueError("max_workers должен быть положительным целым числом")
        if type(self.max_steps) is not int or self.max_steps < 1:
            raise ValueError("max_steps должен быть положительным целым числом")
        if (
            type(self.question_timeout) not in (int, float)
            or not math.isfinite(self.question_timeout)
            or self.question_timeout <= 0
        ):
            raise ValueError("question_timeout должен быть положительным числом")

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
            return (root / Path(value).expanduser()).resolve()

        def optional_path(name: str) -> Path | None:
            if data.get(name) is None:
                return None
            # Keep virtualenv interpreter symlinks intact.
            return root / Path(required_text(name)).expanduser()

        stopping_mode = required_text("stopping_mode")
        max_iterations = data.get("max_iterations")
        improvement_threshold = data.get("improvement_threshold")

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
            corpus_path=optional_path("corpus_path"),
            index_dir=optional_path("index_dir"),
            skim_python=optional_path("skim_python"),
            max_steps=data.get("max_steps", 50),
            question_timeout=data.get("question_timeout", 300.0),
            sample_size=data.get("sample_size"),
            batch_size=data.get("batch_size"),
            max_workers=data.get("max_workers", 1),
        )


@dataclass
class BaselineState:
    agent_path: Path
    runner_results_path: Path | None = None
    evaluation_results_path: Path | None = None
    evaluation_summary_path: Path | None = None
    partial_evaluation_summary_path: Path | None = None
    target_metric_value: float | None = None


@dataclass
class IterationState:
    iteration: int
    parent_agent_path: Path
    status: str = "running"
    diagnostics_results_path: Path | None = None
    diagnostics_summary_path: Path | None = None
    optimizer_result_path: Path | None = None
    optimizer_status: str | None = None
    optimizer_reason: str | None = None
    patch_path: Path | None = None
    agent_path: Path | None = None
    runner_results_path: Path | None = None
    evaluation_results_path: Path | None = None
    evaluation_summary_path: Path | None = None
    partial_evaluation_summary_path: Path | None = None
    target_metric_value: float | None = None
    comparison: Comparison | None = None
    improvement: float | None = None
    accepted: bool | None = None


@dataclass
class FinalState:
    final_agent_dir: Path
    target_metric_value: float


@dataclass
class ExperimentState:
    config: ExperimentConfig
    run_id: str = field(default_factory=lambda: uuid4().hex)
    model: str | None = None
    reused_baseline: Path | None = None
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
