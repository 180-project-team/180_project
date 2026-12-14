from __future__ import annotations

import json
import logging
import shutil
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, ParamSpec, TypeVar

from app.diagnostics import diagnose_run
from app.evaluator import Evaluator, compare_evaluations
from app.llm import LLMService
from app.orchestrator.batching import split_batches
from app.orchestrator.models import (
    BaselineState,
    ExperimentConfig,
    ExperimentState,
    FinalState,
    IterationState,
)
from app.orchestrator.policies import (
    should_accept_candidate,
    should_stop_auto,
    should_stop_max_iterations,
)
from app.orchestrator.storage import (
    apply_patch,
    build_agent_code,
    check_candidate_agent,
    check_final_agent_dir,
    check_source_agent,
    copy_agent,
    prepare_outputs,
    prepare_skim_prompt,
    write_experiment_state,
)
from app.prompt_optimizer import PromptOptimizer
from app.prompt_optimizer.skim import SKIM_PROMPT, skim_prompt
from app.runner import AgentRunner, SkimSearchAdapter


logger = logging.getLogger(__name__)
P = ParamSpec("P")
T = TypeVar("T")


class Orchestrator:
    def __init__(
        self,
        *,
        config: ExperimentConfig,
        llm_service: LLMService,
        project_root: str | Path,
        work_dir: str | Path | None = None,
    ) -> None:
        self.llm_service = llm_service
        self.project_root = Path(project_root).resolve()
        self.outputs_dir = self.project_root / "outputs"
        if work_dir is not None:
            self.outputs_dir = (self.project_root / work_dir).resolve()
            config = replace(config, final_agent_dir=self.outputs_dir / "final_agent")
        self.config = config
        self.corpus_path = self.outputs_dir / "inputs" / "corpus.jsonl"
        self.index_dir = config.index_dir or self.outputs_dir / "skim_indexes"
        self.experiment_path = self.outputs_dir / "experiment.json"
        self.state = ExperimentState(config=config)
        self._evaluation_dataset: list[dict[str, Any]] = []
        self._batches: list[list[dict[str, Any]]] = []
        self._outputs_prepared = False
        self._logged_stage = None

    def run(self, *, reuse_baseline: Path | None = None) -> ExperimentState:
        if self._outputs_prepared:
            raise RuntimeError("Для нового эксперимента создайте отдельный Orchestrator")
        try:
            if reuse_baseline is not None:
                self._load_baseline_config(reuse_baseline)
            self._prepare_experiment()
            self._run_baseline(self.state.reused_baseline)
            self._run_optimization_loop()
            self._finalize()
            return self.state
        except Exception as exc:
            if self.state.final is not None:
                # A failure publishing the final state must not leave a successful export.
                shutil.rmtree(self.state.final.final_agent_dir, ignore_errors=True)
                self.state.final = None
            self.state.status = "failed"
            self.state.stop_reason = f"{self.state.current_stage}_error"
            self.state.error = f"{type(exc).__name__}: {exc}"

            if self.state.iterations:
                current_iteration = self.state.iterations[-1]
                if current_iteration.status == "running":
                    current_iteration.status = "failed"

            logger.exception("Оптимизация завершилась с ошибкой")
            if self._outputs_prepared:
                self._save_state()
            raise

    def _run_with_retries(
        self, operation: Callable[P, T], *args: P.args, **kwargs: P.kwargs
    ) -> T:
        max_attempts = 3
        for attempt in range(1, max_attempts + 1):
            try:
                return operation(*args, **kwargs)
            except NotImplementedError:
                raise
            except Exception:
                if attempt == max_attempts:
                    raise
                logger.warning(
                    "Ошибка модуля на этапе %s, попытка %d/%d; повторный запуск",
                    self.state.current_stage,
                    attempt,
                    max_attempts,
                    exc_info=True,
                )
        raise AssertionError("Недостижимый код")

    def _prepare_experiment(self) -> None:
        self.state.model = self.llm_service.model if self.llm_service else None
        self.state.current_stage = "preparation"
        source_agent = check_source_agent(self.config.agent_path)
        check_final_agent_dir(self.config.final_agent_dir)

        if not self.config.evaluation_dataset_path.is_file():
            raise FileNotFoundError(self.config.evaluation_dataset_path)
        if self.config.corpus_path is None:
            raise ValueError("Для запуска Skim укажите corpus_path в конфигурации")
        if not self.config.corpus_path.is_file():
            raise FileNotFoundError(self.config.corpus_path)
        if self.config.final_agent_dir.resolve().is_relative_to(source_agent):
            raise ValueError("Итоговая папка должна находиться вне папки исходного агента")
        if self.outputs_dir.is_relative_to(source_agent):
            raise ValueError("Рабочая папка эксперимента должна находиться вне папки агента")

        prepare_outputs(self.outputs_dir)
        self._outputs_prepared = True
        self._evaluation_dataset = self._load_evaluation_dataset(
            self.config.evaluation_dataset_path
        )
        if self.config.sample_size is not None:
            if self.config.sample_size > len(self._evaluation_dataset):
                raise ValueError("sample_size превышает количество вопросов")
            self._evaluation_dataset = self._evaluation_dataset[:self.config.sample_size]
        self._batches = split_batches(self._evaluation_dataset, self.config.batch_size)

        # Both inputs belong to the experiment, independent of the version being run.
        self.corpus_path.parent.mkdir(parents=True)
        shutil.copyfile(self.config.corpus_path, self.corpus_path)
        snapshot = self.corpus_path.parent / "evaluation_dataset.jsonl"
        with snapshot.open("w", encoding="utf-8") as file:
            for row in self._evaluation_dataset:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")

        baseline_dir = self.outputs_dir / "baseline"
        baseline_agent_path = copy_agent(source_agent, baseline_dir / "agent")
        prepare_skim_prompt(baseline_agent_path)
        (baseline_dir / "runner").mkdir(parents=True, exist_ok=True)
        (baseline_dir / "evaluator").mkdir(parents=True, exist_ok=True)

        self.state.baseline = BaselineState(agent_path=baseline_agent_path)
        self.state.current_accepted_agent_path = baseline_agent_path
        self._save_state()

    def _load_baseline_config(self, source: Path) -> None:
        """Replay a local pilot in a fresh directory, using its frozen inputs."""
        source = source.resolve()
        saved = json.loads((source / "experiment.json").read_text(encoding="utf-8"))
        if not (saved.get("baseline") or {}).get("runner_results_path"):
            raise ValueError("Исходный Runner ещё не завершён")
        model = saved.get("model") or "qwen3:8b"  # Original pilot default
        if model != self.llm_service.model:
            raise ValueError(f"Используйте исходную модель {model}")
        old = saved["config"]
        self.config = replace(
            self.config, agent_path=source / "baseline/agent",
            corpus_path=source / "inputs/corpus.jsonl",
            evaluation_dataset_path=source / "inputs/evaluation_dataset.jsonl",
            sample_size=None, max_steps=old["max_steps"], question_timeout=old["question_timeout"],
            target_metric=old["target_metric"], index_dir=None,
        )
        self.index_dir = self.outputs_dir / "skim_indexes"
        self.state.config = self.config
        self.state.reused_baseline = source

    def _run_baseline(self, source: Path | None = None) -> None:
        if self.state.baseline is None:
            raise RuntimeError("Базовая версия агента не подготовлена")

        baseline_dir = self.outputs_dir / "baseline"

        self.state.current_stage = "baseline_runner"
        self._save_state()
        if source is not None:
            runner_results_path = baseline_dir / "runner/results.jsonl"
            shutil.copyfile(source / "baseline/runner/results.jsonl", runner_results_path)
            if (source / "skim_indexes").is_dir():
                shutil.copytree(source / "skim_indexes", self.index_dir)
            previous = source / "baseline/evaluator/progress.json"
            if previous.is_file():
                shutil.copyfile(previous, baseline_dir / "evaluator/progress.json")
            logger.info("Использую сохранённые ответы исходного агента")
        else:
            runner_results_path = self._run_with_retries(
                self._run_agent,
                agent_path=self.state.baseline.agent_path,
                output_dir=baseline_dir / "runner",
            )
        self.state.baseline.runner_results_path = runner_results_path
        self._save_state()

        self.state.current_stage = "baseline_evaluator"
        self._save_state()
        evaluation_results_path, evaluation_summary_path, metric_value = self._run_with_retries(
            self._evaluate,
            runner_results_path=runner_results_path,
            output_dir=baseline_dir / "evaluator",
        )

        self.state.baseline.evaluation_results_path = evaluation_results_path
        self.state.baseline.evaluation_summary_path = evaluation_summary_path
        if metric_value is None:
            raise RuntimeError("У исходной версии нет ни одной оценки целевой метрики")
        self.state.baseline.target_metric_value = metric_value

        self.state.current_target_metric_value = metric_value
        self.state.current_runner_results_path = runner_results_path
        self.state.current_evaluation_results_path = evaluation_results_path
        self.state.current_evaluation_summary_path = evaluation_summary_path
        self._save_state()

    def _run_optimization_loop(self) -> None:
        while True:
            iteration_number = self.state.iteration + 1
            iteration_dir = self.outputs_dir / f"iteration_{iteration_number:03d}"
            diagnostics_dir = iteration_dir / "diagnostics"
            optimizer_dir = iteration_dir / "optimizer"
            runner_dir = iteration_dir / "runner"
            evaluator_dir = iteration_dir / "evaluator"

            diagnostics_dir.mkdir(parents=True)
            optimizer_dir.mkdir(parents=True)
            runner_dir.mkdir(parents=True)
            evaluator_dir.mkdir(parents=True)

            current_agent_path = self._require_path(
                self.state.current_accepted_agent_path
            )
            iteration_state = IterationState(
                iteration=iteration_number,
                parent_agent_path=current_agent_path,
            )
            self.state.iteration = iteration_number
            self.state.iterations.append(iteration_state)
            self.state.current_stage = "diagnostics"
            self._save_state()

            diagnostics_results_path, diagnostics_summary_path = self._run_with_retries(
                self._diagnose,
                output_dir=diagnostics_dir
            )
            iteration_state.diagnostics_results_path = diagnostics_results_path
            iteration_state.diagnostics_summary_path = diagnostics_summary_path
            self._save_state()

            self.state.current_stage = "optimizer"
            self._save_state()
            candidate_agent_path, optimizer_result_path, patch_path = (
                self._optimize_agent(
                    current_agent_path=current_agent_path,
                    diagnosis_path=diagnostics_results_path,
                    output_dir=optimizer_dir,
                    candidate_agent_path=iteration_dir / "agent",
                )
            )
            iteration_state.agent_path = candidate_agent_path
            iteration_state.optimizer_result_path = optimizer_result_path
            iteration_state.patch_path = patch_path
            if candidate_agent_path is None:
                iteration_state.status = "completed"
                iteration_state.accepted = False
                self.state.stop_reason = (
                    "no_candidate" if iteration_state.optimizer_status == "skipped"
                    else "rejected_proposal"
                )
                self._save_state()
                break
            self._save_state()

            self.state.current_stage = "runner"
            self._save_state()
            runner_results_path = self._run_with_retries(
                self._run_agent,
                agent_path=candidate_agent_path,
                output_dir=runner_dir,
            )
            iteration_state.runner_results_path = runner_results_path
            self._save_state()

            self.state.current_stage = "evaluator"
            self._save_state()
            evaluation_results_path, evaluation_summary_path, candidate_metric = (
                self._run_with_retries(
                    self._evaluate,
                    runner_results_path=runner_results_path,
                    output_dir=evaluator_dir,
                )
            )
            iteration_state.evaluation_results_path = evaluation_results_path
            iteration_state.evaluation_summary_path = evaluation_summary_path
            iteration_state.target_metric_value = candidate_metric

            self.state.current_stage = "decision"
            comparison = compare_evaluations(
                self._require_path(self.state.current_evaluation_results_path),
                evaluation_results_path,
                expected_ids=(row["id"] for row in self._evaluation_dataset),
                metric=self.config.target_metric,
            )
            iteration_state.comparison = comparison
            improvement = comparison.improvement
            accepted = improvement is not None and should_accept_candidate(
                stopping_mode=self.config.stopping_mode,
                improvement=improvement,
                improvement_threshold=self.config.improvement_threshold,
            )

            iteration_state.improvement = improvement
            iteration_state.accepted = accepted
            iteration_state.status = "completed"

            if accepted:
                self.state.current_accepted_agent_path = candidate_agent_path
                self.state.current_target_metric_value = candidate_metric
                self.state.current_runner_results_path = runner_results_path
                self.state.current_evaluation_results_path = evaluation_results_path
                self.state.current_evaluation_summary_path = evaluation_summary_path

            if self.config.stopping_mode == "auto":
                self.state.failed_attempts = (
                    0 if accepted else self.state.failed_attempts + 1
                )

            self._save_state()

            if self._should_stop():
                break

    def _run_agent(self, *, agent_path: Path, output_dir: Path) -> Path:
        results_path = output_dir / "results.jsonl"
        questions = [
            {"id": row["id"], "question": row["question"]}
            for row in self._evaluation_dataset
        ]

        def make_adapter(_: Path) -> SkimSearchAdapter:
            return SkimSearchAdapter(
                self.corpus_path,
                agent_path=agent_path,
                index_dir=self.index_dir,
                python=self.config.skim_python or sys.executable,
                model=self.llm_service.model,
                api_base=self.llm_service.base_url,
                api_key=self.llm_service.api_key,
                max_steps=self.config.max_steps,
                question_timeout=self.config.question_timeout,
            )

        runner = AgentRunner(make_adapter)
        # The runner publishes the JSONL file when its iterator is exhausted.
        for _ in runner.run(questions, output_dir, results_path=results_path):
            pass
        return results_path

    def _evaluate(
        self,
        *,
        runner_results_path: Path,
        output_dir: Path,
    ) -> tuple[Path, Path, float | None]:
        evaluator = Evaluator(self.llm_service, save_progress=True)
        evaluator.evaluate(
            evaluation_dataset=self._evaluation_dataset,
            run_results_path=runner_results_path,
            output_dir=output_dir,
        )

        results_path = output_dir / "results.jsonl"
        summary_path = output_dir / "summary.json"
        metric_value = self._read_target_metric(summary_path)
        return results_path, summary_path, metric_value

    def _diagnose(self, *, output_dir: Path) -> tuple[Path, Path]:
        run_results_path = self._require_path(self.state.current_runner_results_path)
        evaluation_results_path = self._require_path(
            self.state.current_evaluation_results_path
        )

        diagnose_run(
            run_results_path=run_results_path,
            evaluation_results_path=evaluation_results_path,
            output_dir=output_dir,
            llm_service=self.llm_service,
            run_id=self.state.run_id,
            version_id=self._require_path(self.state.current_accepted_agent_path).parent.name,
        )

        return output_dir / "diagnoses.jsonl", output_dir / "summary.json"

    def _optimize_agent(
        self,
        *,
        current_agent_path: Path,
        diagnosis_path: Path,
        output_dir: Path,
        candidate_agent_path: Path,
    ) -> tuple[Path | None, Path, Path | None]:
        if self.config.optimizer_type != "prompt":
            raise NotImplementedError(f"Неизвестный оптимизатор: {self.config.optimizer_type}")

        iteration = self.state.iterations[-1]
        agent_code = build_agent_code(current_agent_path)
        optimizer = PromptOptimizer(self.llm_service)

        def optimize():
            result = optimizer.optimize(
                diagnosis_path=diagnosis_path, output_dir=output_dir, agent_code=agent_code,
            )
            iteration.optimizer_status = result.status
            iteration.optimizer_reason = result.reason
            iteration.optimizer_result_path = result.result_path
            iteration.patch_path = result.patch_path
            if result.status == "error":
                raise RuntimeError(result.reason)
            return result

        result = self._run_with_retries(optimize)
        if result.status in ("skipped", "rejected"):
            return None, result.result_path, None
        if result.status != "proposed" or result.patch_path is None:
            raise RuntimeError("Оптимизатор не передал файл изменений Skim")

        self.state.current_stage = "patch"
        self._save_state()
        expected = skim_prompt(result.candidate_code)
        if expected is None or expected == skim_prompt(agent_code):
            raise ValueError("В предложении отсутствует изменение промпта Skim")

        def prepare_candidate() -> Path:
            with TemporaryDirectory(dir=candidate_agent_path.parent) as tmp:
                version = copy_agent(current_agent_path, Path(tmp) / "agent")
                apply_patch(version, result.patch_path)
                if (version / SKIM_PROMPT).read_text(encoding="utf-8") != expected:
                    raise RuntimeError("Промпт кандидата не совпадает с предложением")
                version.rename(candidate_agent_path)
            return check_candidate_agent(candidate_agent_path)

        candidate = self._run_with_retries(prepare_candidate)
        return candidate, result.result_path, result.patch_path

    def _should_stop(self) -> bool:
        if self.config.stopping_mode == "max_iterations":
            stop = should_stop_max_iterations(
                iteration=self.state.iteration,
                max_iterations=self.config.max_iterations,
            )
            if stop:
                self.state.stop_reason = "max_iterations"
            return stop

        stop = should_stop_auto(failed_attempts=self.state.failed_attempts)
        if stop:
            self.state.stop_reason = "improvement_threshold"
        return stop

    def _finalize(self) -> None:
        self.state.current_stage = "finalization"
        self._save_state()

        current_agent_path = self._require_path(
            self.state.current_accepted_agent_path
        )
        current_metric = self._require_metric(self.state.current_target_metric_value)
        final_agent_dir = copy_agent(current_agent_path, self.config.final_agent_dir)

        self.state.final = FinalState(
            final_agent_dir=final_agent_dir,
            target_metric_value=current_metric,
        )
        self.state.status = "completed"
        self.state.current_stage = "completed"
        try:
            self._save_state()
        except Exception:
            self.state.current_stage = "finalization"
            raise

    def _read_target_metric(self, summary_path: Path) -> float | None:
        with summary_path.open(encoding="utf-8") as file:
            summary = json.load(file)

        metric = summary.get(self.config.target_metric)
        if not isinstance(metric, dict) or "mean" not in metric:
            raise RuntimeError(
                f"Не удалось получить target_metric {self.config.target_metric} "
                f"из {summary_path}"
            )

        if metric["mean"] is None:
            return None
        try:
            return float(metric["mean"])
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"Некорректное значение target_metric {self.config.target_metric}"
            ) from exc

    def _load_evaluation_dataset(self, path: Path) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        with path.open(encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Некорректный JSON в {path}, строка {line_number}"
                    ) from exc
                if not isinstance(row, dict):
                    raise ValueError(
                        f"Строка {line_number} в {path} должна быть JSON-объектом"
                    )

                row_id = row.get("id")
                question = row.get("question")
                if row_id is None or not str(row_id).strip():
                    raise ValueError(
                        f"В строке {line_number} в {path} не заполнено поле id"
                    )
                if not isinstance(question, str) or not question.strip():
                    raise ValueError(
                        f"В строке {line_number} в {path} не заполнено поле question"
                    )

                normalized_id = str(row_id).strip()
                if normalized_id in seen_ids:
                    raise ValueError(f"Повторяющийся id в {path}: {normalized_id}")
                seen_ids.add(normalized_id)

                row["id"] = normalized_id
                row["question"] = question.strip()
                rows.append(row)

        if not rows:
            raise ValueError("evaluation_dataset.jsonl пустой")
        return rows

    def _save_state(self) -> None:
        if self.state.current_stage != self._logged_stage:
            logger.info("Этап: %s", self.state.current_stage)
            self._logged_stage = self.state.current_stage
        write_experiment_state(
            self.state,
            self.experiment_path,
            self.project_root,
        )

    @staticmethod
    def _require_path(path: Path | None) -> Path:
        if path is None:
            raise RuntimeError("Не задан обязательный путь текущего состояния")
        return path

    @staticmethod
    def _require_metric(value: float | None) -> float:
        if value is None:
            raise RuntimeError("Не задано значение target_metric")
        return value
