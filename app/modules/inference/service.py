"""Run one question against an owned physical SkimSearchAgent version."""

import logging
import os
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from app.modules.experiments.artifacts import check_artifact_tree, resolve_artifact
from app.modules.experiments.config import (
    forward_endpoint,
    get_artifact_root,
    get_skim_python,
)
from app.modules.experiments.entities import (
    ArtifactIntegrityError,
    ExperimentUnavailable,
    ResultNotPublished,
    SkimProfile,
    StoredExperiment,
    StoredVersion,
)
from app.modules.experiments.service import ExperimentService
from app.modules.inference.entities import (
    AgentExecutionFailed,
    AgentTimedOut,
    ForwardCall,
    ForwardError,
    ForwardStore,
    IncompatibleVersion,
)
from app.modules.optimizer.skim import SKIM_PROMPT
from app.modules.runner import AgentRunner, SkimSearchAdapter
from app.modules.runner.adapters.base import AgentAdapter

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Launch:
    agent_path: Path
    corpus_path: Path
    index_dir: Path
    python: Path
    profile: SkimProfile
    api_key: str = field(repr=False)


@dataclass
class _Invocation:
    attempted: bool = False
    timed_out: bool = False


@dataclass
class _ObservedAdapter:
    adapter: AgentAdapter
    invocation: _Invocation

    def start(self) -> None:
        self.invocation.attempted = True
        self.adapter.start()

    def ask(self, question: str) -> object:
        try:
            return self.adapter.ask(question)
        except TimeoutError:
            # AgentRunner turns exceptions from ask() into a string error row.
            self.invocation.timed_out = True
            raise

    def stop(self) -> None:
        self.adapter.stop()


def _resolve_launch(experiment: StoredExperiment, version: StoredVersion) -> _Launch:
    profile = experiment.skim_profile
    summary_ref = version.result.evaluation_summary_path
    if summary_ref is None:
        raise ResultNotPublished
    if profile is None:
        raise IncompatibleVersion
    if (
        not profile.model
        or forward_endpoint(profile.api_base) != profile.api_base
        or profile.strategy != "sieve_bm25"
        or type(profile.max_steps) is not int
        or profile.max_steps <= 0
        or type(profile.question_timeout) not in (int, float)
        or not 0 < profile.question_timeout < float("inf")
    ):
        raise ArtifactIntegrityError

    deployed_model = os.environ.get("LLM_MODEL", "").strip()
    deployed_endpoint = forward_endpoint(os.environ.get("LLM_BASE_URL", "").strip())
    if not deployed_model or deployed_endpoint is None:
        raise ExperimentUnavailable
    if (
        deployed_model != profile.model
        or deployed_endpoint != profile.api_base
        or (
            profile.skim_revision
            and profile.skim_revision != os.environ.get("SKIM_REVISION")
        )
    ):
        raise IncompatibleVersion
    python = get_skim_python()

    root = get_artifact_root()
    work_dir = experiment.work_dir
    agent_ref = version.result.agent_path
    agent_path = resolve_artifact(root, work_dir, agent_ref, directory=True)
    if agent_path.is_relative_to(root / work_dir / "final_agent") or (
        experiment.final_agent_path is not None
        and agent_path.is_relative_to(root / experiment.final_agent_path)
    ):
        raise ArtifactIntegrityError
    resolve_artifact(root, work_dir, summary_ref)
    resolve_artifact(root, work_dir, f"{agent_ref}/agent_search/__init__.py")
    resolve_artifact(root, work_dir, f"{agent_ref}/{SKIM_PROMPT.as_posix()}")
    check_artifact_tree(agent_path)
    corpus_path = resolve_artifact(root, work_dir, f"{work_dir}/inputs/corpus.jsonl")
    index_dir = resolve_artifact(
        root, work_dir, f"{work_dir}/skim_indexes", directory=True
    )
    check_artifact_tree(index_dir)
    return _Launch(
        agent_path=agent_path,
        corpus_path=corpus_path,
        index_dir=index_dir,
        python=python,
        profile=profile,
        api_key=os.environ.get("LLM_API_KEY") or "EMPTY",
    )


def _run_forward(
    launch: _Launch, store: ForwardStore, owner_id: str, version_id: str, question: str
) -> ForwardCall:
    call_id = uuid4().hex
    invocation = _Invocation()

    def make_adapter(_: Path) -> AgentAdapter:
        profile = launch.profile
        adapter = SkimSearchAdapter(
            launch.corpus_path,
            agent_path=launch.agent_path,
            index_dir=launch.index_dir,
            python=launch.python,
            strategy=profile.strategy,
            model=profile.model,
            api_base=profile.api_base,
            api_key=launch.api_key,
            max_steps=profile.max_steps,
            question_timeout=profile.question_timeout,
        )
        return _ObservedAdapter(adapter, invocation)

    runner = AgentRunner(make_adapter)
    answer = None
    failure_type = None
    created_at = datetime.now(UTC)
    start = perf_counter()
    try:
        row = runner.run_one(question, launch.index_dir.parent, question_id=call_id)
        if row.get("status") == "ok" and isinstance(row.get("answer"), str):
            answer = row["answer"]
    except TimeoutError:
        invocation.timed_out = invocation.attempted
        failure_type = "TimeoutError"
    except Exception as exc:
        # Adapter exceptions may contain credentials, paths and stderr.
        failure_type = type(exc).__name__
    duration_ms = (perf_counter() - start) * 1000

    if not invocation.attempted:
        logger.warning(
            "Forward adapter could not be created for call %s (%s)",
            call_id,
            failure_type,
        )
        raise AgentExecutionFailed

    error: ForwardError | None = None
    if answer is None:
        error = "agent_timeout" if invocation.timed_out else "agent_failed"
        logger.warning(
            "Forward call %s failed: %s (%s)",
            call_id,
            error,
            failure_type or "runner_error_row",
        )
    call = ForwardCall(
        call_id=call_id,
        owner_id=owner_id,
        version_id=version_id,
        question=question,
        answer=answer,
        duration_ms=duration_ms,
        status="ok" if error is None else "error",
        error=error,
        created_at=created_at,
    )
    try:
        store.save_call(call)
    except ExperimentUnavailable:
        logger.warning("Could not save forward call %s", call_id)
        raise
    if error == "agent_timeout":
        raise AgentTimedOut
    if error is not None:
        raise AgentExecutionFailed
    return call


@dataclass(frozen=True)
class InferenceService:
    experiments: ExperimentService
    store: ForwardStore | None

    def forward(self, owner_id: str, version_id: str, question: str) -> ForwardCall:
        experiment, version = self.experiments.get_owned_version(owner_id, version_id)
        executor = self.experiments.executor
        if self.store is None or executor is None:
            raise ExperimentUnavailable

        executor.reserve()
        submitted = False
        try:
            launch = _resolve_launch(experiment, version)
            job = partial(
                _run_forward, launch, self.store, owner_id, version_id, question
            )
            try:
                future = executor.submit(job)
            except RuntimeError as exc:
                raise ExperimentUnavailable from exc
            submitted = True
        finally:
            if not submitted:
                executor.release()
        return future.result()
