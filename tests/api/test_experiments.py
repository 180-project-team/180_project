import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Condition, Event
from time import monotonic, sleep

import jwt
import pytest
from fastapi.testclient import TestClient

from app.api.dependencies.providers import get_experiment_store, get_user_store
from app.api.endpoints.experiments.schemas import ExperimentCreate
from app.common.metrics import METRIC_NAMES
from app.modules import optimization_pipeline
from app.modules.auth.service import UserAccount
from app.modules.evaluator.report import write_evaluation_report
from app.modules.experiments import service
from app.modules.experiments.entities import (
    ExperimentBusy,
    ExperimentParameters,
    ExperimentRecord,
    ExperimentUnavailable,
)
from app.modules.optimization_pipeline import PROJECT_ROOT
from app.modules.orchestrator.entities import (
    BaselineState,
    ExperimentState,
    FinalState,
    IterationState,
)
from run_server import create_app

TEST_KEY = "fixture-only-key-for-stage-three-0123456789-abcdefgh"
FIXED = {
    "target_metric": "fact_recall",
    "stopping_mode": "max_iterations",
    "max_iterations": 1,
    "sample_size": 2,
}
AUTO = {
    "target_metric": "faithfulness",
    "stopping_mode": "auto",
    "improvement_threshold": 0.02,
    "sample_size": 2,
}
QUESTIONS = [
    {"id": str(i), "question": f"Question {i}?", "reference_answer": "An answer."}
    for i in range(1, 4)
]


class FixtureUserStore:
    def find_by_subject(self, subject):
        if subject in ("alice", "bob"):
            return UserAccount(subject, subject, "unused")
        return None


class FixtureExperimentStore:
    def __init__(self):
        self.condition = Condition()
        self.records = {}
        self.work_dirs = {}
        self.results = {}
        self.events = []
        self.fail_completion = False

    def fail_interrupted(self):
        with self.condition:
            for key, record in self.records.items():
                if record.status in ("pending", "running"):
                    self.records[key] = replace(
                        record,
                        status="failed",
                        finished_at=datetime.now(UTC),
                        error="interrupted",
                    )

    def create_pending(self, owner_id, configuration, work_dir):
        with self.condition:
            experiment_id = str(len(self.records) + 1)
            self.records[owner_id, experiment_id] = ExperimentRecord(
                experiment_id, "pending", configuration, datetime.now(UTC)
            )
            self.work_dirs[experiment_id] = work_dir
            self.events.append((experiment_id, "pending"))
            return experiment_id

    def mark_running(self, owner_id, experiment_id):
        with self.condition:
            record = self.records[owner_id, experiment_id]
            assert record.status == "pending"
            self.records[owner_id, experiment_id] = replace(
                record, status="running", started_at=datetime.now(UTC)
            )
            self.events.append((experiment_id, "running"))

    def complete(self, owner_id, experiment_id, result):
        with self.condition:
            if self.fail_completion:
                raise ExperimentUnavailable("private persistence error")
            record = self.records[owner_id, experiment_id]
            assert record.status == "running"
            assert result.final_version_key in {
                version.key for version in result.versions
            }
            self.results[experiment_id] = result
            self.records[owner_id, experiment_id] = replace(
                record,
                status="completed",
                finished_at=datetime.now(UTC),
                iterations_count=result.iterations_count,
                baseline_metric_value=result.baseline_metric_value,
                final_metric_value=result.final_metric_value,
                improvement=result.improvement,
                final_version_id=f"{experiment_id}:{result.final_version_key}",
                stop_reason=result.stop_reason,
            )
            self.events.append((experiment_id, "completed"))
            self.condition.notify_all()

    def mark_failed(self, owner_id, experiment_id, reason):
        with self.condition:
            record = self.records[owner_id, experiment_id]
            if record.status in ("pending", "running"):
                self.records[owner_id, experiment_id] = replace(
                    record, status="failed", finished_at=datetime.now(UTC), error=reason
                )
                self.events.append((experiment_id, "failed"))
                self.condition.notify_all()

    def list_experiments(
        self, owner_id, *, experiment_id, status, target_metric, skip, limit
    ):
        with self.condition:
            matches = [
                row
                for (owner, row_id), row in self.records.items()
                if owner == owner_id
                and (experiment_id is None or row_id == experiment_id)
                and (status is None or row.status == status)
                and (
                    target_metric is None
                    or row.configuration.target_metric == target_metric
                )
            ]
        matches.sort(key=lambda row: (row.created_at, row.experiment_id), reverse=True)
        return matches[skip : skip + limit], len(matches)

    def wait_for_finish(self, experiment_id, owner="alice"):
        with self.condition:
            assert self.condition.wait_for(
                lambda: (
                    self.records[owner, experiment_id].status in ("completed", "failed")
                ),
                timeout=10,
            )
            return self.records[owner, experiment_id]


def publish_version(work_dir, name, questions, score):
    root = work_dir / name
    for directory in ("agent", "runner", "evaluator"):
        (root / directory).mkdir(parents=True)
    (root / "agent" / "prompt.txt").write_text(name, encoding="utf-8")
    (root / "runner" / "results.jsonl").write_text("{}\n", encoding="utf-8")
    write_evaluation_report(
        root / "evaluator",
        [
            {"id": q["id"], "status": "ok", **dict.fromkeys(METRIC_NAMES, score)}
            for q in questions
        ],
    )
    return {
        "agent_path": root / "agent",
        "runner_results_path": root / "runner" / "results.jsonl",
        "evaluation_results_path": root / "evaluator" / "results.jsonl",
        "evaluation_summary_path": root / "evaluator" / "summary.json",
        "target_metric_value": score,
    }


class PipelineFixture:
    def __init__(self, store):
        self.store = store
        self.calls = []
        self.llm_events = []
        self.started = Event()
        self.unblock = Event()
        self.unblock.set()
        self.candidates = False
        self.fail = False

    @contextmanager
    def llm(self, **settings):
        self.llm_events.append(("start", settings))
        try:
            yield self
        finally:
            self.llm_events.append(("stop", None))

    def run(self, llm_service, *, config, work_dir):
        assert llm_service is self
        assert self.store.events[-1][1] == "running"
        assert config.index_dir is None
        assert config.final_agent_dir == work_dir / "final_agent"
        self.calls.append((config, work_dir))
        self.started.set()
        assert self.unblock.wait(timeout=10)
        if self.fail:
            raise RuntimeError(f"private pipeline message: {work_dir}")

        assert not work_dir.exists()
        questions = QUESTIONS[: config.sample_size]
        (work_dir / "inputs").mkdir(parents=True)
        (work_dir / "inputs" / "evaluation_dataset.jsonl").write_text(
            "".join(json.dumps(q) + "\n" for q in questions), encoding="utf-8"
        )
        baseline = BaselineState(
            **publish_version(work_dir, "baseline", questions, 0.2)
        )
        state = ExperimentState(config=config, status="completed", baseline=baseline)
        if self.candidates:
            accepted = IterationState(
                iteration=1,
                parent_agent_path=baseline.agent_path,
                accepted=True,
                improvement=0.4,
                **publish_version(work_dir, "iteration_001", questions, 0.6),
            )
            patch = work_dir / "iteration_001" / "prompt.patch"
            patch.write_text("test patch", encoding="utf-8")
            accepted.patch_path = patch
            rejected = IterationState(
                iteration=2,
                parent_agent_path=accepted.agent_path,
                accepted=False,
                improvement=-0.3,
                **publish_version(work_dir, "iteration_002", questions, 0.3),
            )
            state.iterations = [accepted, rejected]
            winner = accepted
            state.stop_reason = "max_iterations"
        else:
            state.iterations = [IterationState(1, baseline.agent_path, accepted=False)]
            winner = baseline
            state.stop_reason = "no_candidate"
        state.current_accepted_agent_path = winner.agent_path
        state.iteration = len(state.iterations)
        config.final_agent_dir.mkdir()
        (config.final_agent_dir / "prompt.txt").write_text("winner", encoding="utf-8")
        state.final = FinalState(config.final_agent_dir, winner.target_metric_value)
        (work_dir / "experiment.json").write_text("{}", encoding="utf-8")
        return state


@pytest.fixture
def deployment(monkeypatch):
    # Keep artifacts and pipeline config on the same drive on Windows.
    runs = PROJECT_ROOT / "runs"
    runs.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=runs, prefix="experiment-api-test-") as directory:
        root = Path(directory)
        agent = root / "agent"
        (agent / "agent_search").mkdir(parents=True)
        (agent / "agent_search" / "__init__.py").touch()
        (root / "agent-python").touch()
        (root / "selected_documents.jsonl").write_text("{}\n", encoding="utf-8")
        (root / "selected_questions_expanded.jsonl").write_text(
            "".join(json.dumps(q) + "\n" for q in QUESTIONS), encoding="utf-8"
        )
        for key, value in {
            "DATA_ROOT": str(root),
            "AGENT_ROOT": str(agent),
            "SKIM_PYTHON": str(root / "agent-python"),
            "ARTIFACT_ROOT": str(root / "artifacts"),
            "JWT_SECRET": TEST_KEY,
            "LLM_MODEL": "fixture-model",
            "LLM_BASE_URL": "http://127.0.0.1:8001/v1",
            "LLM_API_KEY": "fixture-model-key",
        }.items():
            monkeypatch.setenv(key, value)
        monkeypatch.delenv("APP_MODE", raising=False)
        yield root


@pytest.fixture
def store():
    return FixtureExperimentStore()


@pytest.fixture
def pipeline(monkeypatch, store):
    fake = PipelineFixture(store)
    monkeypatch.setattr(optimization_pipeline, "run_pipeline", fake.run)
    monkeypatch.setattr(service, "LLMService", fake.llm)
    return fake


@pytest.fixture
def app(deployment, store, pipeline):
    application = create_app(experiment_store_factory=lambda: store)
    application.dependency_overrides[get_user_store] = FixtureUserStore
    return application


@pytest.fixture
def client(app, pipeline):
    with TestClient(app) as test_client:
        try:
            yield test_client
        finally:
            pipeline.unblock.set()


def headers(owner="alice"):
    token = jwt.encode(
        {"sub": owner, "exp": datetime.now(UTC) + timedelta(minutes=5)},
        TEST_KEY,
        algorithm="HS256",
    )
    return {"Authorization": f"Bearer {token}"}


def launch(client, params=FIXED, owner="alice"):
    return client.post("/experiments", json=params, headers=headers(owner))


def wait_for_slot(client):
    executor = client.app.state.experiment_executor
    deadline = monotonic() + 5
    while monotonic() < deadline:
        try:
            executor.reserve()
        except ExperimentBusy:
            sleep(0.01)
        else:
            executor.release()
            return
    pytest.fail("The executor did not release its slot")


def test_routes_require_authentication_and_show_oauth2(client):
    for response in (
        client.get("/experiments"),
        client.post("/experiments", json=FIXED),
    ):
        assert response.status_code == 401
        assert response.headers["www-authenticate"] == "Bearer"

    api_spec = client.get("/openapi.json").json()
    endpoints = api_spec["paths"]["/experiments"]
    assert endpoints["post"]["security"] and endpoints["get"]["security"]
    assert "202" in endpoints["post"]["responses"]
    params = {p["name"]: p for p in endpoints["get"]["parameters"]}
    assert params.keys() == {
        "id",
        "status",
        "target_metric",
        "offset",
        "skip",
        "limit",
    }
    assert params["offset"]["schema"]["anyOf"][0]["minimum"] == 0
    assert params["skip"]["deprecated"] is True
    page_schema = api_spec["components"]["schemas"]["ExperimentPage"]["properties"]
    assert page_schema["offset"]["minimum"] == 0
    assert page_schema["skip"]["deprecated"] is True


@pytest.mark.parametrize(
    "params",
    [
        FIXED | {"sample_size": True},
        FIXED | {"sample_size": 0},
        FIXED | {"sample_size": 1.0},
        FIXED | {"sample_size": 4},
        FIXED | {"max_iterations": 0},
        FIXED | {"max_iterations": 6},
        FIXED | {"max_iterations": True},
        FIXED | {"max_iterations": "1"},
        FIXED | {"improvement_threshold": None},
        FIXED | {"target_metric": "unknown"},
        FIXED | {"stopping_mode": "unknown"},
        FIXED | {"agent_path": "private-client-path"},
        {key: value for key, value in FIXED.items() if key != "max_iterations"},
        {key: value for key, value in AUTO.items() if key != "improvement_threshold"},
        AUTO | {"improvement_threshold": -0.02},
        AUTO | {"improvement_threshold": 0},
        AUTO | {"improvement_threshold": True},
        AUTO | {"max_iterations": None},
    ],
)
def test_invalid_config_is_422_without_persisting_or_launching(
    client, store, pipeline, params
):
    response = launch(client, params)
    assert response.status_code == 422
    assert response.json()["detail"]
    assert "private-client-path" not in response.text
    assert not store.events and not pipeline.calls


@pytest.mark.parametrize("threshold", [float("inf"), float("nan")])
def test_nonfinite_threshold_returns_422(client, threshold):
    response = client.post(
        "/experiments",
        content=json.dumps(AUTO | {"improvement_threshold": threshold}),
        headers=headers() | {"Content-Type": "application/json"},
    )
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "improvement_threshold"]


@pytest.mark.parametrize(
    "unavailable_file",
    ["selected_questions_expanded.jsonl", "selected_documents.jsonl"],
)
def test_dataset_count_is_shared_with_info_and_unavailable_data_is_503(
    client, deployment, store, pipeline, unavailable_file
):
    assert client.get("/info").json()["dataset"]["available_questions"] == len(
        QUESTIONS
    )
    (deployment / unavailable_file).write_bytes(b"")
    assert client.get("/info").json()["dataset"]["available_questions"] is None
    assert launch(client).status_code == 503
    assert not store.events and not pipeline.llm_events


def test_missing_storage_and_invalid_runtime_are_503(
    client, monkeypatch, store, pipeline
):
    with monkeypatch.context() as settings:
        settings.delenv("LLM_MODEL")
        assert launch(client).status_code == 503
    client.app.dependency_overrides[get_experiment_store] = lambda: None
    assert launch(client).status_code == 503
    assert client.get("/experiments", headers=headers()).status_code == 503
    assert not store.events and not pipeline.llm_events


def test_acceptance_precedes_completion_and_no_candidate_keeps_baseline(
    client, store, pipeline
):
    pipeline.unblock.clear()
    response = launch(client)
    assert response.status_code == 202
    assert response.json() == {"experiment_id": "1", "status": "pending"}
    assert pipeline.started.wait(timeout=5)

    history = client.get("/experiments?id=1", headers=headers()).json()
    assert history["items"][0]["status"] == "running"
    assert store.events == [("1", "pending"), ("1", "running")]
    pipeline.unblock.set()
    saved = store.wait_for_finish("1")
    assert saved.status == "completed"
    assert saved.stop_reason == "no_candidate"
    assert saved.final_version_id == "1:baseline"
    assert saved.improvement == 0
    assert len(store.results["1"].versions) == 1
    assert [event for event, _ in pipeline.llm_events] == ["start", "stop"]


def test_auto_is_temporarily_unavailable_in_api_but_remains_in_schema(
    client, store, pipeline
):
    response = launch(client, AUTO)
    assert response.status_code == 503
    assert response.json() == {
        "detail": "Automatic optimization is temporarily unavailable until a server iteration limit is enabled"
    }
    assert not store.events and not pipeline.calls and not pipeline.llm_events

    info = client.get("/info").json()
    assert info["optimization"]["stopping_modes"] == ["max_iterations"]
    spec = client.get("/openapi.json").json()
    operation = spec["paths"]["/experiments"]["post"]
    assert (
        "Режим auto временно недоступен" in operation["responses"]["503"]["description"]
    )
    properties = spec["components"]["schemas"]["ExperimentCreate"]["properties"]
    assert properties["stopping_mode"]["enum"] == ["max_iterations", "auto"]
    assert "improvement_threshold" in properties


def test_auto_configuration_reaches_pipeline_and_rejected_candidate_preserves_final(
    client, store, pipeline
):
    pipeline.candidates = True
    request = ExperimentCreate.model_validate(AUTO)
    experiments = service.ExperimentService(
        store=store,
        executor=client.app.state.experiment_executor,
        data_root=client.app.state.data_root,
    )
    experiment_id = experiments.start(
        "alice", ExperimentParameters(**request.model_dump())
    )
    saved = store.wait_for_finish(experiment_id)
    config, work_dir = pipeline.calls[0]
    assert (
        config.stopping_mode,
        config.max_iterations,
        config.improvement_threshold,
    ) == ("auto", None, 0.02)
    assert saved.final_version_id == "1:iteration_001"
    assert saved.improvement == pytest.approx(0.4)
    assert saved.iterations_count == 2
    result = store.results["1"]
    assert result.skim_profile is not None
    assert result.skim_profile.model == "fixture-model"
    assert result.skim_profile.api_base == "http://127.0.0.1:8001/v1"
    assert [v.status for v in result.versions] == ["baseline", "accepted", "rejected"]
    assert [v.parent_key for v in result.versions] == [
        None,
        "baseline",
        "iteration_001",
    ]
    assert (
        result.versions[1].patch_path == f"{work_dir.name}/iteration_001/prompt.patch"
    )
    assert result.versions[2].metrics["faithfulness"].mean == 0.3
    assert Path(result.final_agent_path).parts == (work_dir.name, "final_agent")
    history = client.get("/experiments", headers=headers())
    assert str(work_dir).replace("\\", "/") not in history.text
    assert "agent_path" not in history.text and "fixture-model-key" not in history.text


def test_simultaneous_requests_admit_one_job_and_later_launch_uses_a_new_directory(
    client, store, pipeline
):
    pipeline.unblock.clear()
    arrivals = Barrier(2)

    def submit():
        arrivals.wait(timeout=5)
        return launch(client)

    with ThreadPoolExecutor(max_workers=2) as callers:
        results = [callers.submit(submit) for _ in range(2)]
        assert sorted(
            request.result(timeout=10).status_code for request in results
        ) == [202, 409]
    assert store.work_dirs.keys() == {"1"}
    pipeline.unblock.set()
    assert store.wait_for_finish("1").status == "completed"
    wait_for_slot(client)
    assert launch(client).status_code == 202
    assert store.wait_for_finish("2").status == "completed"
    first, second = [path for _, path in pipeline.calls]
    assert first != second and first.parent == second.parent
    assert (first / "final_agent" / "prompt.txt").is_file()
    assert (second / "final_agent" / "prompt.txt").is_file()


def test_pipeline_exception_persists_safe_failure_and_releases_slot(
    client, store, pipeline
):
    pipeline.fail = True
    assert launch(client).status_code == 202
    assert store.wait_for_finish("1").error == "pipeline_failed"
    assert [event for event, _ in pipeline.llm_events] == ["start", "stop"]
    history = client.get("/experiments", headers=headers())
    assert "private pipeline message" not in history.text
    wait_for_slot(client)
    pipeline.fail = False
    assert launch(client).status_code == 202
    assert store.wait_for_finish("2").status == "completed"


def test_completion_error_does_not_repeat_pipeline(client, store, pipeline):
    store.fail_completion = True
    assert launch(client).status_code == 202
    saved = store.wait_for_finish("1")
    assert saved.status == "failed"
    assert saved.error == "result_persistence_failed"
    assert saved.final_version_id is None
    assert len(pipeline.calls) == 1
    assert (pipeline.calls[0][1] / "experiment.json").is_file()
    assert (
        "private persistence error"
        not in client.get("/experiments", headers=headers()).text
    )


def test_restart_recovers_interrupted_rows_and_preserves_terminal_results(
    app, store, pipeline, monkeypatch
):
    with TestClient(app) as first:
        completed_id = launch(first).json()["experiment_id"]
        completed = store.wait_for_finish(completed_id)
        wait_for_slot(first)
        assert completed.status == "completed"
        store.fail_completion = True
        with monkeypatch.context() as settings:

            def unavailable(*args):
                raise ExperimentUnavailable("private failure update error")

            settings.setattr(store, "mark_failed", unavailable)
            interrupted_id = launch(first).json()["experiment_id"]
            wait_for_slot(first)
            assert store.records["alice", interrupted_id].status == "running"

        pending_id = store.create_pending(
            "bob", ExperimentParameters(**FIXED), "old-pending"
        )
        failed_id = store.create_pending(
            "bob", ExperimentParameters(**FIXED), "old-failed"
        )
        store.mark_failed("bob", failed_id, "pipeline_failed")
        already_failed = store.records["bob", failed_id]

    artifact_paths = [path / "final_agent/prompt.txt" for _, path in pipeline.calls]
    contents_before = [path.read_bytes() for path in artifact_paths]
    with TestClient(app) as restarted:
        for owner, experiment_id in (("alice", interrupted_id), ("bob", pending_id)):
            response = restarted.get(
                "/experiments", headers=headers(owner), params={"id": experiment_id}
            )
            [row] = response.json()["items"]
            assert (row["status"], row["error"]) == ("failed", "interrupted")
            assert row["finished_at"] is not None
        assert store.records["alice", completed_id] == completed
        assert store.records["bob", failed_id] == already_failed
        assert store.results[completed_id].final_version_key == "baseline"

    records_after_recovery = store.records.copy()
    with TestClient(app):
        assert store.records == records_after_recovery
    assert len(pipeline.calls) == 2
    assert [path.read_bytes() for path in artifact_paths] == contents_before


def test_restart_preserves_completed_when_commit_acknowledgement_is_lost(
    app, store, pipeline, monkeypatch
):
    complete = store.complete

    def fail_after_commit(*args):
        complete(*args)
        raise ExperimentUnavailable("private lost acknowledgement")

    monkeypatch.setattr(store, "complete", fail_after_commit)
    with TestClient(app) as first:
        experiment_id = launch(first).json()["experiment_id"]
        wait_for_slot(first)
        saved = store.records["alice", experiment_id]
        assert saved.status == "completed" and saved.error is None

    with TestClient(app):
        assert store.records["alice", experiment_id] == saved
    assert len(pipeline.calls) == 1


def test_failed_submission_records_failed_and_releases_reserved_slot(
    client, store, pipeline, monkeypatch
):
    def reject(job):
        raise RuntimeError("could not enqueue")

    with monkeypatch.context() as settings:
        settings.setattr(client.app.state.experiment_executor, "submit", reject)
        assert launch(client).status_code == 503
    assert store.wait_for_finish("1").error == "submission_failed"
    assert not pipeline.calls
    assert launch(client).status_code == 202
    assert store.wait_for_finish("2").status == "completed"


def test_stopping_executor_refuses_to_create_pending_record(client, store, pipeline):
    client.app.state.experiment_executor.shutdown()
    assert launch(client).status_code == 503
    assert not store.events and not pipeline.calls


def test_shutdown_between_pending_commit_and_submission_marks_failed(
    client, store, pipeline, monkeypatch
):
    create_pending = store.create_pending
    committed = Event()
    return_id = Event()

    def slow_pending(*args):
        experiment_id = create_pending(*args)
        committed.set()
        assert return_id.wait(timeout=5)
        return experiment_id

    monkeypatch.setattr(store, "create_pending", slow_pending)
    with ThreadPoolExecutor(max_workers=1) as request_thread:
        response = request_thread.submit(launch, client)
        try:
            assert committed.wait(timeout=5)
            client.app.state.experiment_executor.shutdown()
        finally:
            return_id.set()
        assert response.result(timeout=5).status_code == 503
    assert store.wait_for_finish("1").error == "submission_failed"
    assert not pipeline.calls and not pipeline.llm_events


def test_history_filters_and_pages_by_owner_with_stable_order(client, store):
    now = datetime.now(UTC)
    for owner, experiment_id, state, metric in (
        ("alice", "1", "completed", "faithfulness"),
        ("alice", "2", "failed", "fact_recall"),
        ("alice", "3", "completed", "faithfulness"),
        ("bob", "4", "completed", "faithfulness"),
    ):
        store.records[owner, experiment_id] = ExperimentRecord(
            experiment_id,
            state,
            ExperimentParameters(metric, "max_iterations", 2, 1),
            now,
        )

    def fetch(query="", owner="alice"):
        return client.get(f"/experiments{query}", headers=headers(owner)).json()

    filters = "?status=completed&target_metric=faithfulness&limit=1"
    first = fetch(f"{filters}&offset=0")
    second = fetch(f"{filters}&offset=1")
    assert [item["experiment_id"] for item in first["items"] + second["items"]] == [
        "3",
        "1",
    ]
    assert (first["total"], first["offset"], first["limit"]) == (2, 0, 1)
    assert (second["total"], second["offset"], second["limit"]) == (2, 1, 1)
    assert fetch(f"{filters}&skip=1") == second
    assert fetch(f"{filters}&offset=0&skip=1") == first
    assert [item["experiment_id"] for item in fetch()["items"]] == ["3", "2", "1"]
    assert fetch("?id=4") == {
        "items": [],
        "total": 0,
        "offset": 0,
        "skip": 0,
        "limit": 10,
    }
    assert fetch(f"{filters}&offset=0", owner="bob")["total"] == 1
    assert fetch("?id=4", owner="bob")["total"] == 1
    assert fetch(owner="bob")["total"] == 1


@pytest.mark.parametrize(
    "query",
    [
        "offset=-1",
        "offset=one",
        "skip=-1",
        "limit=0",
        "limit=-1",
        "limit=101",
        "status=unknown",
        "target_metric=unknown",
    ],
)
def test_history_rejects_bad_query_parameters(client, query):
    assert client.get(f"/experiments?{query}", headers=headers()).status_code == 422
