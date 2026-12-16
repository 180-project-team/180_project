import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from threading import Event, Lock

import pytest
from fastapi.testclient import TestClient

from app.api.dependencies.providers import (
    get_forward_store,
    get_user_store,
)
from app.common.llm import LLMService
from app.modules import optimization_pipeline
from app.modules.experiments import service as experiment_service
from app.modules.experiments.entities import ExperimentUnavailable, SkimProfile
from app.modules.inference import service
from app.modules.inference.entities import ForwardPage, ForwardStats
from app.modules.optimization_pipeline import PROJECT_ROOT
from run_server import create_app
from test_experiment_artifacts import FixturePublishedStore, publish_experiment
from test_experiments import (
    TEST_KEY,
    FixtureExperimentStore,
    FixtureUserStore,
    PipelineFixture,
    headers,
    launch,
)

REQUEST = {
    "version_id": "one:iteration_001",
    "question": "  What is the capital of France?  ",
}
PROFILE = SkimProfile(
    "fixture-model",
    "http://127.0.0.1:8001/v1",
    19,
    42,
    skim_revision="fixture-revision",
)


class FixtureStore(FixtureExperimentStore):
    def __init__(self):
        super().__init__()
        self.published = FixturePublishedStore()

    def add_published(self, experiment):
        key = (experiment.owner_id, experiment.record.experiment_id)
        self.published.records[key] = experiment
        self.records[key] = experiment.record

    def get_experiment(self, owner_id, experiment_id):
        return self.published.get_experiment(owner_id, experiment_id)

    def get_experiment_by_version(self, owner_id, version_id):
        return self.published.get_experiment_by_version(owner_id, version_id)


class FixtureHistory:
    def __init__(self):
        self.records = []
        self.attempts = []
        self.fail = False
        self.lock = Lock()

    def _check_availability(self):
        if self.fail:
            raise ExperimentUnavailable("private history failure")

    def save_call(self, call):
        with self.lock:
            self.attempts.append(call)
            self._check_availability()
            if not any(row.call_id == call.call_id for row in self.records):
                self.records.append(call)

    def list_calls(self, owner_id, *, version_id, status, skip, limit):
        with self.lock:
            self._check_availability()
            matches = [
                call
                for call in self.records
                if call.owner_id == owner_id
                and (version_id is None or call.version_id == version_id)
                and (status is None or call.status == status)
            ]
        matches.sort(key=lambda call: (call.created_at, call.call_id), reverse=True)
        return ForwardPage(tuple(matches[skip : skip + limit]), len(matches))

    def get_stats(self, owner_id):
        with self.lock:
            self._check_availability()
            calls = [call for call in self.records if call.owner_id == owner_id]
        durations = sorted(call.duration_ms for call in calls if call.status == "ok")

        def percentile(rank):
            if not durations:
                return None
            lower, remainder = divmod((len(durations) - 1) * rank, 100)
            if remainder == 0:
                return durations[lower]
            return (
                durations[lower]
                + (durations[lower + 1] - durations[lower]) * remainder / 100
            )

        return ForwardStats(
            count=len(calls),
            success_count=len(durations),
            error_count=len(calls) - len(durations),
            mean_ms=fmean(durations) if durations else None,
            p50_ms=percentile(50),
            p90_ms=percentile(90),
            p95_ms=percentile(95),
            p99_ms=percentile(99),
        )

    def delete_calls(self, owner_id):
        with self.lock:
            self._check_availability()
            count = len(self.records)
            self.records[:] = [
                call for call in self.records if call.owner_id != owner_id
            ]
            return count - len(self.records)


class FixtureAdapter:
    def __init__(self):
        self.arguments = []
        self.events = []
        self.ask_started = Event()
        self.allow_answer = Event()
        self.allow_answer.set()
        self.fail = None
        self.clock = 0.0

    def build(self, corpus, **kwargs):
        self.events.append("construct")
        self.clock += 1
        self.arguments.append((corpus, kwargs))
        if self.fail == "construct":
            raise RuntimeError("private constructor detail")
        return self

    def start(self):
        self.events.append("start")
        self.clock += 2
        if self.fail == "start":
            raise RuntimeError("private startup credential")
        if self.fail == "start_timeout":
            raise TimeoutError("private startup timeout")

    def ask(self, question):
        self.events.append(("ask", question))
        self.clock += 3
        self.ask_started.set()
        assert self.allow_answer.wait(timeout=10)
        if self.fail == "error_row":
            return {"error": "TimeoutError is mentioned in this untrusted error"}
        if self.fail == "ask_timeout":
            raise TimeoutError("private wait deadline")
        if self.fail == "invalid_answer":
            return {"answer": None}
        return {
            "answer": "Paris is the capital of France.",
            "trajectory": "private trace",
            "duration_ms": 2,
        }

    def stop(self):
        self.events.append("stop")
        self.clock += 4
        if self.fail == "stop":
            raise RuntimeError("private shutdown detail")


@pytest.fixture
def history():
    return FixtureHistory()


@pytest.fixture
def adapter(monkeypatch):
    fake = FixtureAdapter()
    monkeypatch.setattr(service, "SkimSearchAdapter", fake.build)
    return fake


@pytest.fixture
def environment(monkeypatch):
    # Experiment launch fixtures need paths on the same drive on Windows.
    runs = PROJECT_ROOT / "runs"
    runs.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=runs, prefix="forward-api-test-") as directory:
        root = Path(directory)
        artifacts = root / "artifacts"
        data = root / "data"
        data.mkdir()
        (data / "selected_documents.jsonl").write_text('{"id":"d"}\n', encoding="utf-8")
        (data / "selected_questions_expanded.jsonl").write_text(
            '{"id":"1","question":"One?","reference_answer":"One."}\n'
            '{"id":"2","question":"Two?","reference_answer":"Two."}\n',
            encoding="utf-8",
        )
        agent = root / "agent"
        (agent / "agent_search").mkdir(parents=True)
        (agent / "agent_search" / "__init__.py").touch()
        python = root / "skim-python"
        python.touch()
        settings = {
            "DATA_ROOT": str(data),
            "AGENT_ROOT": str(agent),
            "ARTIFACT_ROOT": str(artifacts),
            "SKIM_PYTHON": str(python),
            "SKIM_REVISION": PROFILE.skim_revision,
            "JWT_SECRET": TEST_KEY,
            "LLM_MODEL": PROFILE.model,
            "LLM_BASE_URL": PROFILE.api_base,
            "LLM_API_KEY": "fixture-model-key",
        }
        for key, value in settings.items():
            monkeypatch.setenv(key, value)
        monkeypatch.delenv("APP_MODE", raising=False)
        yield root


@pytest.fixture
def store(environment):
    store = FixtureStore()
    root = environment / "artifacts"
    for experiment_id, owner in (("one", "alice"), ("other", "bob")):
        experiment = replace(
            publish_experiment(root, experiment_id, owner), skim_profile=PROFILE
        )
        work = root / experiment.work_dir
        (work / "inputs" / "corpus.jsonl").write_text(
            '{"id":"snapshot"}\n', encoding="utf-8"
        )
        (work / "skim_indexes").mkdir()
        for version in experiment.versions:
            (root / version.result.agent_path / "agent_search" / "__init__.py").touch()
        store.add_published(experiment)
    return store


@pytest.fixture
def app(store, history, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("A forward request started an optimization or a model client")

    monkeypatch.setattr(optimization_pipeline, "run_pipeline", unexpected)
    monkeypatch.setattr(LLMService, "start", unexpected)
    application = create_app(experiment_store_factory=lambda: store)
    application.dependency_overrides[get_user_store] = FixtureUserStore
    application.dependency_overrides[get_forward_store] = lambda: history
    return application


@pytest.fixture
def client(app, adapter):
    with TestClient(app) as test_client:
        try:
            yield test_client
        finally:
            adapter.allow_answer.set()


def forward(client, body=REQUEST):
    return client.post("/forward", headers=headers(), json=body)


@pytest.mark.parametrize("version_key", ["baseline", "iteration_001", "iteration_002"])
def test_forward_selects_physical_version_and_stores_the_agent_answer(
    client,
    environment,
    adapter,
    history,
    monkeypatch,
    version_key,
):
    monkeypatch.setattr(service, "perf_counter", lambda: adapter.clock)
    version_id = f"one:{version_key}"
    response = forward(client, REQUEST | {"version_id": version_id})
    assert response.status_code == 200
    body = response.json()
    assert body == {
        "call_id": history.records[0].call_id,
        "version_id": version_id,
        "answer": "Paris is the capital of France.",
        "duration_ms": 10_000.0,
    }
    [stored] = history.records
    assert (
        stored.owner_id,
        stored.version_id,
        stored.question,
        stored.status,
        stored.error,
    ) == (
        "alice",
        version_id,
        "What is the capital of France?",
        "ok",
        None,
    )
    assert stored.answer == body["answer"] and stored.duration_ms == body["duration_ms"]
    assert stored.created_at.utcoffset().total_seconds() == 0
    path = (environment / "artifacts/work-one").resolve()
    [(corpus, kwargs)] = adapter.arguments
    assert corpus == path / "inputs/corpus.jsonl"
    assert kwargs == {
        "agent_path": path / version_key / "agent",
        "index_dir": path / "skim_indexes",
        "python": (environment / "skim-python").absolute(),
        "strategy": "sieve_bm25",
        "model": PROFILE.model,
        "api_base": PROFILE.api_base,
        "api_key": "fixture-model-key",
        "max_steps": 19,
        "question_timeout": 42,
    }
    assert adapter.events == ["construct", "start", ("ask", stored.question), "stop"]


def test_history_write_is_outside_run_duration(client, adapter, history, monkeypatch):
    monkeypatch.setattr(service, "perf_counter", lambda: adapter.clock)
    save_call = history.save_call

    def slow_write(call):
        adapter.clock += 50
        save_call(call)

    monkeypatch.setattr(history, "save_call", slow_write)
    assert forward(client).json()["duration_ms"] == 10_000
    assert adapter.clock == 60


def test_forward_runs_real_skim_worker_offline(
    app, environment, store, history, monkeypatch
):
    experiment = store.published.records["alice", "one"]
    rejected = experiment.versions[2]
    package = environment / "artifacts" / rejected.result.agent_path / "agent_search"
    expected_source = """
from pathlib import Path

def as_units(documents):
    return documents

class FixtureAgent:
    def index(self, units):
        assert units == [{"id": "snapshot"}]

    def search(self, question, k):
        assert k == 10
        self.last_trajectory_meta = {
            "final_answer": f"Offline rejected version: {question}",
            "trajectory": ["private test trace"],
            "stopped": "done",
        }
        return []

def build_agent(strategy, *, model, backend, api_base, max_steps, index_root):
    assert strategy == "sieve_bm25" and backend == "api"
    assert model == "fixture-model" and api_base == "http://127.0.0.1:8001/v1"
    assert max_steps == 19 and Path(index_root).name == "skim_indexes"
    return FixtureAgent()
"""
    source = package / "__init__.py"
    source.write_text(expected_source, encoding="utf-8")
    monkeypatch.setenv("SKIM_PYTHON", sys.executable)

    with TestClient(app) as client:
        response = forward(client, REQUEST | {"version_id": rejected.version_id})

    assert response.status_code == 200
    [stored] = history.records
    assert response.json() == {
        "call_id": stored.call_id,
        "version_id": rejected.version_id,
        "answer": "Offline rejected version: What is the capital of France?",
        "duration_ms": stored.duration_ms,
    }
    assert stored.duration_ms > 0
    assert source.read_text(encoding="utf-8") == expected_source
    assert "private test trace" not in response.text


@pytest.mark.parametrize("token_headers", [{}, {"Authorization": "Bearer invalid"}])
def test_forward_requires_valid_jwt(client, history, adapter, token_headers):
    response = client.post("/forward", json=REQUEST, headers=token_headers)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert not history.attempts and not adapter.events


@pytest.mark.parametrize("version_id", ["missing", "other:baseline"])
def test_forward_does_not_disclose_unknown_or_foreign_versions(
    client, history, adapter, version_id
):
    response = forward(client, REQUEST | {"version_id": version_id})
    assert response.status_code == 404
    assert response.json() == {"detail": "Experiment or version not found"}
    assert not history.attempts and not adapter.events


@pytest.mark.parametrize(
    "body",
    [
        {"version_id": "one:baseline"},
        {"question": "hello"},
        REQUEST | {"version_id": "  "},
        REQUEST | {"question": ""},
        REQUEST | {"question": " \t\n "},
        REQUEST | {"question": "x" * 4097},
        REQUEST | {"question": 123},
        *(
            REQUEST | {name: "private input"}
            for name in (
                "user_id",
                "agent_path",
                "corpus_path",
                "index_dir",
                "skim_python",
                "model",
                "api_base",
                "api_key",
                "max_steps",
                "question_timeout",
            )
        ),
    ],
)
def test_forward_validates_input_before_launch(client, history, adapter, body):
    response = forward(client, body)
    assert response.status_code == 422
    assert "private input" not in response.text
    assert not history.attempts and not adapter.events


def test_forward_without_history_adapter_returns_503_before_launch(
    client, history, adapter
):
    client.app.dependency_overrides[get_forward_store] = lambda: None
    assert forward(client).status_code == 503
    assert not history.attempts and not adapter.events


@pytest.mark.parametrize(
    ("model", "endpoint"),
    [
        ("gpt-4o-mini", "http://127.0.0.1:8001/v1"),
        ("gemini-2.5-flash", "https://openrouter.ai/api/v1"),
    ],
)
def test_incompatible_model_never_reaches_experiment_or_forward_worker(
    client, store, adapter, history, monkeypatch, model, endpoint
):
    experiment = store.published.records["alice", "one"]
    profile = replace(PROFILE, model=model, api_base=endpoint)
    store.add_published(replace(experiment, skim_profile=profile))
    monkeypatch.setenv("LLM_MODEL", model)
    monkeypatch.setenv("LLM_BASE_URL", endpoint)

    for response in (launch(client), forward(client)):
        assert response.status_code == 503
        assert (
            endpoint not in response.text and "fixture-model-key" not in response.text
        )
    assert not store.events and not adapter.events and not history.attempts


def test_heavy_routes_are_unavailable_until_startup_recovery_succeeds(
    app, store, adapter, history, monkeypatch
):
    recovery = store.fail_interrupted

    def unavailable():
        assert app.state.experiment_executor is None
        raise ExperimentUnavailable("private database connection detail")

    with monkeypatch.context() as settings:
        settings.setattr(store, "fail_interrupted", unavailable)
        with TestClient(app) as degraded:
            for response in (launch(degraded), forward(degraded)):
                assert response.status_code == 503
                assert "private database connection detail" not in response.text
            assert degraded.get("/info").status_code == 200
            assert degraded.get("/experiments", headers=headers()).status_code == 200
    assert not store.events and not adapter.events and not history.attempts

    def recover():
        assert app.state.experiment_executor is None
        recovery()

    monkeypatch.setattr(store, "fail_interrupted", recover)
    with TestClient(app) as restarted:
        assert forward(restarted).status_code == 200


@pytest.mark.parametrize(
    "kind", ["profile", "unpublished_version", "model", "endpoint", "revision"]
)
def test_forward_rejects_an_unavailable_or_incompatible_version(
    client,
    store,
    history,
    adapter,
    monkeypatch,
    kind,
):
    experiment = store.published.records["alice", "one"]
    if kind == "profile":
        store.add_published(replace(experiment, skim_profile=None))
    elif kind == "unpublished_version":
        item = experiment.versions[1]
        item = replace(item, result=replace(item.result, evaluation_summary_path=None))
        store.add_published(
            replace(
                experiment,
                versions=(experiment.versions[0], item, experiment.versions[2]),
            )
        )
    elif kind == "model":
        monkeypatch.setenv("LLM_MODEL", "different-model")
    elif kind == "endpoint":
        monkeypatch.setenv("LLM_BASE_URL", "http://localhost:3000/v1")
    else:
        monkeypatch.setenv("SKIM_REVISION", "different-revision")

    assert forward(client).status_code == 409
    assert not history.attempts and not adapter.events


def test_forward_with_missing_trusted_python_returns_503(
    client, history, adapter, monkeypatch
):
    monkeypatch.delenv("SKIM_PYTHON")
    assert forward(client).status_code == 503
    assert not history.attempts and not adapter.events


@pytest.mark.parametrize(
    ("failure", "status_code", "error"),
    [
        ("start", 502, "agent_failed"),
        ("start_timeout", 504, "agent_timeout"),
        ("error_row", 502, "agent_failed"),
        ("ask_timeout", 504, "agent_timeout"),
        ("invalid_answer", 502, "agent_failed"),
        ("stop", 502, "agent_failed"),
    ],
)
def test_forward_records_failed_execution_and_releases_slot(
    client,
    adapter,
    history,
    caplog,
    failure,
    status_code,
    error,
):
    adapter.fail = failure
    response = forward(client)
    assert response.status_code == status_code
    assert "private" not in response.text
    assert "private" not in caplog.text
    [stored] = history.records
    assert (stored.status, stored.error, stored.answer) == ("error", error, None)
    assert adapter.events[-1] == "stop"
    adapter.fail = None
    assert forward(client).status_code == 200


def test_adapter_construction_failure_has_no_history(client, adapter, history):
    adapter.fail = "construct"
    assert forward(client).status_code == 502
    assert adapter.events == ["construct"]
    assert not history.attempts


def test_history_failure_does_not_repeat_the_agent_call(client, history, adapter):
    history.fail = True
    response = forward(client)
    assert response.status_code == 503
    [attempt] = history.attempts
    assert attempt.call_id and attempt.status == "ok" and not history.records
    assert adapter.events == [
        "construct",
        "start",
        ("ask", REQUEST["question"].strip()),
        "stop",
    ]
    assert "private history failure" not in response.text


@pytest.mark.parametrize(
    "artifact", ["agent", "final_agent", "corpus", "index", "summary"]
)
def test_forward_rejects_bad_artifact_paths_before_start(
    client,
    store,
    environment,
    history,
    adapter,
    artifact,
):
    experiment = store.published.records["alice", "one"]
    root = environment / "artifacts/work-one"
    if artifact in ("agent", "final_agent"):
        item = experiment.versions[1]
        wrong_path = (
            "work-other/baseline/agent"
            if artifact == "agent"
            else "work-one/final_agent"
        )
        store.add_published(
            replace(
                experiment,
                versions=(
                    experiment.versions[0],
                    replace(item, result=replace(item.result, agent_path=wrong_path)),
                    experiment.versions[2],
                ),
            )
        )
    elif artifact == "corpus":
        (root / "inputs/corpus.jsonl").unlink()
    elif artifact == "summary":
        ref = experiment.versions[1].result.evaluation_summary_path
        (environment / "artifacts" / ref).unlink()
    else:
        (root / "skim_indexes").rmdir()

    response = forward(client)
    assert response.status_code == 500
    assert response.json() == {"detail": "Published artifacts are invalid"}
    assert not adapter.events and not history.attempts


@pytest.mark.skipif(os.name != "nt", reason="Windows junction")
@pytest.mark.parametrize("directory", ["skim_indexes", "iteration_001/agent"])
def test_nested_artifact_junction_is_rejected(
    client, environment, history, adapter, directory
):
    from _winapi import CreateJunction

    outside = environment / "outside"
    outside.mkdir()
    junction = environment / "artifacts/work-one" / directory / "foreign"
    try:
        CreateJunction(str(outside), str(junction))
    except OSError:
        pytest.skip("Directory junctions are unavailable")
    try:
        assert forward(client).status_code == 500
        assert not adapter.events and not history.attempts
    finally:
        junction.rmdir()


def test_active_forward_blocks_both_heavy_routes_but_preserves_reads(
    client, adapter, history, store
):
    adapter.allow_answer.clear()
    with ThreadPoolExecutor(max_workers=1) as callers:
        active = callers.submit(forward, client)
        try:
            assert adapter.ask_started.wait(timeout=5)
            assert forward(client).status_code == 409
            assert launch(client).status_code == 409
            assert client.get("/experiments", headers=headers()).status_code == 200
            assert (
                client.get("/experiments/one/metrics", headers=headers()).status_code
                == 200
            )
            assert not history.attempts and not store.events
        finally:
            adapter.allow_answer.set()
        assert active.result(timeout=5).status_code == 200
    assert len(history.records) == 1


def test_active_experiment_blocks_forward(client, adapter, history, store, monkeypatch):
    fake = PipelineFixture(store)
    fake.unblock.clear()
    monkeypatch.setattr(optimization_pipeline, "run_pipeline", fake.run)
    monkeypatch.setattr(experiment_service, "LLMService", fake.llm)
    try:
        pending = launch(client)
        assert pending.status_code == 202
        assert fake.started.wait(timeout=5)
        assert forward(client).status_code == 409
        assert not history.attempts and not adapter.events
    finally:
        fake.unblock.set()
    result = store.wait_for_finish(pending.json()["experiment_id"])
    assert result.status == "completed"


def test_shutdown_drains_forward_before_releasing_executor(client, adapter, history):
    adapter.allow_answer.clear()
    stopping = Event()
    executor = client.app.state.experiment_executor

    def shutdown():
        executor.stop_accepting()
        stopping.set()
        executor.shutdown()

    with ThreadPoolExecutor(max_workers=2) as callers:
        active = callers.submit(forward, client)
        try:
            assert adapter.ask_started.wait(timeout=5)
            closing = callers.submit(shutdown)
            assert stopping.wait(timeout=5)
            assert forward(client).status_code == 503
            assert not closing.done()
        finally:
            adapter.allow_answer.set()
        assert active.result(timeout=5).status_code == 200
        closing.result(timeout=5)
    assert adapter.events[-1] == "stop" and len(history.records) == 1


def test_openapi_documents_forward_contract(client):
    data = client.get("/openapi.json").json()
    operation = data["paths"]["/forward"]["post"]
    assert operation["tags"] == ["Запуск агента"] and operation["security"]
    assert set(operation["responses"]) == {
        "200",
        "401",
        "404",
        "409",
        "422",
        "502",
        "503",
        "504",
        "500",
    }
    schema = data["components"]["schemas"]["ForwardRequest"]
    assert schema["required"] == ["version_id", "question"]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["question"]["maxLength"] == 4096
