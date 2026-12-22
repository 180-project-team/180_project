from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from app.api.dependencies.providers import get_forward_store, get_user_store
from app.modules.auth.service import UserAccount, password_hash
from app.modules.inference import service
from app.modules.inference.entities import ForwardCall
from test_auth import ALICE_PASSWORD, FixtureUserStore, login
from test_experiments import headers
from test_forward import REQUEST, forward
from test_forward import adapter as adapter
from test_forward import app as app
from test_forward import client as client
from test_forward import environment as environment
from test_forward import history as history
from test_forward import store as store

CREATED_AT = datetime(2026, 12, 16, 9, tzinfo=UTC)
EMPTY_HISTORY = {"items": [], "total": 0, "offset": 0, "skip": 0, "limit": 10}
EMPTY_STATS = {
    "count": 0,
    "success_count": 0,
    "error_count": 0,
    "mean_ms": None,
    "p50_ms": None,
    "p90_ms": None,
    "p95_ms": None,
    "p99_ms": None,
}
HISTORY_OPERATIONS = [("GET", "/history"), ("GET", "/stats"), ("DELETE", "/history")]


def saved_call(
    call_id="call-1",
    *,
    owner="alice",
    version_id="one:baseline",
    duration_ms=1000.0,
    status="ok",
    created_at=CREATED_AT,
):
    return ForwardCall(
        call_id=call_id,
        owner_id=owner,
        version_id=version_id,
        question="What is the capital of France?",
        answer="Paris." if status == "ok" else None,
        duration_ms=duration_ms,
        status=status,
        error="agent_failed" if status == "error" else None,
        created_at=created_at,
    )


def get_history(client, owner="alice", **params):
    response = client.get("/history", headers=headers(owner), params=params)
    assert response.status_code == 200
    return response.json()


def get_stats(client, owner="alice"):
    response = client.get("/stats", headers=headers(owner))
    assert response.status_code == 200
    return response.json()


def test_offline_login_forward_history_stats_and_delete(client, adapter, monkeypatch):
    account = UserAccount("alice", "alice", password_hash.hash(ALICE_PASSWORD))
    monkeypatch.setitem(
        client.app.dependency_overrides,
        get_user_store,
        lambda: FixtureUserStore([account]),
    )
    monkeypatch.setattr(service, "perf_counter", lambda: adapter.clock)
    auth = login(client)
    assert auth.status_code == 200
    token_headers = {"Authorization": f"Bearer {auth.json()['access_token']}"}

    forward_response = client.post("/forward", headers=token_headers, json=REQUEST)
    assert forward_response.status_code == 200
    result = forward_response.json()
    assert result["duration_ms"] == 10_000.0
    assert result["answer"] == "Paris is the capital of France."
    events = adapter.events.copy()

    page_response = client.get("/history", headers=token_headers)
    assert page_response.status_code == 200
    page = page_response.json()
    [item] = page["items"]
    assert page == EMPTY_HISTORY | {"items": [item], "total": 1}
    created_at = datetime.fromisoformat(item.pop("created_at"))
    assert created_at.utcoffset() == timedelta(0)
    assert item == result | {
        "question": REQUEST["question"].strip(),
        "status": "ok",
        "error": None,
    }

    stats_response = client.get("/stats", headers=token_headers)
    assert stats_response.status_code == 200
    assert stats_response.json() == EMPTY_STATS | {
        "count": 1,
        "success_count": 1,
        **dict.fromkeys(("mean_ms", "p50_ms", "p90_ms", "p95_ms", "p99_ms"), 10_000.0),
    }

    delete = client.delete("/history", headers=token_headers)
    assert delete.status_code == 204 and delete.content == b""
    assert "content-type" not in delete.headers
    assert client.get("/history", headers=token_headers).json() == EMPTY_HISTORY
    assert client.get("/stats", headers=token_headers).json() == EMPTY_STATS
    assert adapter.events == events


def test_history_includes_safe_failed_forward(client, adapter):
    adapter.fail = "ask_timeout"
    assert forward(client).status_code == 504

    [item] = get_history(client, status="error")["items"]
    assert set(item) == {
        "call_id",
        "version_id",
        "question",
        "answer",
        "duration_ms",
        "status",
        "error",
        "created_at",
    }
    assert item["question"] == REQUEST["question"].strip()
    assert (item["status"], item["answer"], item["error"]) == (
        "error",
        None,
        "agent_timeout",
    )
    assert item["duration_ms"] >= 0


def test_history_filters_and_paginates_in_storage(client, history, monkeypatch):
    for call in (
        saved_call("call-1", status="error"),
        saved_call("call-2", status="error"),
        saved_call(
            "call-3", status="error", created_at=CREATED_AT + timedelta(seconds=1)
        ),
        saved_call("call-4"),
        saved_call("call-5", version_id="one:iteration_001", status="error"),
        saved_call("call-6", owner="bob", status="error"),
    ):
        history.save_call(call)

    def page_ids(**params):
        response = get_history(client, **params)
        return [call["call_id"] for call in response["items"]], response["total"]

    assert page_ids() == (["call-3", "call-5", "call-4", "call-2", "call-1"], 5)
    assert page_ids(version_id="one:baseline") == (
        ["call-3", "call-4", "call-2", "call-1"],
        4,
    )
    assert page_ids(status="error") == (["call-3", "call-5", "call-2", "call-1"], 4)

    list_calls = history.list_calls
    storage_calls = []

    def record_query(owner_id, **kwargs):
        storage_calls.append((owner_id, kwargs))
        return list_calls(owner_id, **kwargs)

    monkeypatch.setattr(history, "list_calls", record_query)
    filters = {"version_id": "one:baseline", "status": "error", "limit": 2}
    first = get_history(client, **filters, offset=0)
    second = get_history(client, **filters, offset=2)
    assert [call["call_id"] for call in first["items"] + second["items"]] == [
        "call-3",
        "call-2",
        "call-1",
    ]
    assert (first["total"], first["offset"], first["limit"]) == (3, 0, 2)
    assert (second["total"], second["offset"], second["limit"]) == (3, 2, 2)
    assert storage_calls == [
        ("alice", filters | {"skip": 0}),
        ("alice", filters | {"skip": 2}),
    ]
    assert get_history(client, **filters, skip=2) == second
    assert get_history(client, **filters, offset=0, skip=2) == first
    assert page_ids(**filters, offset=100) == ([], 3)


def test_history_and_stats_isolate_two_users(client, history, store, monkeypatch):
    history.save_call(saved_call("alice-1"))
    history.save_call(
        saved_call(
            "bob-1", owner="bob", version_id="other:baseline", duration_ms=4000.0
        )
    )

    def unexpected_version_lookup(*args):
        pytest.fail("A history filter looked up a physical version")

    monkeypatch.setattr(store, "get_experiment_by_version", unexpected_version_lookup)
    assert [call["call_id"] for call in get_history(client)["items"]] == ["alice-1"]
    assert [call["call_id"] for call in get_history(client, "bob")["items"]] == [
        "bob-1"
    ]
    assert get_history(client, version_id="other:baseline") == EMPTY_HISTORY
    assert get_history(client, version_id="unknown") == EMPTY_HISTORY
    assert get_stats(client)["mean_ms"] == 1000.0
    assert get_stats(client, "bob")["mean_ms"] == 4000.0


@pytest.mark.parametrize(
    "params",
    [
        {"version_id": ""},
        {"version_id": "one/baseline"},
        {"status": "private-filter"},
        {"offset": -1},
        {"offset": "one"},
        {"skip": -1},
        {"skip": "one"},
        {"limit": 0},
        {"limit": -1},
        {"limit": 101},
        {"limit": "1.5"},
    ],
)
def test_history_rejects_invalid_filters_and_pagination(client, params):
    response = client.get("/history", headers=headers(), params=params)
    assert response.status_code == 422
    [error] = response.json()["detail"]
    assert error["loc"] == ["query", next(iter(params))]
    assert "input" not in error


@pytest.mark.parametrize(
    ("ok_durations", "error_count", "expected_latencies"),
    [
        ((), 0, (None, None, None, None, None)),
        ((), 2, (None, None, None, None, None)),
        ((1250.5,), 0, (1250.5, 1250.5, 1250.5, 1250.5, 1250.5)),
        ((0.0, 1000.0), 0, (500.0, 500.0, 900.0, 950.0, 990.0)),
        ((1000, 2000, 3000, 4000, 5000), 1, (3000, 3000, 4600, 4800, 4960)),
    ],
)
def test_stats_uses_continuous_percentiles_of_successful_calls_only(
    client, history, ok_durations, error_count, expected_latencies
):
    for i, duration in enumerate(ok_durations):
        history.save_call(saved_call(f"ok-{i}", duration_ms=duration))
    for i in range(error_count):
        history.save_call(saved_call(f"error-{i}", duration_ms=10_000, status="error"))
    mean, p50, p90, p95, p99 = expected_latencies
    assert get_stats(client) == {
        "count": len(ok_durations) + error_count,
        "success_count": len(ok_durations),
        "error_count": error_count,
        "mean_ms": mean,
        "p50_ms": p50,
        "p90_ms": p90,
        "p95_ms": p95,
        "p99_ms": p99,
    }


@pytest.mark.parametrize("nonfinite", [float("nan"), float("inf"), float("-inf")])
def test_stats_never_serializes_invalid_nonfinite_aggregates(
    app, history, monkeypatch, nonfinite
):
    stats = replace(history.get_stats("alice"), mean_ms=nonfinite, p99_ms=nonfinite)
    monkeypatch.setattr(history, "get_stats", lambda owner_id: stats)
    with TestClient(app, raise_server_exceptions=False) as test_client:
        response = test_client.get("/stats", headers=headers())
    assert response.status_code == 500
    assert response.text == "Internal Server Error"


@pytest.mark.parametrize(("method", "path"), HISTORY_OPERATIONS)
@pytest.mark.parametrize("token_headers", [{}, {"Authorization": "Bearer invalid"}])
def test_history_operations_require_valid_jwt(
    client, history, method, path, token_headers
):
    history.save_call(saved_call())
    response = client.request(method, path, headers=token_headers)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert len(history.records) == 1


@pytest.mark.parametrize(("method", "path"), HISTORY_OPERATIONS)
@pytest.mark.parametrize("unavailable", ["provider", "operation"])
def test_history_operations_return_503_if_store_is_unavailable(
    client, history, monkeypatch, method, path, unavailable
):
    if unavailable == "provider":
        monkeypatch.delitem(client.app.dependency_overrides, get_forward_store)
    else:
        history.fail = True
    response = client.request(method, path, headers=headers())
    assert response.status_code == 503
    assert response.json() == {"detail": "Experiment service unavailable"}


@pytest.mark.parametrize(("method", "path"), HISTORY_OPERATIONS)
def test_unexpected_store_errors_are_private(app, history, monkeypatch, method, path):
    def fail(*args, **kwargs):
        raise RuntimeError("private storage details")

    for operation in ("list_calls", "get_stats", "delete_calls"):
        monkeypatch.setattr(history, operation, fail)
    with TestClient(app, raise_server_exceptions=False) as test_client:
        response = test_client.request(method, path, headers=headers())
    assert response.status_code == 500
    assert response.text == "Internal Server Error"


def test_delete_is_idempotent_and_preserves_other_users_and_experiments(
    client, history, store, environment, monkeypatch
):
    history.save_call(saved_call("alice-1"))
    bob_call = saved_call("bob-1", owner="bob", version_id="other:baseline")
    history.save_call(bob_call)
    experiments_before = store.published.records.copy()
    physical_paths = [
        environment / "artifacts" / version.result.agent_path
        for experiment in experiments_before.values()
        for version in experiment.versions
    ]

    def unexpected_execution(*args, **kwargs):
        pytest.fail("A history operation attempted to start heavy work")

    executor = client.app.state.experiment_executor
    monkeypatch.setattr(executor, "reserve", unexpected_execution)
    monkeypatch.setattr(service, "AgentRunner", unexpected_execution)

    for _ in range(2):
        response = client.request(
            "DELETE",
            "/history",
            headers=headers(),
            params={"user_id": "bob"},
            json={"user_id": "bob"},
        )
        assert response.status_code == 204 and response.content == b""

    assert get_history(client) == EMPTY_HISTORY
    assert get_stats(client) == EMPTY_STATS
    assert [call["call_id"] for call in get_history(client, "bob")["items"]] == [
        "bob-1"
    ]
    assert get_stats(client, "bob")["count"] == 1
    assert store.published.records == experiments_before
    assert all(path.is_dir() for path in physical_paths)
    assert client.get("/experiments/one/metrics", headers=headers()).status_code == 200


def test_active_forward_can_add_new_history_after_delete(client, history, adapter):
    history.save_call(saved_call("old"))
    adapter.allow_answer.clear()
    with ThreadPoolExecutor(max_workers=1) as callers:
        running = callers.submit(forward, client)
        try:
            assert adapter.ask_started.wait(timeout=5)
            assert get_history(client)["total"] == 1
            assert get_stats(client)["count"] == 1
            assert client.delete("/history", headers=headers()).status_code == 204
            assert get_history(client) == EMPTY_HISTORY
            assert get_stats(client) == EMPTY_STATS
        finally:
            adapter.allow_answer.set()
        response = running.result(timeout=5)
    assert response.status_code == 200
    [item] = get_history(client)["items"]
    assert item["call_id"] == response.json()["call_id"]
    assert get_stats(client)["count"] == 1


def test_openapi_documents_history_and_statistics(client):
    spec = client.get("/openapi.json").json()
    for method, path in HISTORY_OPERATIONS:
        operation = spec["paths"][path][method.lower()]
        assert operation["tags"] == ["Запуск агента"]
        assert operation["security"] == [{"OAuth2PasswordBearer": []}]

    history_schema = spec["paths"]["/history"]["get"]
    params = {param["name"]: param for param in history_schema["parameters"]}
    assert params.keys() == {"version_id", "status", "offset", "skip", "limit"}
    assert params["status"]["schema"]["anyOf"][0]["enum"] == ["ok", "error"]
    assert params["offset"]["schema"]["anyOf"][0]["minimum"] == 0
    assert params["skip"]["deprecated"] is True
    limit = params["limit"]["schema"]
    assert (limit["default"], limit["minimum"], limit["maximum"]) == (10, 1, 100)
    page_schema = spec["components"]["schemas"]["ForwardHistoryResponse"]["properties"]
    assert page_schema["offset"]["minimum"] == 0
    assert page_schema["skip"]["deprecated"] is True
    assert history_schema["responses"].keys() == {"200", "401", "422", "503"}

    stats_schema = spec["paths"]["/stats"]["get"]
    assert stats_schema["responses"].keys() == {"200", "401", "503"}
    assert "percentile_cont" in stats_schema["description"]
    assert "null" in stats_schema["description"]

    delete_schema = spec["paths"]["/history"]["delete"]
    assert delete_schema["responses"].keys() == {"204", "401", "503"}
    assert "content" not in delete_schema["responses"]["204"]
    assert "requestBody" not in delete_schema and "parameters" not in delete_schema
