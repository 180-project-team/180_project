import asyncio
import json
import os
from dataclasses import replace
from datetime import UTC, datetime
from io import BytesIO
from zipfile import ZipFile

import pytest
from fastapi.testclient import TestClient

from app.api.dependencies.providers import get_experiment_store, get_user_store
from app.api.endpoints.experiments.router import TemporaryArchiveResponse
from app.common.llm import LLMService
from app.common.metrics import METRIC_NAMES
from app.modules import optimization_pipeline
from app.modules.evaluator.evaluator import Evaluator
from app.modules.evaluator.report import write_evaluation_report
from app.modules.experiments import artifacts
from app.modules.experiments.entities import (
    ExperimentParameters,
    ExperimentRecord,
    ExperimentUnavailable,
    StoredExperiment,
    StoredVersion,
)
from app.modules.experiments.results import project_result
from app.modules.optimizer import PromptOptimizer
from app.modules.optimizer.skim import SKIM_PROMPT
from app.modules.orchestrator.entities import (
    BaselineState,
    ExperimentConfig,
    ExperimentState,
    FinalState,
    IterationState,
)
from app.modules.orchestrator.storage import write_experiment_state
from app.modules.runner import AgentRunner
from run_server import create_app
from test_experiments import TEST_KEY, FixtureUserStore, headers


class FixturePublishedStore:
    def __init__(self):
        self.records = {}

    def get_experiment(self, owner_id, experiment_id):
        return self.records.get((owner_id, experiment_id))

    def get_experiment_by_version(self, owner_id, version_id):
        return next(
            (
                experiment
                for (owner, _), experiment in self.records.items()
                if owner == owner_id
                and any(item.version_id == version_id for item in experiment.versions)
            ),
            None,
        )


def publish_evaluation(work_dir, name, mean):
    root = work_dir / name
    for subdir in ("agent", "runner", "evaluator"):
        (root / subdir).mkdir(parents=True)
    prompt = root / "agent" / SKIM_PROMPT
    prompt.parent.mkdir(parents=True)
    prompt.write_text(f"Prompt of {name}.\n", encoding="utf-8")
    (root / "runner" / "results.jsonl").write_text("{}\n", encoding="utf-8")
    rows = [
        {
            "id": str(number),
            "status": "ok",
            **dict.fromkeys(METRIC_NAMES, mean),
            "faithfulness": None,
        }
        for number in (1, 2)
    ]
    write_evaluation_report(root / "evaluator", rows)
    return {
        "agent_path": root / "agent",
        "runner_results_path": root / "runner" / "results.jsonl",
        "evaluation_results_path": root / "evaluator" / "results.jsonl",
        "evaluation_summary_path": root / "evaluator" / "summary.json",
        "target_metric_value": mean,
    }


def publish_experiment(root, experiment_id, owner, *, baseline_only=False):
    work = root / f"work-{experiment_id}"
    (work / "inputs").mkdir(parents=True)
    (work / "inputs" / "evaluation_dataset.jsonl").write_text(
        "".join(
            json.dumps({"id": str(n), "question": f"Question {n}?"}) + "\n"
            for n in (1, 2)
        ),
        encoding="utf-8",
    )
    baseline = BaselineState(**publish_evaluation(work, "baseline", 0.25))
    config = ExperimentConfig(
        agent_path=work / "baseline" / "agent",
        evaluation_dataset_path=work / "inputs" / "evaluation_dataset.jsonl",
        final_agent_dir=work / "final_agent",
        optimizer_type="prompt",
        stopping_mode="max_iterations",
        target_metric="fact_recall",
        max_iterations=3,
    )
    state = ExperimentState(config=config, status="completed", baseline=baseline)
    winner = baseline
    if not baseline_only:
        accepted = IterationState(
            iteration=1,
            parent_agent_path=baseline.agent_path,
            status="completed",
            accepted=True,
            optimizer_status="proposed",
            improvement=0.5,
            **publish_evaluation(work, "iteration_001", 0.75),
        )
        rejected = IterationState(
            iteration=2,
            parent_agent_path=accepted.agent_path,
            status="completed",
            accepted=False,
            optimizer_status="proposed",
            improvement=-0.25,
            **publish_evaluation(work, "iteration_002", 0.5),
        )
        state.iterations.extend((accepted, rejected))
        winner = accepted
    state.iterations.append(
        IterationState(
            iteration=len(state.iterations) + 1,
            parent_agent_path=winner.agent_path,
            status="completed",
            accepted=False,
            optimizer_status="skipped",
        )
    )
    state.iteration = len(state.iterations)
    state.current_accepted_agent_path = winner.agent_path
    state.final = FinalState(config.final_agent_dir, winner.target_metric_value)
    final = config.final_agent_dir
    (final / SKIM_PROMPT).parent.mkdir(parents=True)
    (final / SKIM_PROMPT).write_bytes((winner.agent_path / SKIM_PROMPT).read_bytes())
    for name in ("README.md", "LICENSE", "pyproject.toml", "agent_search/__init__.py"):
        (final / name).write_text("package file", encoding="utf-8")
    report_path = work / "experiment.json"
    write_experiment_state(state, report_path, root)
    result = project_result(state, work, root)
    id_for = {v.key: f"{experiment_id}:{v.key}" for v in result.versions}
    return StoredExperiment(
        owner_id=owner,
        record=ExperimentRecord(
            experiment_id,
            "completed",
            ExperimentParameters("fact_recall", "max_iterations", 2, 3),
            datetime.now(UTC),
            final_version_id=id_for[result.final_version_key],
        ),
        work_dir=work.name,
        versions=tuple(
            StoredVersion(id_for[v.key], id_for.get(v.parent_key), v)
            for v in result.versions
        ),
        report_path=result.report_path,
        final_agent_path=result.final_agent_path,
    )


@pytest.fixture
def published(tmp_path, monkeypatch):
    root = tmp_path / "artifacts"
    tmp = tmp_path / "archives"
    root.mkdir()
    tmp.mkdir()
    monkeypatch.setenv("ARTIFACT_ROOT", str(root))
    monkeypatch.setenv("JWT_SECRET", TEST_KEY)
    monkeypatch.delenv("APP_MODE", raising=False)
    monkeypatch.setattr(artifacts, "gettempdir", lambda: str(tmp))

    def unexpected(*args, **kwargs):
        pytest.fail("A published-result GET started a research component")

    monkeypatch.setattr(optimization_pipeline, "run_pipeline", unexpected)
    monkeypatch.setattr(AgentRunner, "run", unexpected)
    monkeypatch.setattr(Evaluator, "evaluate", unexpected)
    monkeypatch.setattr(PromptOptimizer, "optimize", unexpected)
    monkeypatch.setattr(LLMService, "start", unexpected)
    store = FixturePublishedStore()
    for experiment_id, owner, baseline_only in (
        ("one", "alice", False),
        ("two", "alice", True),
        ("other", "bob", True),
    ):
        store.records[owner, experiment_id] = publish_experiment(
            root, experiment_id, owner, baseline_only=baseline_only
        )
    return store, root, tmp


@pytest.fixture
def client(published):
    store, _, _ = published
    app = create_app()
    app.dependency_overrides[get_user_store] = FixtureUserStore
    app.dependency_overrides[get_experiment_store] = lambda: store
    with TestClient(app) as test_client:
        yield test_client


def test_metrics_returns_baseline_accepted_rejected_and_skipped_iteration(client):
    response = client.get("/experiments/one/metrics", headers=headers())
    assert response.status_code == 200
    body = response.json()
    assert body["final_version_id"] == "one:iteration_001"
    assert body["target_metric"] == "fact_recall"
    baseline, accepted, rejected = body["versions"]
    assert [row["status"] for row in (baseline, accepted, rejected)] == [
        "baseline",
        "accepted",
        "rejected",
    ]
    assert baseline["iteration"] == 0
    assert baseline["parent_version_id"] is None
    assert rejected["metrics"]["fact_recall"] == {"mean": 0.5, "count": 2}
    assert set(rejected["metrics"]) == set(METRIC_NAMES)
    assert accepted["metrics"]["faithfulness"] == {"mean": None, "count": 0}
    assert (
        accepted["total_questions"],
        accepted["successful_questions"],
        accepted["failed_questions"],
    ) == (2, 2, 0)
    assert rejected["parent_version_id"] == accepted["version_id"]
    assert rejected["improvement"] == -0.25
    assert body["iterations"][-1] == {
        "iteration": 3,
        "version_id": None,
        "parent_version_id": "one:iteration_001",
        "status": "completed",
        "accepted": False,
        "optimizer_status": "skipped",
        "improvement": None,
    }
    assert (
        "agent_path" not in response.text
        and "evaluation_results_path" not in response.text
    )


@pytest.mark.parametrize(
    ("params", "keys", "iteration_numbers"),
    [
        ({"version_id": "one:iteration_001"}, ["one:iteration_001"], [1]),
        ({"version_status": "rejected"}, ["one:iteration_002"], [2]),
        ({"version_status": "baseline"}, ["one:baseline"], []),
        ({"version_status": "rejected", "version_id": "one:baseline"}, [], []),
    ],
)
def test_metrics_filter_limits_versions_and_their_iterations(
    client, params, keys, iteration_numbers
):
    response = client.get("/experiments/one/metrics", params=params, headers=headers())
    assert response.status_code == 200
    assert [row["version_id"] for row in response.json()["versions"]] == keys
    assert [
        row["iteration"] for row in response.json()["iterations"]
    ] == iteration_numbers


def test_metrics_keeps_published_evaluations_after_failure(client, published):
    store, _, _ = published
    experiment = store.records["alice", "one"]
    store.records["alice", "one"] = replace(
        experiment,
        record=replace(experiment.record, status="failed", final_version_id=None),
        final_agent_path=None,
        versions=experiment.versions[:1],
        report_path=None,
    )
    response = client.get("/experiments/one/metrics", headers=headers())
    assert response.status_code == 200
    assert response.json()["status"] == "failed"
    assert [item["version_id"] for item in response.json()["versions"]] == [
        "one:baseline"
    ]
    assert client.get("/experiments/one/final", headers=headers()).status_code == 409


def test_metrics_without_publication_is_409(client, published):
    store, _, _ = published
    experiment = store.records["alice", "one"]
    store.records["alice", "one"] = replace(experiment, versions=(), report_path=None)
    assert client.get("/experiments/one/metrics", headers=headers()).status_code == 409


@pytest.mark.parametrize(
    "route",
    [
        "/experiments/other/metrics",
        "/experiments/other/final",
        "/experiments/one/metrics?version_id=two:baseline",
        "/experiments/one/metrics?version_id=other:baseline",
        "/models/compare?version_a=one:baseline&version_b=other:baseline",
        "/models/compare?version_a=one:baseline&version_b=unknown",
    ],
)
def test_foreign_or_missing_artifacts_are_404(client, route):
    response = client.get(route, headers=headers())
    assert response.status_code == 404
    assert response.json() == {"detail": "Experiment or version not found"}


@pytest.mark.parametrize(
    "route",
    [
        "/experiments/one/metrics",
        "/experiments/one/final",
        "/models/compare?version_a=one:baseline&version_b=two:baseline",
    ],
)
def test_protected_routes_require_bearer_token(client, route):
    response = client.get(route)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize(
    "route",
    [
        "/experiments/one/metrics?version_status=unknown",
        "/experiments/%20/final",
        "/models/compare?version_a=one:baseline&version_b=two:baseline&metric=unknown",
    ],
)
def test_invalid_artifact_parameters_are_422(client, route):
    assert client.get(route, headers=headers()).status_code == 422


def test_corrupt_published_summary_is_safe_internal_error(client, published):
    _, root, _ = published
    summary = root / "work-one/baseline/evaluator/summary.json"
    summary.write_text('{"private_internal_path": true}', encoding="utf-8")
    response = client.get("/experiments/one/metrics", headers=headers())
    assert response.status_code == 500
    assert response.json() == {"detail": "Published artifacts are invalid"}


@pytest.mark.parametrize(
    ("experiment_id", "prompt"),
    [
        ("one", "Prompt of iteration_001.\n"),
        ("two", "Prompt of baseline.\n"),
    ],
)
def test_zip_includes_only_accepted_package_and_removes_temporary_file(
    client, published, experiment_id, prompt
):
    _, root, temp_dir = published
    export = root / f"work-{experiment_id}/final_agent"
    allowed_resources = (
        "agent_search/tools/test/manual.md",
        "agent_search/training/patches/test.patch",
        "agent_search/agent/backbone/vllm_local.py",
    )
    for resource in allowed_resources:
        path = export / resource
        path.parent.mkdir(parents=True)
        path.write_text("package resource", encoding="utf-8")
    for unrelated in (
        ".env",
        ".git/config",
        ".venv/bin/python",
        "inputs/corpus.jsonl",
        "skim_indexes/index",
        "evaluator/results.jsonl",
        "agent_search/settings_local.py",
        "agent_search/private/secret.py",
        "agent_search/tools/runtime.yaml",
    ):
        path = export / unrelated
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("private fixture data", encoding="utf-8")

    response = client.get(f"/experiments/{experiment_id}/final", headers=headers())
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/zip"
    assert (
        response.headers["content-disposition"]
        == f'attachment; filename="agent-{experiment_id}.zip"'
    )
    with ZipFile(BytesIO(response.content)) as archive:
        archived_prompt = archive.read(SKIM_PROMPT.as_posix())
        assert archived_prompt == (export / SKIM_PROMPT).read_bytes()
        assert archived_prompt.decode().splitlines() == prompt.splitlines()
        assert set(archive.namelist()) == {
            "README.md",
            "LICENSE",
            "pyproject.toml",
            "agent_search/__init__.py",
            SKIM_PROMPT.as_posix(),
            *allowed_resources,
        }
    assert not list(temp_dir.iterdir())


@pytest.mark.parametrize(
    "reference",
    [
        "../final_agent",
        "/final_agent",
        "D:\\final_agent",
        "work-two/final_agent",
        "work-one/iteration_001/agent",
    ],
)
def test_unsafe_export_reference_is_rejected(client, published, reference):
    store, _, temp_dir = published
    store.records["alice", "one"] = replace(
        store.records["alice", "one"], final_agent_path=reference
    )
    response = client.get("/experiments/one/final", headers=headers())
    assert response.status_code == 500
    assert response.json() == {"detail": "Published artifacts are invalid"}
    assert not list(temp_dir.iterdir())


def test_metrics_rejects_another_experiments_report_path(client, published):
    store, _, _ = published
    experiment = store.records["alice", "one"]
    baseline = experiment.versions[0]
    invalid = replace(
        baseline,
        result=replace(
            baseline.result,
            evaluation_summary_path="work-other/baseline/evaluator/summary.json",
        ),
    )
    store.records["alice", "one"] = replace(experiment, versions=(invalid,))
    assert client.get("/experiments/one/metrics", headers=headers()).status_code == 500


def test_missing_required_zip_file_and_creation_error_clean_up(
    client, published, monkeypatch
):
    _, root, temp_dir = published
    root_file = root / "work-one/final_agent/pyproject.toml"
    root_file.unlink()
    assert client.get("/experiments/one/final", headers=headers()).status_code == 500
    assert not list(temp_dir.iterdir())
    root_file.write_text("package file", encoding="utf-8")

    def failed_write(*args, **kwargs):
        raise OSError("private ZIP failure")

    monkeypatch.setattr(artifacts.ZipFile, "write", failed_write)
    response = client.get("/experiments/one/final", headers=headers())
    assert response.status_code == 503
    assert response.json() == {"detail": "Experiment service unavailable"}
    assert not list(temp_dir.iterdir())


def test_zip_rejects_symlink_outside_export(client, published, tmp_path):
    _, root, temp_dir = published
    outside = tmp_path / "private.py"
    outside.write_text("private fixture data", encoding="utf-8")
    target = root / "work-one/final_agent/agent_search/linked.py"
    try:
        target.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("File symlinks are unavailable")
    assert client.get("/experiments/one/final", headers=headers()).status_code == 500
    assert not list(temp_dir.iterdir())


@pytest.mark.skipif(os.name != "nt", reason="Windows junction")
def test_zip_rejects_junction_outside_export(client, published, tmp_path):
    from _winapi import CreateJunction

    _, root, temp_dir = published
    outside = tmp_path / "private"
    outside.mkdir()
    (outside / "outside.py").write_text("private fixture data", encoding="utf-8")
    target = root / "work-one/final_agent/agent_search/external"
    try:
        CreateJunction(str(outside), str(target))
    except OSError:
        pytest.skip("Directory junctions are unavailable")
    try:
        assert target.is_junction()
        assert (
            client.get("/experiments/one/final", headers=headers()).status_code == 500
        )
        assert not list(temp_dir.iterdir())
    finally:
        target.rmdir()


def test_zip_readiness_status_and_missing_storage(client, published):
    store, _, _ = published
    experiment = store.records["alice", "one"]
    store.records["alice", "one"] = replace(
        experiment, record=replace(experiment.record, status="running")
    )
    assert client.get("/experiments/one/final", headers=headers()).status_code == 409
    store.records["alice", "one"] = replace(experiment, final_agent_path=None)
    assert client.get("/experiments/one/final", headers=headers()).status_code == 409
    client.app.dependency_overrides[get_experiment_store] = lambda: None
    assert client.get("/experiments/one/final", headers=headers()).status_code == 503


def test_compare_uses_saved_snapshot_and_reverses_delta_and_diff(client):
    response = client.get(
        "/models/compare?version_a=one:baseline&version_b=one:iteration_001",
        headers=headers(),
    )
    assert response.status_code == 200
    body = response.json()
    assert (
        body["comparable"],
        body["reason"],
        body["expected_count"],
        body["paired_count"],
    ) == (True, None, 2, 2)
    assert body["metric"] == "fact_recall" and body["improvement"] == 0.5
    assert body["version_a"]["metrics"]["fact_recall"] == {"mean": 0.25, "count": 2}
    [change] = body["changes"]
    assert change["path"] == SKIM_PROMPT.as_posix()
    assert (
        "-Prompt of baseline." in change["diff"]
        and "+Prompt of iteration_001." in change["diff"]
    )
    reverse = client.get(
        "/models/compare?version_a=one:iteration_001&version_b=one:baseline",
        headers=headers(),
    ).json()
    assert reverse["improvement"] == -0.5
    assert "+Prompt of baseline." in reverse["changes"][0]["diff"]


def test_compare_indirect_versions_with_identical_prompts(client, published):
    _, root, _ = published
    (root / "work-one/iteration_002/agent" / SKIM_PROMPT).write_text(
        "Prompt of baseline.\n", encoding="utf-8"
    )
    response = client.get(
        "/models/compare?version_a=one:baseline&version_b=one:iteration_002",
        headers=headers(),
    )
    assert response.status_code == 200
    assert response.json()["improvement"] == 0.25
    assert response.json()["changes"] == []


@pytest.mark.parametrize(
    ("mutation", "reason"),
    [("coverage", "incomplete_scores"), ("ids", "different_ids")],
)
def test_compare_explains_incomplete_coverage_or_different_ids(
    client, published, mutation, reason
):
    _, root, _ = published
    results = root / "work-one/iteration_001/evaluator/results.jsonl"
    rows = [
        json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()
    ]
    if mutation == "coverage":
        rows[0]["fact_recall"] = None
    else:
        rows[0]["id"] = "unexpected"
    results.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    response = client.get(
        "/models/compare?version_a=one:baseline&version_b=one:iteration_001",
        headers=headers(),
    )
    assert response.status_code == 200
    body = response.json()
    assert (
        body["comparable"],
        body["reason"],
        body["expected_count"],
        body["paired_count"],
        body["improvement"],
    ) == (
        False,
        reason,
        2,
        1,
        None,
    )


def test_cross_experiment_comparison_preserves_metrics_and_diff_without_delta(client):
    response = client.get(
        "/models/compare?version_a=one:iteration_001&version_b=two:baseline",
        headers=headers(),
    )
    assert response.status_code == 200
    body = response.json()
    assert (body["comparable"], body["reason"], body["improvement"]) == (
        False,
        "unknown_evaluation_context",
        None,
    )
    assert body["expected_count"] is None and body["paired_count"] is None
    assert body["version_a"]["metrics"]["fact_recall"]["mean"] == 0.75
    assert body["version_b"]["metrics"]["fact_recall"]["mean"] == 0.25
    assert body["changes"]


def test_version_without_published_evaluation_is_409(client, published):
    store, _, _ = published
    experiment = store.records["alice", "one"]
    version = experiment.versions[0]
    unpublished = replace(
        version,
        result=replace(
            version.result, evaluation_results_path=None, evaluation_summary_path=None
        ),
    )
    store.records["alice", "one"] = replace(
        experiment, versions=(unpublished, *experiment.versions[1:])
    )
    assert (
        client.get(
            "/experiments/one/metrics?version_id=one:baseline", headers=headers()
        ).status_code
        == 409
    )
    assert (
        client.get(
            "/models/compare?version_a=one:baseline&version_b=one:iteration_001",
            headers=headers(),
        ).status_code
        == 409
    )


def test_store_unavailability_is_503_and_unscoped_adapter_result_is_rejected(
    client, published, monkeypatch
):
    store, _, _ = published

    def failed(*args):
        raise ExperimentUnavailable("private storage failure")

    with monkeypatch.context() as patch:
        patch.setattr(store, "get_experiment", failed)
        response = client.get("/experiments/one/metrics", headers=headers())
        assert response.status_code == 503
        assert response.json() == {"detail": "Experiment service unavailable"}
    monkeypatch.setattr(
        store, "get_experiment_by_version", lambda *args: store.records["bob", "other"]
    )
    assert (
        client.get(
            "/models/compare?version_a=other:baseline&version_b=other:baseline",
            headers=headers(),
        ).status_code
        == 404
    )


def test_file_response_deletes_temporary_archive_when_send_fails(tmp_path):
    archive = tmp_path / "temporary.zip"
    archive.write_bytes(b"fixture")
    response = TemporaryArchiveResponse(archive, media_type="application/zip")

    async def broken_send(message):
        assert archive.exists()
        if message["type"] == "http.response.body":
            raise OSError("connection closed")

    async def receive():
        await asyncio.Event().wait()

    async def send_archive():
        await response(
            {"type": "http", "method": "GET", "headers": []}, receive, broken_send
        )

    with pytest.raises(OSError, match="connection closed"):
        asyncio.run(send_archive())
    assert not archive.exists()


def test_openapi_documents_zip_media_type_authentication_and_filters(client):
    paths = client.get("/openapi.json").json()["paths"]
    metrics = paths["/experiments/{id}/metrics"]["get"]
    final = paths["/experiments/{id}/final"]["get"]
    compare = paths["/models/compare"]["get"]
    for operation in (metrics, final, compare):
        assert operation["security"]
        assert {"200", "401", "404", "409", "422", "500", "503"} <= set(
            operation["responses"]
        )
    assert {parameter["name"] for parameter in metrics["parameters"]} == {
        "id",
        "version_id",
        "version_status",
    }
    assert final["responses"]["200"]["content"] == {
        "application/zip": {"schema": {"type": "string", "format": "binary"}}
    }
    assert (
        next(
            item["schema"]["default"]
            for item in compare["parameters"]
            if item["name"] == "metric"
        )
        == "fact_recall"
    )
    metric = next(
        item["schema"] for item in compare["parameters"] if item["name"] == "metric"
    )
    assert set(metric["enum"]) == set(METRIC_NAMES)
