import json
from importlib import reload
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import run_server
from app.api.dependencies.providers import check_database_health
from app.api.endpoints.system.schemas import HealthResponse, ServiceInfo
from app.common.metrics import METRIC_NAMES


@pytest.fixture
def api_app(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    return run_server.create_app()


@pytest.fixture
def client(api_app):
    with TestClient(api_app) as test_client:
        yield test_client


def test_info_matches_public_schema_and_supported_metrics(client):
    response = client.get("/info")

    assert response.status_code == 200
    info = ServiceInfo.model_validate(response.json())
    assert info.name == client.app.title
    assert info.description == client.app.description
    assert info.agent == "SkimSearchAgent"
    assert info.dataset.name == "2WikiMultiHopQA"
    assert info.dataset.description
    assert info.dataset.available_questions is None
    assert info.optimization.level == "L1"
    assert info.optimization.metrics == METRIC_NAMES
    assert len(info.optimization.metrics) == 4
    assert info.optimization.sample_size.maximum is None


def test_reported_limits_match_experiment_config(client, tmp_path):
    from app.modules.orchestrator.entities import ExperimentConfig

    optimization = ServiceInfo.model_validate(client.get("/info").json()).optimization
    iteration_bounds = optimization.max_iterations
    threshold_bounds = optimization.improvement_threshold
    sample_minimum = optimization.sample_size.minimum
    assert optimization.stopping_modes == ("max_iterations", "auto")
    assert iteration_bounds.maximum is not None
    assert threshold_bounds.finite

    default_fields = {
        "agent_path": tmp_path / "agent",
        "evaluation_dataset_path": tmp_path / "questions.jsonl",
        "final_agent_dir": tmp_path / "final",
        "optimizer_type": "prompt",
        "target_metric": METRIC_NAMES[0],
        "sample_size": sample_minimum,
    }
    for boundary in (iteration_bounds.minimum, iteration_bounds.maximum):
        ExperimentConfig(
            **default_fields, stopping_mode="max_iterations", max_iterations=boundary
        )
    for outside in (iteration_bounds.minimum - 1, iteration_bounds.maximum + 1):
        with pytest.raises(ValueError, match="max_iterations"):
            ExperimentConfig(
                **default_fields, stopping_mode="max_iterations", max_iterations=outside
            )

    ExperimentConfig(**default_fields, stopping_mode="auto", improvement_threshold=0.01)
    for invalid_threshold in (
        threshold_bounds.exclusive_minimum,
        float("inf"),
        float("nan"),
    ):
        with pytest.raises(ValueError, match="improvement_threshold"):
            ExperimentConfig(
                **default_fields,
                stopping_mode="auto",
                improvement_threshold=invalid_threshold,
            )
    with pytest.raises(ValueError, match="sample_size"):
        ExperimentConfig(
            **(default_fields | {"sample_size": sample_minimum - 1}),
            stopping_mode="max_iterations",
            max_iterations=iteration_bounds.minimum,
        )


def write_dataset(root: Path, questions: str) -> None:
    (root / "selected_documents.jsonl").write_text(
        '{"id":"doc","title":"Test document","text":"Test text."}\n',
        encoding="utf-8",
    )
    (root / "selected_questions_expanded.jsonl").write_text(questions, encoding="utf-8")


def test_info_reports_deployed_question_count(api_app, tmp_path):
    rows = [
        {"id": number, "question": f"Question {number}?", "reference_answer": "Answer"}
        for number in (1, 2, 3)
    ]
    write_dataset(tmp_path, "\n\n".join(json.dumps(row) for row in rows))

    with TestClient(api_app) as test_client:
        info = ServiceInfo.model_validate(test_client.get("/info").json())

    assert info.dataset.available_questions == len(rows)
    assert info.optimization.sample_size.maximum == len(rows)


@pytest.mark.parametrize(
    "questions",
    [
        "",
        "{invalid-json}",
        '{"id":"1","question":"Question?","reference_answer":""}',
        ('{"id":"1","question":"Question?","reference_answer":"Answer"}\n' * 2),
    ],
)
def test_info_does_not_count_an_invalid_dataset(api_app, tmp_path, questions):
    write_dataset(tmp_path, questions)

    with TestClient(api_app) as test_client:
        info = ServiceInfo.model_validate(test_client.get("/info").json())

    assert info.dataset.available_questions is None
    assert info.optimization.sample_size.maximum is None


def test_info_does_not_expose_settings(api_app, monkeypatch, tmp_path):
    private_values = {
        "JWT_SECRET": "test-internal-jwt-secret",
        "LLM_API_KEY": "test-internal-model-key",
        "PGPASSWORD": "test-internal-db-password",
        "DATABASE_URL": "postgresql://test-internal-database/service",
    }
    for name, value in private_values.items():
        monkeypatch.setenv(name, value)

    with TestClient(api_app) as test_client:
        response = test_client.get("/info")

    assert response.status_code == 200
    for private_value in (*private_values.values(), tmp_path.as_posix(), str(tmp_path)):
        assert json.dumps(private_value)[1:-1] not in response.text


@pytest.mark.parametrize(
    ("available", "status_code", "expected_status"),
    [(True, 200, "ok"), (False, 503, "unavailable")],
)
def test_health_uses_database_probe(api_app, available, status_code, expected_status):
    api_app.dependency_overrides[check_database_health] = lambda: available

    with TestClient(api_app) as test_client:
        response = test_client.get("/health")

    assert response.status_code == status_code
    body = HealthResponse.model_validate(response.json())
    assert response.json() == {
        "status": expected_status,
        "app": "ok",
        "database": expected_status,
    }
    assert body.status == body.database


def test_health_reports_an_unconfigured_database_as_unavailable(client, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {
        "status": "unavailable",
        "app": "ok",
        "database": "unavailable",
    }


def test_openapi_documents_only_the_two_public_routes(client):
    response = client.get("/openapi.json")

    assert response.status_code == 200
    spec = response.json()
    assert set(spec["paths"]) == {"/info", "/health"}
    assert {"ServiceInfo", "HealthResponse"} <= set(spec["components"]["schemas"])
    assert "security" not in spec
    assert "securitySchemes" not in spec["components"]

    for path, response_model, codes in (
        ("/info", "ServiceInfo", {"200"}),
        ("/health", "HealthResponse", {"200", "503"}),
    ):
        operation = spec["paths"][path]["get"]
        assert operation["tags"] == ["Система"]
        assert operation["summary"]
        assert operation["description"]
        assert "security" not in operation
        assert operation["responses"].keys() == codes
        for code in codes:
            schema = operation["responses"][code]["content"]["application/json"][
                "schema"
            ]
            assert schema["$ref"] == f"#/components/schemas/{response_model}"

    assert client.get("/docs").status_code == 200
    assert client.get("/redoc").status_code == 200


def test_import_startup_and_public_routes_do_not_start_agent_or_model(
    monkeypatch, tmp_path
):
    from app.common.llm.client import LLMService
    from app.modules.runner.adapters.skim import SkimSearchAdapter

    def unexpected_call(*args, **kwargs):
        pytest.fail("System endpoints must not call the agent or model")

    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(LLMService, "start", unexpected_call)
    monkeypatch.setattr(LLMService, "chat_response", unexpected_call)
    monkeypatch.setattr(SkimSearchAdapter, "start", unexpected_call)

    with TestClient(reload(run_server).app) as test_client:
        assert test_client.get("/info").status_code == 200
        assert test_client.get("/health").status_code == 503
