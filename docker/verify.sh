#!/bin/sh
# Use a fresh Compose project. Never mount or remove the developer's database.
set -eu
cd "$(dirname "$0")/.."
suffix=$(openssl rand -hex 8)
project="project180-check-$suffix"
POSTGRES_PASSWORD=$(openssl rand -hex 24)
export POSTGRES_PASSWORD
unset HOST_DATA_DIR APP_MODE APP_PORT LLM_API_KEY GEMINI_API_KEY JWT_SECRET
unset LLM_BASE_URL LLM_MODEL LLM_TIMEOUT_SECONDS DEMO_USERNAME DEMO_PASSWORD SEED_MODULE

compose() {
    docker compose --env-file .env.example -f compose.yaml -p "$project" "$@"
}

database_id() {
    compose exec -T db psql -XAt -U project180 -d project180 \
        -c 'SELECT system_identifier FROM pg_control_system()'
}

compose config --quiet
compose build app
trap 'compose down --volumes --rmi local' EXIT
compose up -d --wait db
compose run --rm -T --no-deps app check
before=$(database_id)
compose down
compose up -d --wait db
after=$(database_id)
test -n "$before" && test "$before" = "$after" || {
    echo 'PostgreSQL was reinitialized' >&2
    exit 1
}
compose run --rm -T --no-deps app sh -es <<'SH'
    test "$(id -u)" != 0
    test -s "$ARTIFACT_ROOT"/check-*/results.jsonl
    test -n "$(find "$INDEX_ROOT/check" -name "segments_*" -print -quit)"
SH
compose run --rm -T --no-deps app check
echo 'OK: database, index and Runner output survived container recreation.'

compose run --rm -T --no-deps app pipeline --help >/dev/null
JWT_SECRET=$(openssl rand -hex 32)
DEMO_USERNAME=demo-verify
DEMO_PASSWORD=$(openssl rand -hex 24)
export JWT_SECRET DEMO_USERNAME DEMO_PASSWORD
export APP_MODE=api APP_PORT=0 SEED_MODULE=app.db.seed
compose up -d --wait --wait-timeout 90 app
verify_api() {
    compose exec -T app python - "$1" <<'PY'
import json
import os
import sys
from datetime import UTC, datetime
from http.client import HTTPConnection
from urllib.parse import urlencode
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from app.db.models import AgentVersion, Experiment, ForwardHistory, User
from app.db.session import create_database_engine

server = HTTPConnection("127.0.0.1", 8000, timeout=5)
demo_name = os.environ["DEMO_USERNAME"]
registered_name = "registered-verify"
password = os.environ["DEMO_PASSWORD"]
call_ids = [UUID(int=index) for index in (1, 2)]


def request(method, path, expected=200, body=None, headers=None):
    server.request(method, path, body=body, headers=headers or {})
    response = server.getresponse()
    assert response.status == expected, (method, path, response.status)
    return response.read()


def get(path, expected=200, headers=None):
    return request("GET", path, expected, headers=headers)


def login(username, password):
    token = json.loads(request(
        "POST", "/auth/token", body=urlencode({"username": username, "password": password}),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    ))["access_token"]
    return {"Authorization": f"Bearer {token}"}


def history(auth):
    return json.loads(get("/history", headers=auth))


def assert_history(page, *expected_ids):
    assert page["total"] == len(expected_ids), page
    assert [item["call_id"] for item in page["items"]] == [
        call_id.hex for call_id in expected_ids
    ], page


def seed_history():
    engine = create_database_engine()
    try:
        with sessionmaker(bind=engine).begin() as session:
            for username, call_id in zip((demo_name, registered_name), call_ids, strict=True):
                owner_id = session.scalars(
                    select(User.id).where(User.username == username)
                ).one()
                experiment = Experiment(
                    owner_id=owner_id,
                    configuration={
                        "target_metric": "fact_recall", "stopping_mode": "max_iterations",
                        "sample_size": 1, "max_iterations": 1,
                    },
                    status="completed",
                    work_dir=f"verify-history/{username}",
                )
                session.add(experiment)
                session.flush()
                version = AgentVersion(
                    experiment_id=experiment.id,
                    version_key="baseline",
                    iteration=0,
                    status="baseline",
                    agent_path=f"{experiment.work_dir}/agent",
                    metrics={},
                )
                session.add(version)
                session.flush()
                session.add(ForwardHistory(
                    id=call_id,
                    owner_id=owner_id,
                    version_id=version.id,
                    question="Verification question",
                    answer="Verification answer",
                    duration_ms=1.0,
                    status="ok",
                    created_at=datetime(2026, 1, 1, tzinfo=UTC),
                ))
    finally:
        engine.dispose()


if sys.argv[1] == "after-restart":
    assert_history(history(login(demo_name, password)))
    assert_history(history(login(registered_name, password)), call_ids[1])
    print("OK: after container recreation, deleted history stayed empty and the other user's history survived.")
    sys.exit(0)

assert sys.argv[1] == "before-restart"
assert b"SwaggerUIBundle" in get("/docs")
paths = json.loads(get("/openapi.json"))["paths"]
assert {path: set(methods) for path, methods in paths.items()} == {
    "/info": {"get"},
    "/health": {"get"},
    "/auth/token": {"post"},
    "/auth/register": {"post"},
    "/experiments": {"get", "post"},
    "/experiments/{id}/metrics": {"get"},
    "/experiments/{id}/final": {"get"},
    "/models/compare": {"get"},
    "/forward": {"post"},
    "/history": {"get", "delete"},
    "/stats": {"get"},
}
get("/experiments", 401)
assert json.loads(get("/health")) == {
    "status": "ok", "app": "ok", "database": "ok",
}
demo = login(demo_name, password)
body = json.dumps({"username": registered_name, "password": password})
headers = {"Content-Type": "application/json"}
request("POST", "/auth/register", 201, body, headers)
request("POST", "/auth/register", 409, body, headers)
registered = login(registered_name, password)
for auth in (demo, registered):
    for path in ("/experiments", "/history"):
        assert json.loads(get(path, headers=auth))["total"] == 0
    assert json.loads(get("/stats", headers=auth))["count"] == 0
print("OK: registration, seed login, JWT protection and PostgreSQL-backed reads.")

seed_history()
demo_before, registered_before = history(demo), history(registered)
assert_history(demo_before, call_ids[0])
assert_history(registered_before, call_ids[1])
for auth in (None, {"Authorization": "Bearer invalid-token"}):
    request("DELETE", "/history", 401, headers=auth)
    assert history(demo) == demo_before
    assert history(registered) == registered_before

assert request("DELETE", "/history", 204, headers=demo) == b""
assert_history(history(demo))
assert history(registered) == registered_before
print("OK: missing and invalid JWTs left both histories intact; authenticated DELETE cleared only its owner's history.")
PY
}

verify_api before-restart

compose stop db
compose exec -T app python - <<'PY'
import json
from http.client import HTTPConnection

server = HTTPConnection("127.0.0.1", 8000, timeout=15)
server.request("GET", "/health")
response = server.getresponse()
assert response.status == 503, response.status
assert json.loads(response.read()) == {
    "status": "unavailable", "app": "ok", "database": "unavailable",
}
print("OK: /health returns 503 with unavailable PostgreSQL.")
PY

compose down
compose up -d --wait --wait-timeout 90 app
verify_api after-restart
