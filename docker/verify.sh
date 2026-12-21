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
compose exec -T app python - <<'PY'
import json
import os
from http.client import HTTPConnection
from urllib.parse import urlencode

server = HTTPConnection("127.0.0.1", 8000, timeout=5)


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
demo = login(os.environ["DEMO_USERNAME"], os.environ["DEMO_PASSWORD"])
credentials = {"username": "registered-verify", "password": os.environ["DEMO_PASSWORD"]}
body = json.dumps(credentials)
headers = {"Content-Type": "application/json"}
request("POST", "/auth/register", 201, body, headers)
request("POST", "/auth/register", 409, body, headers)
registered = login(**credentials)
for auth in (demo, registered):
    for path in ("/experiments", "/history"):
        assert json.loads(get(path, headers=auth))["total"] == 0
    assert json.loads(get("/stats", headers=auth))["count"] == 0
    request("DELETE", "/history", 204, headers=auth)
print("OK: registration, seed login, JWT protection and PostgreSQL-backed reads.")
PY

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
compose exec -T app python - <<'PY'
import json
import os
from http.client import HTTPConnection
from urllib.parse import urlencode

server = HTTPConnection("127.0.0.1", 8000, timeout=10)
for username in (os.environ["DEMO_USERNAME"], "registered-verify"):
    server.request("POST", "/auth/token", urlencode({
        "username": username, "password": os.environ["DEMO_PASSWORD"],
    }), {"Content-Type": "application/x-www-form-urlencoded"})
    response = server.getresponse()
    assert response.status == 200, response.status
    assert json.loads(response.read())["access_token"]
print("OK: users survived container recreation and migrations/seed can run again.")
PY