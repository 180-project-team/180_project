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
export JWT_SECRET APP_MODE=api-check APP_PORT=0
compose up -d --wait --wait-timeout 90 app
compose exec -T app python - <<'PY'
import json
from http.client import HTTPConnection

server = HTTPConnection("127.0.0.1", 8000, timeout=5)


def get(path, expected=200):
    server.request("GET", path)
    response = server.getresponse()
    assert response.status == expected, (path, response.status)
    return response.read()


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
print("OK: pipeline CLI, Swagger, 13 operations, authentication required, /health 200 with PostgreSQL.")
PY
