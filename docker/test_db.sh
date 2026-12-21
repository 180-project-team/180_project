#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
root=$(pwd)
project="project180-db-test-$(openssl rand -hex 8)"
POSTGRES_PASSWORD=$(openssl rand -hex 24)
export POSTGRES_PASSWORD
HOST_DATA_DIR=$(mktemp -d)
export HOST_DATA_DIR
unset APP_MODE APP_PORT LLM_API_KEY GEMINI_API_KEY JWT_SECRET
unset LLM_BASE_URL LLM_MODEL LLM_TIMEOUT_SECONDS DEMO_USERNAME DEMO_PASSWORD SEED_MODULE

compose() {
    docker compose --env-file .env.example -f compose.yaml -p "$project" "$@"
}
cleanup() {
    compose down --volumes --remove-orphans || true
    rm -r "$HOST_DATA_DIR"
}
trap cleanup EXIT

compose config --quiet
compose build app
compose up -d --wait db
compose exec -T db createdb -U project180 project180_test
compose run --rm -T --no-deps \
    -e DATABASE_URL=postgresql+psycopg://project180@db:5432/project180_test \
    -e PGDATABASE=project180_test -e RUN_DB_TESTS=1 \
    -v "$root/tests/db:/srv/db-tests:ro" app sh -ec '
        python -m alembic upgrade head
        python -m alembic check
        python -m unittest discover -s /srv/db-tests -v
    '
