#!/bin/sh
# Use a fresh Compose project. Never mount or remove the developer's database.
set -eu
cd "$(dirname "$0")/.."
suffix=$(openssl rand -hex 8)
project="project180-check-$suffix"
POSTGRES_PASSWORD=$(openssl rand -hex 24)
export POSTGRES_PASSWORD
unset HOST_DATA_DIR APP_MODE LLM_API_KEY JWT_SECRET DEMO_PASSWORD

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
