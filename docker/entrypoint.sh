#!/bin/sh
set -eu

# Explicit commands (compose run) take precedence over the service mode.
if [ "$#" -eq 0 ]; then
    set -- "${APP_MODE:-check}"
    case "$1" in
        check|pipeline|api|api-check) ;;
        *)
            echo "Invalid APP_MODE. Use check, pipeline, api-check or api." >&2
            exit 1
            ;;
    esac
fi

# Docker runs probes with the original environment, even for a command override.
printf '%s\n' "$1" > /tmp/project180-mode

case "$1" in
    check)
        export APP_MODE=check
        exec python -m examples.check_infra
        ;;
    pipeline)
        export APP_MODE=pipeline
        shift
        exec python -m examples.container_pipeline "$@"
        ;;
    api|api-check)
        # Both modes must execute the API's JWT check in lifespan.
        export APP_MODE=api
        # Reject blank secrets before migrations or user initialization.
        python -c 'import os
if not os.environ.get("JWT_SECRET", "").strip():
    raise SystemExit("Set a non-blank JWT_SECRET for API mode")'
        if [ "$1" = api ]; then
            if [ ! -f run_server.py ] || [ ! -f alembic.ini ]; then
                echo "API mode requires run_server.py, alembic.ini and migrations. Use api-check to test HTTP only." >&2
                exit 1
            fi
            : "${DEMO_USERNAME:?Set DEMO_USERNAME for API mode}"
            : "${DEMO_PASSWORD:?Set DEMO_PASSWORD for API mode}"
            : "${SEED_MODULE:?Set SEED_MODULE to the user initialization module}"
            python -m alembic upgrade head
            python -m "$SEED_MODULE"
        fi
        exec python -m uvicorn run_server:app --host 0.0.0.0 --port 8000 --workers 1
        ;;
    *)
        exec "$@"
        ;;
esac
