#!/bin/sh
set -eu

case "$1" in
    check)
        exec python -m examples.check_infra
        ;;
    pipeline)
        shift
        exec python -m examples.container_pipeline "$@"
        ;;
    api)
        if [ ! -f run_server.py ] || [ ! -f alembic.ini ]; then
            echo "API mode requires run_server.py and alembic.ini. Use check or pipeline." >&2
            exit 1
        fi
        : "${JWT_SECRET:?Set JWT_SECRET for API mode}"
        : "${DEMO_USERNAME:?Set DEMO_USERNAME for API mode}"
        : "${DEMO_PASSWORD:?Set DEMO_PASSWORD for API mode}"
        : "${SEED_MODULE:?Set SEED_MODULE to the user initialization module}"
        python -m alembic upgrade head
        python -m "$SEED_MODULE"
        exec python -m uvicorn run_server:app --host 0.0.0.0 --port 8000 --workers 1
        ;;
    *)
        exec "$@"
        ;;
esac
