# syntax=docker/dockerfile:1
FROM python:3.12-slim-trixie

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    RAGAS_DO_NOT_TRACK=true \
    HF_HUB_DISABLE_TELEMETRY=1 \
    JAVA_HOME=/usr/lib/jvm/default-java \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken \
    AGENT_ROOT=/opt/skim \
    SKIM_PYTHON=/opt/skim-venv/bin/python \
    DATA_ROOT=/data/2wiki \
    ARTIFACT_ROOT=/var/lib/project/experiments \
    INDEX_ROOT=/var/lib/project/indexes \
    UV_LINK_MODE=copy \
    UV_HTTP_TIMEOUT=180

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates default-jdk-headless git libgomp1 postgresql-client \
    && rm -rf /var/lib/apt/lists/* \
    && python -m pip install --no-cache-dir uv==0.13.15

# Skim pins OpenAI 2.x while the pipeline uses 3.x. Keep the two interpreters separate.
ENV SKIM_REVISION=4794575e5de52251e97b3dd6bb1482f3b142a960
RUN --mount=type=cache,target=/root/.cache/uv \
    git init -q "$AGENT_ROOT" \
    && git -C "$AGENT_ROOT" fetch --depth 1 https://github.com/ielab/skim-search-agent.git "$SKIM_REVISION" \
    && git -C "$AGENT_ROOT" checkout FETCH_HEAD -- agent_search pyproject.toml README.md LICENSE \
    && rm -rf "$AGENT_ROOT/.git" \
    && uv venv /opt/skim-venv \
    && uv pip install --python "$SKIM_PYTHON" --torch-backend cpu "${AGENT_ROOT}[api,retrieval]" \
    && rm -rf "$AGENT_ROOT/build" "$AGENT_ROOT/skimsearchagent.egg-info" \
    && "$SKIM_PYTHON" -c 'import tiktoken; tiktoken.get_encoding("o200k_base")'

WORKDIR /srv/project
COPY pyproject.toml uv.lock .python-version ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev
ENV PATH="/srv/project/.venv/bin:$PATH"

RUN groupadd --gid 10001 project && useradd --uid 10001 --gid project --create-home project \
    && install -d -o project -g project "$ARTIFACT_ROOT" "$INDEX_ROOT"

COPY . .
USER 10001:10001
EXPOSE 8000
ENTRYPOINT ["/bin/sh", "docker/entrypoint.sh"]
CMD ["check"]
