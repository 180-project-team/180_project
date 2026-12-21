# Project environment and prompt optimizer

## Run the service with Docker Compose

For a first experiment, follow the [experiment guide](docs/RUN_EXPERIMENT.md).
It covers the 2Wiki files, OpenRouter, secrets, startup, JWT login, monitoring
and ZIP export. Docker builds the Python and Skim environments and supplies
Java and PostgreSQL. The default `APP_MODE=check` runs a smoke test and exits.
Use `APP_MODE=api` for FastAPI, Alembic migrations and the initial user.

The [API contract](docs/API_INTEGRATION.md) describes all HTTP operations.
The Docker CLI `pipeline` runs one optimization attempt and writes files
without registering an experiment in PostgreSQL.

## Local environment and checks

The L1 optimizer proposes a prompt-only patch from an existing Diagnostics report
and an agent source snapshot. The caller runs the candidate through the shared
Runner and Evaluator and decides whether to accept it.

Project 180 uses `uv`. Dependencies are declared in `pyproject.toml`, and
resolved versions are recorded in `uv.lock`. Run these commands from the
repository root.

```shell
uv sync --locked --python 3.12
uv run --locked --python 3.12 python -m pytest -q
uv run --locked --python 3.12 python -m examples.prompt_optimizer_interface
```

Run the local tests without a live `DATABASE_URL` or `RUN_DB_TESTS` set.
The PostgreSQL integration tests use a separate database via `sh docker/test_db.sh`.
For the optimizer tests alone, use
`uv run --locked --python 3.12 python -m unittest discover -s tests -p "test_prompt_optimizer*.py" -v`.

The offline demo prepares a report using the team's Diagnostics and uses a fixed
patch generator. It saves `patch.json`, `candidate_code.txt`, and `changes.diff`
under `runs/prompt_optimizer_interface`. It checks artifact exchange without
measuring a quality improvement. The previous `examples.prompt_optimizer_example`
entry point runs this same demo.

The [project structure](docs/PROJECT_STRUCTURE.md) lists the implemented
packages and entry points. The [pipeline guide](README.md#пробный-запуск-оптимизации-skim)
covers the external SkimSearchAgent environment and experiment settings.

## Use your running model

```shell
uv run --locked --python 3.12 python -m app.modules.optimizer \
  --diagnosis path/to/diagnoses.jsonl \
  --output-dir runs/prompt_candidate \
  --agent-code-file path/to/agent_snapshot.txt \
  --model qwen3:8b --base-url http://127.0.0.1:11434/v1
```

The snapshot file contains the plain string with the agent structure and code.
Alternatively pass that string via `--agent-code`. The CLI reads `LLM_API_KEY`
unless another environment variable is selected with `--api-key-env`.

## Use a shared client

```python
from app.modules.optimizer import PromptOptimizer

result = PromptOptimizer(llm_service).optimize(diagnosis_path, output_dir, agent_code)
```

The caller owns the shared client's lifecycle. `proposed` means a locally checked
candidate requiring external evaluation. The optimizer does not execute the agent,
calculate metrics, run diagnostics, or apply changes to its source files.
For a validated Skim proposal, `result.patch_path` points to `prompt.patch`.
The orchestrator applies it to a copy and evaluates the candidate.

The exact patch format, supported Python prompt literals, secondary hypotheses,
and current integration limits are documented in
[docs/prompt_optimizer.md](docs/prompt_optimizer.md) and
[docs/prompt_optimizer_interface.md](docs/prompt_optimizer_interface.md).
