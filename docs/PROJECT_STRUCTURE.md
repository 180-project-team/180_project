# Структура проекта 180

Pipeline оптимизации промптов L1 доступен локально и через FastAPI. Он запускает
агента, оценивает ответы, диагностирует сбои и проверяет предложенное изменение
на той же выборке. FastAPI, хранение в БД и запуск сервера описаны в разделе
[«Инфраструктура API»](#инфраструктура-api).

## Фактическое дерево репозитория

```text
180_project/
├── app/
│   ├── __init__.py
│   ├── __main__.py
│   ├── api/
│   │   ├── __init__.py
│   │   ├── router.py
│   │   ├── validation.py
│   │   ├── dependencies/       # auth, pagination, providers, services
│   │   └── endpoints/
│   │       ├── auth/
│   │       ├── experiments/
│   │       ├── inference/
│   │       ├── models/
│   │       └── system/
│   ├── db/
│   │   ├── __init__.py
│   │   ├── models.py
│   │   ├── session.py
│   │   ├── seed.py
│   │   └── repositories/       # users, experiments, forward
│   ├── common/
│   │   ├── __init__.py
│   │   ├── enums.py
│   │   ├── metrics.py
│   │   └── llm/
│   │       ├── __init__.py
│   │       ├── client.py
│   │       └── server.py
│   └── modules/
│       ├── __init__.py
│       ├── optimization_pipeline.py
│       ├── auth/
│       │   └── service.py
│       ├── experiments/
│       │   ├── artifacts.py
│       │   ├── comparison.py
│       │   ├── config.py
│       │   ├── entities.py
│       │   ├── executor.py
│       │   ├── results.py
│       │   └── service.py
│       ├── inference/
│       │   ├── entities.py
│       │   └── service.py
│       ├── orchestrator/
│       │   ├── __init__.py
│       │   ├── batching.py
│       │   ├── entities.py
│       │   ├── policies.py
│       │   ├── service.py
│       │   └── storage.py
│       ├── runner/
│       │   ├── __init__.py
│       │   ├── cli.py
│       │   ├── core.py
│       │   ├── questions.py
│       │   └── adapters/
│       │       ├── __init__.py
│       │       ├── _skim_worker.py
│       │       ├── base.py
│       │       ├── skim.py
│       │       └── subprocess.py
│       ├── evaluator/
│       │   ├── __init__.py
│       │   ├── comparison.py
│       │   ├── evaluator.py
│       │   ├── metrics.py
│       │   ├── progress.py
│       │   ├── ragas_llm.py
│       │   ├── report.py
│       │   ├── trajectory.py
│       │   └── patches/
│       │       ├── __init__.py
│       │       ├── factual_correctness.py
│       │       └── faithfulness.py
│       ├── diagnostics/
│       │   ├── README.md
│       │   ├── __init__.py
│       │   ├── aggregator.py
│       │   ├── artifacts.py
│       │   ├── classifier.py
│       │   ├── core.py
│       │   ├── entities.py
│       │   ├── hypotheses.py
│       │   ├── normalizer.py
│       │   ├── quality.py
│       │   └── rules.py
│       └── optimizer/
│           ├── __init__.py
│           ├── __main__.py
│           ├── diagnostic_report.py
│           ├── entities.py
│           ├── evaluation_report.py
│           ├── generator.py
│           ├── optimizer.py
│           ├── policy.py
│           ├── renderer.py
│           ├── service.py
│           ├── skim.py
│           ├── source_generator.py
│           ├── source_patch.py
│           └── storage.py
├── migrations/
│   ├── env.py
│   ├── script.py.mako
│   └── versions/
│       ├── 0001_initial_schema.py
│       └── 0002_experiment_checkpoints.py
├── docker/
│   ├── entrypoint.sh
│   ├── test_db.sh
│   └── verify.sh
├── tests/                       # тесты модулей и pipeline
│   ├── api/
│   ├── db/
│   └── fixtures/
├── examples/                    # CLI, демо и примеры входов
│   ├── check_infra.py
│   ├── container_pipeline.py
│   ├── run_pipeline.py
│   └── ...
├── data/
│   ├── evaluation_dataset.jsonl
│   └── optimization_config_example.json
├── docs/
├── outputs/                     # сохранённые примеры
├── run_server.py
├── alembic.ini
├── Dockerfile
├── compose.yaml
├── .dockerignore
├── .env.example
├── .gitignore
├── .python-version
├── pyproject.toml
├── uv.lock
├── README.md
└── INSTALL.md
```

Проект использует Python 3.12 и `uv`. Зависимости описаны в `pyproject.toml`,
а разрешённые версии зафиксированы в `uv.lock`. Команды выполняются из корня
репозитория.

```shell
uv sync --locked
uv run --locked python -m pytest -q
```

`tests/api/` проверяет HTTP-контракты. Для `tests/db/` предусмотрена отдельная
тестовая PostgreSQL и команда `sh docker/test_db.sh`. В `tests/fixtures/`
хранятся контрольные случаи Diagnostics. `data/evaluation_dataset.jsonl` —
пример входа Runner. Для API нужен отдельный [срез 2Wiki](RUN_EXPERIMENT.md).

## Реализованный pipeline

Каноническая точка входа — `app.modules.optimization_pipeline.run_pipeline()`.
Она принимает готовый `LLMService`, конфигурацию эксперимента, рабочую папку и
необязательные `reuse_baseline` и `on_checkpoint`. Для прямого вызова передать
`config` явно, например через `ExperimentConfig.from_json` с путём
`data/optimization_config_example.json` и корнем проекта. Без `config` функция
ищет `data/optimization_config.json`, которого нет в репозитории.

```python
from app.common.llm import LLMService
from app.modules.optimization_pipeline import run_pipeline
from app.modules.orchestrator import ExperimentConfig, Orchestrator
```

Класс `Orchestrator` реализован в `app/modules/orchestrator/service.py`. Он
фиксирует выборку и корпус, координирует baseline и итерации оптимизации, сравнивает
кандидатов и экспортирует итоговую версию. `entities.py` хранит `ExperimentConfig`
и состояния эксперимента, `batching.py` управляет исполнением и объединением
батчей, `policies.py` содержит правила принятия и остановки, `storage.py` работает
с файлами эксперимента. Diagnostics и Optimizer также хранят свои прикладные
сущности в `entities.py`.

| Модуль | Ответственность |
| --- | --- |
| Runner | Запуск выбранной версии агента и сохранение ответов и траекторий. Skim-воркер запускается в Python-окружении внешнего агента. |
| Evaluator | Валидация размеченной выборки, расчёт метрик и сравнение версий. Интеграция с RAGAS находится здесь. |
| Diagnostics | Анализ артефактов Runner и Evaluator, публикация диагнозов и гипотез. |
| Optimizer | Чтение готовых диагнозов, предложение и проверка патча промпта. |
| `common/llm/` | Общий `LLMService` и управление модельным сервером для OpenAI-совместимого API. |
| `common/enums.py` | `DiagnosisStatus` и `SuggestedScope`, общие для производителя и потребителя отчётов Diagnostics. |
| `common/metrics.py` | Упорядоченные имена метрик качества `METRIC_NAMES` и показателей исполнения `EXECUTION_METRIC_NAMES`. |

### Направление зависимостей

В диаграмме стрелка означает импорт между модулями pipeline.
Для `common` перечислены используемые части пакета.

```mermaid
flowchart LR
    CLI["app.__main__"] --> R["Runner"]
    P["optimization_pipeline"] --> O["Orchestrator"]
    P -->|LLM| C["common"]
    O --> R
    O --> E["Evaluator"]
    O --> D["Diagnostics"]
    O --> L1["Optimizer"]
    O -->|LLM, метрики| C
    E -->|LLM, метрики| C
    D -->|LLM, метрики, перечисления| C
    L1 -->|LLM для CLI, перечисления| C
    L1 -.->|TYPE_CHECKING: DiagnosisReport| D
```

В прикладном коде используются абсолютные импорты от `app`. Оркестратор вызывает
функциональные модули, которые обмениваются результатами через публичные
интерфейсы и файлы. Optimizer читает отчёты Diagnostics из JSON/JSONL, а его
импорт `DiagnosisReport` нужен для проверки типов. Общий слой содержит контракты
и инфраструктуру, которыми пользуются несколько модулей. Правила, алгоритмы и
форматы, принадлежащие конкретному модулю, поддерживает этот модуль.

### CLI и артефакты

- `uv run --locked python -m app --help` показывает параметры CLI Runner.
- `uv run --locked python -m examples.run_pipeline --help` показывает варианты запуска с ZIP
  2Wiki или с сохранённым baseline. Последовательный и параллельный режимы,
  параметры модели и команды запуска описаны в [README](../README.md#пробный-запуск-оптимизации-skim).
- `uv run --locked python -m app.modules.optimizer --help` показывает параметры
  Optimizer для готового диагноза и снимка исходников. Пример приведён в
  [контракте L1](prompt_optimizer_interface.md#cli).

Локальный `examples.run_pipeline` пишет каждый запуск в `runs/pilot_*/experiment`.
В Docker команда `pipeline` вызывает `examples.container_pipeline` и создаёт
отдельный каталог в томе `experiments`. Оба CLI задают одну попытку
оптимизации без записи в БД. [Режимы работы](../README.md#режимы-работы).
Прямой вызов `run_pipeline()` использует переданный `work_dir` или корневой
`outputs/`. При переданном `work_dir` экспорт идёт в его `final_agent/`,
иначе путь задаёт `config.final_agent_dir`. В рабочей папке сохраняются
`experiment.json`, снимки входов в `inputs/`, данные baseline и итераций.
В режиме батчей результаты сначала
пишутся в каталоги `batches/`, а затем на уровне версии публикуются общие
отчёты и `evaluator/progress.json`.

`--from-baseline` использует сохранённый общий отчёт Runner, зафиксированные
входы и доступный прогресс оценки. Условия продолжения описаны в
[документации Evaluator](evaluator.md#повторное-оценивание-исходной-версии).

Git игнорирует новые результаты в `runs/`, `outputs/` и `optimized_agent/`,
а также локальный корпус в `data/2wiki/`. Отслеживаемые демонстрационные файлы
в `outputs/` используются примерами и тестами.

## Инфраструктура API

| Компонент | Назначение |
|---|---|
| `Dockerfile`, `.dockerignore` | Образ приложения и отдельная среда Skim. В сборку входит пример JSON-конфигурации. Корпус и `.env` исключены. |
| `compose.yaml`, `.env.example` | Сервисы `db` и `app`, шаблон переменных, проверки готовности, каталог данных и тома `pgdata`, `experiments`, `indexes`. |
| `docker/entrypoint.sh` | Выбор `check`, `pipeline`, `api-check` или `api`. В последнем режиме запускает миграции, seed и Uvicorn. |
| `docker/verify.sh`, `docker/test_db.sh` | Проверки инфраструктуры с `examples.check_infra` и HTTP, отдельный запуск тестов миграций и репозиториев. |
| `alembic.ini`, `migrations/` | Настройка Alembic, начальная схема (`0001`), этапы эксперимента, статус и счётчики оценки версий (`0002`). |
| `app/api/` | Сборка маршрутов, зависимости авторизации, пагинации и сервисов. `validation.py` исключает входные значения из ответов валидации. |
| `app/db/` | `models.py` описывает ORM, `session.py` настраивает подключение, `seed.py` создаёт начального пользователя. Репозитории работают с PostgreSQL через SQLAlchemy и psycopg. |
| `app/modules/auth/` | Хеширование и проверка пароля, выдача JWT, определение активного пользователя. |
| `app/modules/experiments/` | Параметры окружения (`config.py`), контракты (`entities.py`), допуск задач (`executor.py`), запуск (`service.py`), проекция состояния и чтение метрик (`results.py`), работа с файлами и ZIP (`artifacts.py`), сравнение версий (`comparison.py`). |
| `app/modules/inference/` | Запуск выбранной версии на одном вопросе через Runner, запись вызова, история и статистика. |

`run_server.py` создаёт FastAPI-приложение. В lifespan создаются engine,
фабрика коротких сессий SQLAlchemy и репозиторий экспериментов. После
восстановления прерванных записей создаётся исполнитель с одним слотом для
эксперимента или forward. Модельный клиент используется внутри конкретного
вызова pipeline, а не как глобальный клиент lifespan. Прикладные сущности и
протоколы репозиториев остаются в соответствующих модулях, Pydantic-схемы —
в `app/api/endpoints/<module>/schemas.py`. Подробности в
[контракте API](API_INTEGRATION.md).

### Путь запроса от API до результатов

1. `POST /experiments` передаёт параметры и ID владельца в `ExperimentService`.
   Сервис проверяет данные и профиль, резервирует слот и создаёт в PostgreSQL
   запись `pending` с отдельным `work_dir`. После постановки задачи API возвращает ID.
2. Фоновый поток переводит эксперимент в `running` и вызывает `run_pipeline`.
   Оркестратор пишет снимки входов, версии и отчёты под `ARTIFACT_ROOT/<work_dir>/`.
   При сохранении состояния callback `on_checkpoint` передаёт этап и сводки
   в репозиторий. Модули pipeline не открывают сессии БД.
3. После экспорта `complete` связывает итог с ID принятой версии в БД.
   При сбое сервис пытается записать `failed`. Чтение метрик, сравнение
   и скачивание используют метаданные владельца и файлы эксперимента.
4. `POST /forward` использует тот же слот, код выбранной версии, сохранённый
   корпус и индекс. Ответ или код ошибки вызова сохраняется в `forward_history`.
