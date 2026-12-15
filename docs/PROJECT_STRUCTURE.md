# Структура проекта 180

В репозитории реализован локальный pipeline оптимизации промптов L1. Он запускает
агента, оценивает ответы, диагностирует сбои и проверяет предложенное изменение
на той же выборке. FastAPI, хранение в БД и запуск сервера описаны в разделе
[«Запланированная инфраструктура»](#запланированная-инфраструктура).

## Фактическое дерево репозитория

```text
project/
├── app/
│   ├── __init__.py
│   ├── __main__.py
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
├── tests/
├── examples/
├── data/
├── docs/
├── outputs/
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
uv run --locked python -m unittest discover -s tests
```

## Реализованный pipeline

Каноническая точка входа — `app.modules.optimization_pipeline.run_pipeline()`.
Она принимает готовый `LLMService`, конфигурацию эксперимента, рабочую папку и
необязательный путь к сохранённому baseline.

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

В диаграмме стрелка означает импорт. Для `common` перечислены используемые
части пакета.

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

- `uv run --locked python -m app` запускает CLI Runner.
- `uv run --locked python -m examples.run_pipeline` запускает эксперимент с ZIP
  2Wiki или с сохранённым baseline. Последовательный и параллельный режимы,
  параметры модели и команды запуска описаны в [README](../README.md#пробный-запуск-оптимизации-skim).
- `uv run --locked python -m app.modules.optimizer` запускает Optimizer
  по готовому диагнозу и снимку исходников. Параметры приведены в
  [контракте L1](prompt_optimizer_interface.md#cli).

Пример pipeline пишет каждый запуск в `runs/pilot_*/experiment`.
Прямой вызов `run_pipeline()` использует переданный `work_dir` или корневой
`outputs/`. В рабочей папке сохраняются `experiment.json`, снимки входов
в `inputs/`, данные baseline и итераций. В режиме батчей результаты сначала
пишутся в каталоги `batches/`, а затем на уровне версии публикуются общие
отчёты и `evaluator/progress.json`.

`--from-baseline` использует сохранённый общий отчёт Runner, зафиксированные
входы и доступный прогресс оценки. Условия продолжения описаны в
[документации Evaluator](evaluator.md#повторное-оценивание-исходной-версии).

Git игнорирует новые результаты в `runs/`, `outputs/` и `optimized_agent/`,
а также локальный корпус в `data/2wiki/`. Отслеживаемые демонстрационные файлы
в `outputs/` используются примерами и тестами.

## Запланированная инфраструктура

Структура ниже описывает запланированные компоненты сервиса.

```text
project/
├── app/
│   ├── api/
│   │   ├── endpoints/
│   │   │   └── optimization/
│   │   │       ├── router.py
│   │   │       └── schemas.py
│   │   ├── dependencies/
│   │   │   ├── providers.py
│   │   │   └── services.py
│   │   └── router.py
│   ├── core/
│   │   ├── config.py
│   │   ├── database.py
│   │   └── logger.py
│   └── models/
│       └── base.py
├── migrations/
└── run_server.py
```

Допустимое направление зависимостей для полной архитектуры сервиса —
`api → modules → common → models → core`. Верхние слои могут импортировать
нижние. Pydantic-схемы размещаются рядом с обработчиками в
`app/api/endpoints/<module>/schemas.py`. В `app/models/` будут базовый класс
SQLAlchemy и ORM-модели таблиц, а в корневом `migrations/` — миграции схемы БД.
Существующие прикладные dataclass-сущности остаются внутри своих модулей.

`run_server.py` будет собирать FastAPI-приложение и подключать маршруты через
`app/api/router.py`. В lifespan будут создаваться общий LLM-клиент, подключение
к БД, фабрика сессий и необходимые HTTP-клиенты. Ресурсы будут доступны через
`app.state`. Провайдеры в `app/api/dependencies/` передадут их обработчикам и
прикладным сервисам. Обработчик запроса на оптимизацию вызовет существующий
`run_pipeline()`.
