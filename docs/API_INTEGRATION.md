# Контракт командной интеграции API

Точка входа ASGI — `run_server:app`. Провайдеры подключены к PostgreSQL через синхронный SQLAlchemy и psycopg. Миграции Alembic находятся в `migrations/`, репозитории — в `app/db/repositories/`.

## Интерфейсы хранилищ

```python
class UserStore(Protocol):
    def find_by_username(self, username: str) -> UserAccount | None: ...
    def find_by_subject(self, subject: str) -> UserAccount | None: ...
    def create_user(self, username: str, password_hash: str) -> UserAccount | None: ...


class ExperimentStore(Protocol):
    def fail_interrupted(self) -> None: ...
    def create_pending(
        self, owner_id: str, configuration: ExperimentParameters, work_dir: str
    ) -> str: ...
    def mark_running(self, owner_id: str, experiment_id: str) -> None: ...
    def complete(
        self, owner_id: str, experiment_id: str, result: ExperimentResult
    ) -> None: ...
    def mark_failed(self, owner_id: str, experiment_id: str, reason: str) -> None: ...
    def list_experiments(
        self, owner_id: str, *, experiment_id: str | None,
        status: ExperimentStatus | None, target_metric: str | None,
        skip: int, limit: int,
    ) -> tuple[list[ExperimentRecord], int]: ...
    def get_experiment(self, owner_id: str, experiment_id: str) -> StoredExperiment | None: ...
    def get_experiment_by_version(
        self, owner_id: str, version_id: str
    ) -> StoredExperiment | None: ...


class CheckpointStore(Protocol):
    def save_checkpoint(
        self, owner_id: str, experiment_id: str, checkpoint: ExperimentCheckpoint
    ) -> None: ...


class ForwardStore(Protocol):
    def save_call(self, call: ForwardCall) -> None: ...
    def list_calls(
        self, owner_id: str, *, version_id: str | None, status: ForwardStatus | None,
        skip: int, limit: int,
    ) -> ForwardPage: ...
    def get_stats(self, owner_id: str) -> ForwardStats: ...
    def delete_calls(self, owner_id: str) -> int: ...
```

Возвращаемые идентификаторы — канонические строки. Преобразование к типу PK остаётся в адаптере. Пользовательские запросы к данным ограничиваются `owner_id` из авторизации. Одиночное чтение возвращает `None` для отсутствующего или чужого ресурса. Для `find_by_subject` это также результат при непригодном формате ID. Списки возвращают пустую страницу для нуля совпадений. При сбоях `UserStore` поднимает `AuthenticationUnavailable`, `ExperimentStore` и `ForwardStore` — `ExperimentUnavailable`. При конфликте допуска создания эксперимента предусмотрен `ExperimentBusy`.

### Внутренние сущности

Результаты адаптеров отделены от DB-сессий. Подробные отчёты и исходники агента остаются в файловых артефактах.

- `UserAccount` содержит `id, username, password_hash: str` и `is_active: bool`. `CurrentUser` передаёт обработчикам только `id, username: str`.
- `ExperimentParameters` содержит `target_metric: str`, `stopping_mode: StoppingMode`, `sample_size: int`, `max_iterations: int | None` и `improvement_threshold: float | None`. `StoppingMode` — `max_iterations` или `auto`. `ExperimentStatus` — `pending/running/completed/failed`.
- `ExperimentRecord` содержит `experiment_id: str`, `status: ExperimentStatus`, `configuration: ExperimentParameters`, `created_at: datetime`, `started_at, finished_at: datetime | None`, `iterations_count: int`, `baseline_metric_value, final_metric_value, improvement: float | None` и `final_version_id, stop_reason, error: str | None`.
- `ExperimentResult` содержит `run_id, final_version_key, final_agent_path, report_path: str`, `iterations_count: int`, `stop_reason: str | None`, `baseline_metric_value, final_metric_value: float`, `improvement: float | None`, `versions: tuple[VersionResult, ...]` и `skim_profile: SkimProfile | None`.
- `VersionResult` содержит локальные ключи `key: str`, `parent_key: str | None`, `iteration: int`, `status: VersionStatus | None`, `agent_path: str`, `runner_results_path, evaluation_results_path, evaluation_summary_path, patch_path: str | None`, `metrics: dict[str, MetricSummary]` и `target_metric_value, improvement: float | None`. `VersionStatus` — `baseline/accepted/rejected`. У `MetricSummary` поля `mean: float | None` и `count: int`. `StoredVersion` добавляет к `result: VersionResult` публичные `version_id: str` и `parent_version_id: str | None`.
- `StoredExperiment` содержит `owner_id, work_dir: str`, `record: ExperimentRecord`, `versions: tuple[StoredVersion, ...]`, `report_path, final_agent_path: str | None` и `skim_profile: SkimProfile | None`. `SkimProfile` хранит `model, api_base: str`, `max_steps: int`, `question_timeout: float`, стратегию `sieve_bm25` и `skim_revision: str | None`. Ключ модели остаётся в окружении.
- `ForwardCall` содержит `call_id, owner_id, version_id, question: str`, `answer: str | None`, `duration_ms: float`, `status: ForwardStatus`, `error: ForwardError | None` и `created_at: datetime`. Статусы — `ok/error`, безопасные ошибки — `agent_failed/agent_timeout`. Время создаётся в UTC. `ForwardPage` содержит `items: tuple[ForwardCall, ...]` и `total: int`. `ForwardStats` содержит `count, success_count, error_count: int` и `mean_ms, p50_ms, p90_ms, p95_ms, p99_ms: float | None`.

`work_dir` и пути артефактов сохраняются как относительные POSIX-пути внутри `ARTIFACT_ROOT`. Пути версий, отчётов и итогового экспорта также ограничены рабочим каталогом эксперимента. Метрики с отсутствующим значением сохраняют `None`.

Определения в коде приведены в [auth/service.py](../app/modules/auth/service.py), [experiments/entities.py](../app/modules/experiments/entities.py) и [inference/entities.py](../app/modules/inference/entities.py).

Дополнительно `ExperimentRecord` содержит `current_stage: str | None` и `current_iteration: int`. `StoredVersion` хранит `evaluation_status` (`running/completed/failed`), `expected_questions`, `evaluated_questions`, `successful_questions` и `failed_questions`. `ExperimentCheckpoint` передаёт текущий этап и сводки версий при сохранении состояния. Статус принятия кандидата до решения оркестратора равен `None`.

## Подключение адаптеров

- `get_user_store` и `get_forward_store` создают адаптеры на базе общей фабрики сессий; `None` при отсутствии БД приводит к `503` для операций соответствующих сервисов.
- Lifespan [приложения](../run_server.py) создаёт engine, фабрику сессий и один `SQLAlchemyExperimentStore`, выполняет восстановление перед запуском исполнителя. Для тестов можно передать отдельную фабрику хранилища в `create_app`.
- `check_database_health` выполняет `SELECT 1` с ограничением времени соединения и выполнения. `/health` возвращает `200` или `503`; успешная проба БД не запускает повторное восстановление.
- Адаптеры используют независимые короткие сессии. Пул соединений освобождается после ожидания исполнителя при shutdown. Через границу фонового потока передаются данные без привязки к ORM-сессии и потокобезопасный адаптер.

## Транзакции, допуск и восстановление

1. **Допуск.** `POST /experiments` и `POST /forward` используют один атомарно резервируемый слот в процессе API. Резервирование предшествует созданию `pending` и постановке фоновой задачи. `create_pending` возвращает ID после commit. Слот занят до завершения задачи, включая попытку записать её исход. Второй тяжёлый вызов получает `409`. Чтение и очистка истории работают вне слота. `POST /experiments` отвечает `202` после успешной постановки.
2. **Переходы эксперимента.** `mark_running` переводит только `pending → running`. `complete` переводит только `running → completed` и атомарно сохраняет метаданные эксперимента, физические версии, связи по `parent_version_id`, итоговый `final_version_id` и профиль. Локальные ключи версий из результата разрешаются в публичные ID в этой же транзакции. `mark_failed` обновляет только принадлежащую владельцу запись в `pending/running`, проставляет безопасную причину и `finished_at`.
3. **Потерянный ответ commit.** `mark_failed` может вызваться после исключения, хотя транзакция `complete` уже зафиксирована. Обновление должно содержать условие по текущему статусу в самой SQL-операции. Для `completed/failed` оно оставляет запись неизменной. Чтение статуса до безусловного UPDATE этой гарантии не даёт.
4. **Двойной отказ записи.** Если `complete` и последующий `mark_failed` недоступны и предыдущий commit не прошёл, запись может остаться `running`. API освобождает слот и сохраняет файлы. Состояние исправляет `fail_interrupted()` при следующем запуске. При ошибке постановки после commit `pending` API также пытается записать `failed`. Сценарий отказа и здесь покрывается восстановлением. Pipeline автоматически не перезапускается.
5. **`fail_interrupted()`.** Lifespan единственного экземпляра вызывает метод до создания исполнителя. В одной транзакции обновить оставшиеся `pending/running` **по всем владельцам** до `failed`, указать `error="interrupted"` и `finished_at`. Условие по статусу защищает терминальные записи и позволяет повторить операцию. Артефакты и данные версий сохраняются. Восстановление помечает работу прерванной и не продолжает её. При `ExperimentUnavailable` исполнитель остаётся недоступным до запуска приложения с успешным восстановлением. Оба тяжёлых маршрута в этот период возвращают `503`.
6. **Чтение и история.** Список экспериментов сортируется по `created_at DESC, experiment_id DESC`. История — по `created_at DESC, call_id DESC`. Для обоих `total` считается после фильтров, до пагинации, согласованно со страницей. `save_call` фиксирует одну запись и идемпотентен по `call_id`. Ошибка записи forward не приводит к автоматическому повтору запуска агента. `get_stats` считает все строки владельца и агрегирует длительности успешных вызовов через `AVG` и непрерывные квантили `percentile_cont`. Пустое распределение даёт `NULL` для длительностей. `delete_calls` удаляет только записи владельца одной транзакцией и возвращает число строк. Вызов, завершившийся после очистки, может добавить новую запись.

Текущий режим эксплуатации — **один экземпляр API и один Uvicorn worker**. Перед стартом нового экземпляра старый должен завершить работу. Слот находится в памяти процесса, поэтому параллельные реплики резервируют работу независимо, а startup-восстановление может захватить строки другого экземпляра. Распределённый допуск и восстановление потребуют отдельного контракта владения задачей.


### Промежуточные результаты

`save_checkpoint` сохраняет состояние и сводные метрики версий после публикации
этапов оркестратором. Версии обновляются по локальным ключам без создания новых
UUID при повторном сохранении. Батчи пишут только локальные артефакты; БД обновляет
управляющий поток. При падении батча сохраняются доступные сводки законченных
батчей, затем эксперимент помечается `failed`. При ошибке записи в БД дальнейшие
шаги не запускаются. `/experiments/{id}/metrics` возвращает опубликованные метрики
и для незавершённых экспериментов; `evaluation_status` и число оценённых вопросов
позволяют отличать частичный результат от полного.

Пользователи регистрируются через `POST /auth/register`, seed идемпотентен.
Внешние ключи удаляют связанные записи при удалении пользователя или эксперимента;
файлы при этом не удаляются. `DELETE /history` очищает только историю владельца.


## Окружение и модельный endpoint

| Переменные | Назначение |
|---|---|
| `APP_MODE`, `JWT_SECRET` | `APP_MODE=api` включает обязательную проверку непустого JWT-секрета при startup. Тот же секрет требуется для выдачи и проверки JWT. |
| `DATA_ROOT`, `ARTIFACT_ROOT` | По умолчанию `data/2wiki` и `runs/experiments`. В датасете нужны `selected_documents.jsonl` и `selected_questions_expanded.jsonl`. API хранит снимки входов и `skim_indexes` внутри каталога эксперимента. Каталог артефактов должен переживать перезапуск. |
| `AGENT_ROOT`, `SKIM_PYTHON`, `SKIM_REVISION` | Доверенный исходный каталог и интерпретатор отдельного окружения Skim. Ревизия из окружения сохраняется в профиле и сверяется при forward, если профиль содержит ревизию. |
| `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY` | Обязательные модель и HTTP(S) endpoint. Ключ передаётся из окружения, для локальной модели при его отсутствии используется `EMPTY`. URL с учётными данными, query или fragment отклоняется. |
| `GEMINI_API_KEY`, `LLM_TIMEOUT_SECONDS` | Для нативного Gemini ключ должен совпадать с используемым `LLM_API_KEY`. Таймаут `LLMService` по умолчанию 180 секунд. `question_timeout` Skim задаётся профилем эксперимента. |
| `DATABASE_URL`, `PGPASSWORD` | URL SQLAlchemy/psycopg и пароль PostgreSQL, который Compose передаёт отдельно. |
| `INDEX_ROOT`, `DEMO_USERNAME`, `DEMO_PASSWORD`, `SEED_MODULE` | Инфраструктурные настройки опубликованной Docker-ветки. API использует индекс из каталога эксперимента. Данные demo и seed относятся к инициализации PostgreSQL. |

Эксперименты и forward используют общую проверку модельной конфигурации для закреплённой версии Skim `4794575e5de52251e97b3dd6bb1482f3b142a960`. Имена с префиксом `gpt-`, `o1`, `o3`, `o4` или `chatgpt` требуют `https://api.openai.com/v1`. Префикс `gemini` требует `https://generativelanguage.googleapis.com/v1beta/openai` и совпадения двух ключей. Проверка префикса регистронезависима. Для локального OpenAI-совместимого сервера подходит нейтральное имя вроде `qwen3:8b`. Для OpenRouter используются квалифицированные имена вроде `openai/gpt-4o-mini` и `google/gemini-2.5-flash` с адресом `https://openrouter.ai/api/v1`. Несовместимая конфигурация получает `503` до запуска. Forward также требует пригодный сохранённый профиль и его совместимость с настройками развёртывания.

## Режим `auto`

Публичный `POST /experiments` временно возвращает `503` для валидного запроса с `stopping_mode="auto"` до введения серверного лимита, до создания записи и резервирования слота. `GET /info` перечисляет только `max_iterations`. Запрос и Swagger сохраняют схему `auto` с `improvement_threshold`, а ошибки схемы по-прежнему дают `422`.

После согласования с владельцем pipeline добавить необязательное внутреннее поле лимита в `ExperimentConfig` с валидацией и чтением из JSON. Для запусков через API задавать предел **5** на сервере. Проверять предел в `Orchestrator._should_stop()` после записи результата очередной итерации и обычной проверки двух последовательных неудач. Использовать отдельную причину `auto_iteration_limit`. Сохраняются текущий порог принятия, ранняя остановка при отсутствии кандидата и экспорт последней принятой версии. После проверки лимита в pipeline можно вернуть `auto` в список доступных режимов. Тесты должны покрыть предельную итерацию, раннее завершение по обычным причинам и выбор итогового агента.

## Зависимости и запуск

Runtime API, SQLAlchemy, `psycopg[binary]` и Alembic описаны в `pyproject.toml`, версии — в `uv.lock`. При изменении зависимостей выполнить `uv lock`. Запуск через Docker описан в [README](../README.md).

```sh
sh docker/test_db.sh
sh docker/verify.sh
```

Первый скрипт проверяет миграции и репозитории в отдельной тестовой БД. Второй проверяет инфраструктуру, постоянство томов, HTTP, регистрацию и доступность PostgreSQL без платных запросов к модели.

## Проверки при интеграции

- Синхронизировать чистое окружение через `uv sync --locked` и проверить `uv lock --check`. Запустить `uv run --locked uvicorn run_server:app` с одним worker.
- Применить миграции и проверить вход, подпись JWT, изоляцию двух владельцев и все 13 операций в OpenAPI. Проверить `/health` при доступной и недоступной PostgreSQL.
- Проверить SQL-транзакции `create_pending → mark_running → complete`, целостность версий и потерю ответа commit. Смоделировать двойной отказ записи. На следующем запуске проверить идемпотентное восстановление, сохранность файлов и допуск задач только после успешного `fail_interrupted()`.
- Проверить на реальном адаптере сортировку, `total`, идемпотентность записи forward, точные квантили, пустое распределение и удаление истории одного владельца.
- Офлайн проверить конкуренцию `POST /experiments` и `POST /forward`, отклонение несовместимых endpoint, `503` для `auto` и выдачу доступных режимов. Пересоздать контейнер с теми же томами БД и артефактов и проверить метрики, экспорт и историю.
- Запустить накопленные API-тесты, регрессию pipeline, Ruff и `git diff --check`.
