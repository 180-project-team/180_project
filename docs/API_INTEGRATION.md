# Контракт командной интеграции API

Точка входа ASGI — `run_server:app`. Провайдеры подключены к PostgreSQL через синхронный SQLAlchemy и psycopg. Миграции Alembic находятся в `migrations/`, репозитории — в `app/db/repositories/`.

## HTTP API

[Пошаговый запуск и примеры запросов](RUN_EXPERIMENT.md) рассчитаны на Docker Compose.
[Справочник публичного API](API.md) содержит клиентский сценарий и примеры ответов.
Схема запущенного сервиса доступна по `/openapi.json`, Swagger UI — по `/docs`.
В [маршрутизаторе](../app/api/router.py) подключены пять групп, всего 13 операций.
По умолчанию запросы с телом и ответы используют JSON. Исключения — форма
получения токена, скачивание ZIP и пустой ответ `204`.

### Открытые операции

| Метод и путь | Вход | Результат |
|---|---|---|
| `GET /health` | — | `200`, поля `status`, `app` и `database` равны `ok`. При недоступности БД — `503`, `app=ok`, поля `status` и `database` равны `unavailable`. |
| `GET /info` | — | `200`, поля `name`, `description`, `agent`, `dataset` и `optimization`. |
| `POST /auth/register` | `username` (3–50 символов без пробельных и управляющих ASCII), `password` (8–128 символов) | `201` с `id` и `username`. Занятый логин даёт `409`. |
| `POST /auth/token` | Форма `application/x-www-form-urlencoded` с `username` и `password`. Допустимы `grant_type=password`, `scope`, `client_id`, `client_secret`. | `200` с `access_token` и `token_type="bearer"`. Неверные данные или неактивная учётная запись дают `401`. |

`dataset` содержит `name`, `description` и `available_questions`.
Проверяются непустой файл корпуса, вопросы, уникальность ID и непустые
`reference_answer`. При недоступности или ошибке разметки число вопросов и
верхняя граница выборки равны `null`. Это не проверка индексации или LLM.
`optimization` содержит `level="L1"`, `metrics`, `stopping_modes`, границы
`max_iterations` и `sample_size` (`minimum`, `maximum`), а также ограничения
`improvement_threshold` (`exclusive_minimum=0`, `finite=true`).

### Операции владельца

Передавать `Authorization: Bearer <access_token>`. JWT подписан HS256,
`sub` содержит ID пользователя, `exp` задаёт срок действия 30 минут. При каждом
обращении проверяется активность пользователя. Для нового токена повторить вход.
Использовать возвращённые сервером строки ID без преобразований. В URL и теле
запросов `ArtifactId` исключает пустую строку, пробельные символы, слеши,
обратные слеши и управляющие символы ASCII.

| Метод и путь | Вход | Результат |
|---|---|---|
| `POST /experiments` | Тело `ExperimentCreate`, см. ниже | `202` с `experiment_id` и `status="pending"`. Выполнение фоновое. |
| `GET /experiments` | Необязательные `id` (непустая строка), `status` (`pending`, `running`, `completed`, `failed`), `target_metric`, `offset`, `limit` | `200`, страница элементов `ExperimentSummary`. Фильтр `id` также возвращает страницу. |
| `GET /experiments/{id}/metrics` | ID эксперимента, необязательные `version_id` и `version_status` (`baseline`, `accepted`, `rejected`) | `200`, `ExperimentMetrics` с версиями и итерациями. |
| `GET /experiments/{id}/final` | ID эксперимента | `200`, `application/zip` из `final_agent/` только для `completed` с опубликованной итоговой версией. |
| `GET /models/compare` | Обязательные `version_a`, `version_b`, необязательная `metric` | `200`, `ModelComparison` с оценками и разницей промптов. |
| `POST /forward` | `version_id` и строка `question` (1–4096 символов после обрезки крайних пробелов) | `200` после выполнения, поля `call_id`, `version_id`, `duration_ms`, `answer`. |
| `GET /history` | Необязательные `version_id`, `status` (`ok` или `error`), `offset`, `limit` | `200`, страница вызовов. У элемента есть поля ответа forward, а также `question`, `status`, `error` и `created_at`. При ошибке `answer=null`. |
| `GET /stats` | — | `200`, поля `count`, `success_count`, `error_count`, `mean_ms`, `p50_ms`, `p90_ms`, `p95_ms`, `p99_ms`. |
| `DELETE /history` | — | `204` без тела, в том числе при пустой истории. Удаляет все записи вызовов владельца. |

У обеих страниц есть `items`, `total`, `offset` (от 0, по умолчанию 0)
и `limit` (1–100, по умолчанию 10). Устаревший `skip` используется в запросе
при отсутствии `offset` и дублирует его в ответе. Нулевая выборка после фильтров
даёт `items=[]` и `total=0`. Отдельного `GET /experiments/{id}` нет.

### Конфигурация, версии и итерации

`ExperimentCreate` требует `target_metric`, `stopping_mode` и целое
`sample_size` от 1 до `dataset.available_questions`. Допустимые метрики
для запуска, фильтра и сравнения — `fact_recall`, `fact_precision`,
`retrieval_fact_recall` и `faithfulness`. Для `max_iterations` передать
одноимённое целое поле от 1 до 5. Для `auto` схема требует только конечное
положительное число `improvement_threshold`, но [запуск отключён](#режим-auto).
Поле другого режима полностью исключить, даже `null` приводит к `422`.
Строки вместо чисел и лишние поля запрещены. Лишние поля также запрещены
при регистрации и в `POST /forward`. Модель, пути и батчи задаёт сервер.

- Поля `ExperimentSummary` совпадают с [`ExperimentRecord`](#внутренние-сущности),
  включая `current_stage` и `current_iteration`. В ответе `configuration`
  содержит оба параметра остановки, неиспользуемый равен `null`.
  `iterations_count` учитывает завершённые попытки, включая попытки без кандидата.
  `baseline_metric_value` появляется после оценки baseline. При завершении
  `final_metric_value` и `final_version_id` соответствуют последней принятой версии,
  `improvement` сравнивает её с baseline (0 при экспорте самого baseline).
- `ExperimentMetrics` содержит `experiment_id`, `status`, `target_metric`,
  `final_version_id`, `versions` и `iterations`. При отсутствии публикаций —
  `409`. Неизвестный `version_id` для этого эксперимента даёт `404`.
  Фильтры применяются совместно. Если по статусу совпадений нет,
  оба массива пусты.
- В `versions` каждый `VersionMetrics` содержит `version_id`, `parent_version_id`,
  `iteration`, `status` (`baseline`, `accepted`, `rejected` или `null` до решения),
  `evaluation_status` (`running`, `completed`, `failed`), `expected_questions`,
  `evaluated_questions`, `total_questions`, `successful_questions`,
  `failed_questions`, `metrics` и `improvement`. Оценки по каждой из четырёх
  метрик представлены парой `mean` и `count`, без оценок — `null` и 0.
  `expected_questions` берётся из `sample_size`. `total_questions` совпадает с
  `evaluated_questions`. У baseline `iteration=0`, родитель и прирост равны `null`.
- В `iterations` попадают завершённые попытки. Поля — `iteration`,
  `version_id`, `parent_version_id`, `status="completed"`, `accepted`,
  `optimizer_status` (`proposed`, `skipped`, `rejected`, `error` или `null`)
  и `improvement`. Без фильтров включаются и попытки без физического кандидата
  с `version_id=null`, `accepted=false`, `improvement=null`.
  `proposed` означает прохождение проверки Optimizer. Решение о принятии —
  отдельный этап. Прирост кандидата измеряется относительно родителя.
  [Правила принятия и остановки](../README.md#режимы-работы).

Для [экспорта](../app/modules/experiments/artifacts.py) используется список
разрешённых файлов Skim. Архив содержит `LICENSE`, `README.md`, `pyproject.toml`,
Python-файлы пакета `agent_search`, промпты задач, описания инструментов и
разрешённые патчи обучения. Индексы, данные и отчёты эксперимента не включаются.
Временный ZIP удаляется после отправки.

### GET /models/compare

Передать **ID физических версий**, включая при необходимости отклонённую.
Для сравнения и forward нужны `evaluation_status=completed` и установленный
статус версии (`baseline`, `accepted` или `rejected`). Сам эксперимент может
ещё выполняться или завершиться ошибкой.
Повторного вызова LLM при сравнении нет.

`version_a` и `version_b` в ответе — объекты `VersionMetrics`.
Их собственное `improvement` относится к родителю по целевой метрике
эксперимента. Верхнее `improvement` относится к выбранной `metric`
(по умолчанию `fact_recall`) и направлению **B минус A**.
[Сравнение](../app/modules/experiments/comparison.py) использует сохранённые
`evaluator/results.jsonl` и ID из `inputs/evaluation_dataset.jsonl`.

| Условия | `comparable` | `reason` | `improvement` |
|---|---|---|---|
| Один эксперимент, все ожидаемые ID и числовые пары | `true` | `null` | Среднее разностей по вопросам |
| Наборы ID расходятся со снимком | `false` | `different_ids` | `null` |
| Наборы ID совпали, есть пропуски оценок или ошибки вопросов | `false` | `incomplete_scores` | `null` |
| Разные эксперименты владельца | `false` | `unknown_evaluation_context` | `null` |

`expected_count` — число ожидаемых ID, `paired_count` — число полных пар
среди них. Для разных экспериментов оба поля равны `null`.
Несопоставимость при корректных артефактах даёт `200`. Массив `changes`
содержит один объект с `path="agent_search/tasks/research/prompt.md"` и `diff`
в формате unified diff. При одинаковых промптах массив пуст.
Разница строится по файлам A и B, включая несопоставимые версии.

### Ошибки и ограничения

У HTTP-ошибок маршрутов поле `detail` содержит сообщение, у `422` — список
с `type`, `loc` и `msg` без переданных значений. У `/health` своя схема.

| Код | Когда возникает |
|---|---|
| `401` | Нет действующего Bearer-токена, неверные учётные данные или пользователь неактивен. Заголовок `WWW-Authenticate: Bearer`. |
| `404` | Запрошенный отдельный эксперимент или версия не найдены либо принадлежат другому пользователю. |
| `409` | Занятый логин или исполнитель, неопубликованный результат, отсутствие или несовместимость профиля запуска forward. |
| `422` | Ошибка схемы, фильтра или пагинации, превышение доступной выборки. |
| `500` | Нарушена целостность опубликованных артефактов, например отсутствует обязательный файл. |
| `502`, `504` | Ошибка агента или подтверждённый таймаут адаптера при forward соответственно. |
| `503` | Недоступность авторизации, хранилища, исполнителя, данных, конфигурации модели либо режима `auto`. |

Forward использует сохранённую папку версии, `inputs/corpus.jsonl` и
`skim_indexes/`. Текущие модель, адрес и при наличии ревизия Skim должны
совпадать с профилем. `duration_ms` охватывает весь `run_one`, включая запуск
и остановку адаптера. С момента попытки старта адаптера сервис записывает
также неуспехи (`agent_failed`, `agent_timeout`). Отказ до старта не добавляет
вызов. При сбое записи истории возможен `503` уже после обращения к модели.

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

Пока pipeline в состоянии `running`, оркестратор сначала записывает
`experiment.json`, затем вызывает `on_checkpoint`. Управляющий поток передаёт
`ExperimentCheckpoint` в `save_checkpoint`. В БД версии обновляются по локальным
ключам `baseline`, `iteration_001` и т. д. с сохранением UUID. Первая публикация
версии возможна до получения оценок. Завершение фиксируется отдельно в `complete`.

- При последовательном запуске после Runner сохраняется путь к результатам.
  Публикация счётчиков и метрик происходит после завершения Evaluator для всей версии.
- В режиме батчей потоки пишут локальные файлы. Сводка и счётчики попадают в БД
  после общей агрегации всех батчей версии. При исключении выполняется попытка
  собрать частичную сводку из доступных оценок батчей с полными наборами ID.
  У частичной оценки `evaluation_status=failed`. При аварийном завершении
  процесса этот шаг может не выполниться.
- `/experiments/{id}/metrics` доступен и в состояниях `running` и `failed`
  при наличии публикаций. Для незавершённых и частичных оценок используются
  сводки из БД, для завершённых читается `summary.json`. Для сведений об
  итерациях используется также `experiment.json`. Файлы нужны и после записи
  метаданных в PostgreSQL.

При ошибке контрольной точки дальнейшие шаги не запускаются. Возможные коды
`error` после создания записи — `submission_failed`, `start_failed`,
`pipeline_failed`, `result_persistence_failed` и `interrupted`. HTTP `202`
не гарантирует успешный исход. При `mark_failed` и `fail_interrupted`
незаконченные оценки соответствующих версий переводятся из `running` в `failed`.
Уже опубликованные полные оценки сохраняют `completed`.

При обновлении с `0001` [миграция 0002](../migrations/versions/0002_experiment_checkpoints.py)
добавляет счётчики вопросов со значением 0 без пересчёта старых версий.
Для ранее завершённых оценок сверять их с `summary.json` или ответом
`GET /experiments/{id}/metrics`.

Пользователи регистрируются через `POST /auth/register`, seed идемпотентен.
Внешние ключи удаляют связанные записи при удалении пользователя или эксперимента;
файлы при этом не удаляются. `DELETE /history` очищает только историю владельца.

## Обработка запроса истории

При `GET /history?status=ok&limit=10&offset=0` зависимость `get_current_user`
проверяет JWT и передаёт маршруту пользователя. Общая зависимость
`get_pagination` валидирует параметры страницы. Через `Depends` и
`get_session_factory` репозиторий `SQLAlchemyForwardStore` получает фабрику
сессий из lifespan приложения. Маршрут передаёт идентификатор пользователя,
фильтры и параметры страницы в `InferenceService`, который запрашивает строки
у репозитория. Схема Pydantic `ForwardHistoryResponse` описывает JSON-ответ
в OpenAPI. Устаревшее поле `skip` дублирует публичный `offset`.


## Окружение и модельный endpoint

| Переменные | Назначение |
|---|---|
| `APP_MODE`, `JWT_SECRET` | `APP_MODE=api` включает обязательную проверку непустого JWT-секрета при startup. Тот же секрет требуется для выдачи и проверки JWT. В Docker `api-check` тоже включает эту проверку, но пропускает миграции и seed. |
| `DATA_ROOT`, `ARTIFACT_ROOT` | По умолчанию `data/2wiki` и `runs/experiments`. В датасете нужны `selected_documents.jsonl` и `selected_questions_expanded.jsonl`. API хранит снимки входов и `skim_indexes` внутри каталога эксперимента. Каталог артефактов должен переживать перезапуск. |
| `AGENT_ROOT`, `SKIM_PYTHON`, `SKIM_REVISION` | Доверенный исходный каталог и интерпретатор отдельного окружения Skim. Ревизия из окружения сохраняется в профиле и сверяется при forward, если профиль содержит ревизию. |
| `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY` | Обязательные модель и HTTP(S) endpoint. Ключ передаётся из окружения, для локальной модели при его отсутствии используется `EMPTY`. URL с учётными данными, query или fragment отклоняется. |
| `GEMINI_API_KEY`, `LLM_TIMEOUT_SECONDS` | Для нативного Gemini ключ должен совпадать с используемым `LLM_API_KEY`. API передаёт `LLMService` таймаут по умолчанию 180 секунд. `question_timeout` Skim задаётся профилем эксперимента. |
| `DATABASE_URL`, `PGPASSWORD` | URL SQLAlchemy/psycopg и пароль PostgreSQL, который Compose передаёт отдельно. |
| `INDEX_ROOT`, `DEMO_USERNAME`, `DEMO_PASSWORD`, `SEED_MODULE` | `INDEX_ROOT` используется в CLI и проверках Docker. API использует индекс из каталога эксперимента. В режиме `api` entrypoint запускает seed после миграций. `app.db.seed` требует непустые логин и пароль и не меняет пароль существующего пользователя. |

Эксперименты и forward используют общую проверку модельной конфигурации для закреплённой версии Skim `4794575e5de52251e97b3dd6bb1482f3b142a960`. Имена с префиксом `gpt-`, `o1`, `o3`, `o4` или `chatgpt` требуют `https://api.openai.com/v1`. Префикс `gemini` требует `https://generativelanguage.googleapis.com/v1beta/openai` и совпадения двух ключей. Проверка префикса регистронезависима. Для локального OpenAI-совместимого сервера подходит нейтральное имя вроде `qwen3:8b`. Для OpenRouter используются квалифицированные имена вроде `openai/gpt-4o-mini` и `google/gemini-2.5-flash` с адресом `https://openrouter.ai/api/v1`. Несовместимая конфигурация получает `503` до запуска. Forward также требует пригодный сохранённый профиль и его совместимость с настройками развёртывания.

## Режим `auto`

Публичный `POST /experiments` временно возвращает `503` для валидного запроса с `stopping_mode="auto"` до введения серверного лимита, до создания записи и резервирования слота. `GET /info` перечисляет только `max_iterations`. Запрос и Swagger сохраняют схему `auto` с `improvement_threshold`, а ошибки схемы по-прежнему дают `422`.

В [локальном pipeline](../README.md#режимы-работы) `auto` доступен при прямом
вызове с конфигурацией. CLI-примеры принудительно задают `max_iterations=1`.

### План включения auto в API

После согласования с владельцем pipeline добавить необязательное внутреннее поле лимита в `ExperimentConfig` с валидацией и чтением из JSON. Для запусков через API задавать предел **5** на сервере. Проверять предел в `Orchestrator._should_stop()` после записи результата очередной итерации и обычной проверки двух последовательных неудач. Использовать отдельную причину `auto_iteration_limit`. Сохраняются текущий порог принятия, ранняя остановка при отсутствии кандидата и экспорт последней принятой версии. После проверки лимита в pipeline можно вернуть `auto` в список доступных режимов. Тесты должны покрыть предельную итерацию, раннее завершение по обычным причинам и выбор итогового агента.

## Зависимости и запуск

Runtime API, SQLAlchemy, `psycopg[binary]` и Alembic описаны в `pyproject.toml`, версии — в `uv.lock`. При изменении зависимостей выполнить `uv lock`. Запуск через Docker описан в [руководстве](RUN_EXPERIMENT.md).

```sh
sh docker/test_db.sh
sh docker/verify.sh
```

Первый скрипт проверяет миграции и репозитории в отдельной тестовой БД. Второй
проверяет инфраструктуру, постоянство томов, HTTP, регистрацию и доступность
PostgreSQL. Он также проверяет, что без действительного JWT история сохраняется,
а после удаления и пересоздания контейнеров через API видна только сохранённая
история второго пользователя. Оба скрипта работают без вызовов модели.

## Проверки при интеграции

- При запуске вне Docker синхронизировать чистое окружение через `uv sync --locked` и проверить `uv lock --check`. Задать переменные окружения процесса, в том числе `APP_MODE=api`, `JWT_SECRET` и `DATABASE_URL` для отдельной доступной БД. До запуска `uv run --locked uvicorn run_server:app --workers 1` выполнить `uv run --locked python -m alembic upgrade head` и, если нужен начальный пользователь, `uv run --locked python -m app.db.seed` с данными demo. Uvicorn сам не выполняет Docker entrypoint.
- Проверить вход, подпись JWT, изоляцию двух владельцев и все 13 операций в OpenAPI. Проверить `/health` при доступной и недоступной PostgreSQL.
- Проверить SQL-транзакции `create_pending → mark_running → complete`, целостность версий и потерю ответа commit. Смоделировать двойной отказ записи. На следующем запуске проверить идемпотентное восстановление, сохранность файлов и допуск задач только после успешного `fail_interrupted()`.
- Проверить на реальном адаптере сортировку, `total`, идемпотентность записи forward, точные квантили, пустое распределение и удаление истории одного владельца.
- Офлайн проверить конкуренцию `POST /experiments` и `POST /forward`, отклонение несовместимых endpoint, `503` для `auto` и выдачу доступных режимов. Пересоздать контейнер с теми же томами БД и артефактов и проверить метрики, экспорт и историю.
- Запустить накопленные API-тесты, регрессию pipeline, Ruff и `git diff --check`.
