# Запуск эксперимента через Docker, FastAPI и PostgreSQL

## 1. Подготовка

Для запуска необходимы:

- копия репозитория с `compose.yaml` и запущенный Docker с Compose v2 и поддержкой `up --wait` (на macOS — Docker Desktop),
- подготовленный срез 2WikiMultiHopQA из архива `2wiki_checkpoint4.zip`,
- действующий API-ключ OpenRouter и достаточный баланс для обращений к модели,
- `unzip`, `openssl`, `curl` и для примеров в терминале `jq`.

При использовании Docker отдельно устанавливать Python, Java,
PostgreSQL и SkimSearchAgent не требуется.

Все команды выполняются из корня проекта в одном окне терминала (zsh или bash).
Для первой сборки нужен доступ в сеть. Сначала проверить версию Compose,
поддержку `--wait` и наличие утилит в `PATH`.

```bash
docker compose version
docker compose up --help | grep -- --wait
command -v unzip openssl curl jq
```

Если на macOS отсутствует `jq`, при установленном Homebrew выполнить `brew install jq`.
Можно также пройти сценарий в Swagger без `jq`. Выбрать один способ отправки
`POST /experiments`, чтобы случайно не запустить два платных эксперимента.

## 2. Подготовка датасета

Архив не входит в Git. Запросить у команды подготовленный срез с развёрнутыми
эталонами. Если данные уже распакованы, перейти к проверке файлов. Иначе
распаковать архив из каталога загрузок без перезаписи имеющихся файлов.

```bash
mkdir -p data/2wiki
unzip -n "$HOME/Downloads/2wiki_checkpoint4.zip" -d data/2wiki
```

Если архив находится в другом месте, изменить путь к нему.

Структура данных:

```text
data/
├── 2wiki/
│   ├── selected_documents.jsonl
│   ├── selected_questions_expanded.jsonl
│   └── ...
├── evaluation_dataset.jsonl
└── optimization_config_example.json
```

В `selected_documents.jsonl` каждый документ занимает одну строку JSON
(в подготовленном срезе есть `doc_id`, `title`, `text`). В
`selected_questions_expanded.jsonl` нужны уникальный непустой `id`, текст
`question` и развёрнутый `reference_answer`. API берёт первые `sample_size`
вопросов в порядке файла. `selected_questions.jsonl` нужен только для
[локального примера с ZIP](../README.md#пробный-запуск-оптимизации-skim).

```bash
test -s data/2wiki/selected_documents.jsonl &&
  test -s data/2wiki/selected_questions_expanded.jsonl &&
  echo 'Оба файла на месте'
```

Если сообщения нет, проверить, не появилась ли лишняя вложенная папка.
Compose монтирует `HOST_DATA_DIR` (по умолчанию `./data`) в `/data`
только для чтения. При другом расположении указать существующий родительский
каталог `2wiki/` и разрешить Docker Desktop доступ к нему.

## 3. Настройка окружения

Если файл `.env` отсутствует, создать его из шаблона.

```bash
if [ ! -e .env ]; then
  (umask 077 && cp .env.example .env)
fi
```

В редакторе сверить параметры с [.env.example](../.env.example).
Заменить все значения `your_...`. Ключ создать в разделе
[Keys](https://openrouter.ai/keys) OpenRouter и записать в `LLM_API_KEY`.
Переменные, экспортированные в текущей оболочке, имеют приоритет над `.env`.

```dotenv
POSTGRES_PASSWORD=your_database_password

APP_MODE=api
APP_PORT=8000
HOST_DATA_DIR=./data

LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_MODEL=qwen/qwen3-30b-a3b-instruct-2507
LLM_API_KEY=your_openrouter_api_key
LLM_TIMEOUT_SECONDS=180

GEMINI_API_KEY=

JWT_SECRET=your_random_jwt_secret
DEMO_USERNAME=demo
DEMO_PASSWORD=your_demo_password
SEED_MODULE=app.db.seed
```

Указанная модель использовалась при контрольном запуске
параллельного пайплайна. При необходимости можно указать
другую доступную совместимую модель.

На macOS для каждого из `POSTGRES_PASSWORD`, `JWT_SECRET` и `DEMO_PASSWORD`
по отдельности выполнить команду и вставить результат из буфера обмена
в соответствующее поле.

```bash
openssl rand -hex 32 | pbcopy
```

После вставки очистить буфер командой `pbcopy < /dev/null`.
В других системах можно использовать генератор менеджера паролей.
Seed проверяет, что логин и пароль не пусты и не состоят из пробелов.
Рекомендуется придерживаться правил `POST /auth/register` — логин 3–50
символов без пробельных и управляющих символов, пароль 8–128 символов.

JWT_SECRET используется для подписи токенов авторизации.
Его необходимо сохранять между перезапусками приложения.

После первой инициализации PostgreSQL изменение POSTGRES_PASSWORD
в .env не изменяет пароль существующей базы данных.

Аналогично, изменение DEMO_PASSWORD не изменяет пароль
уже созданного пользователя.

Файл `.env` и секреты не должны попадать в Git. Не выводить `.env`,
полный `docker compose config`, ключи или JWT в терминал и логи.

## 4. Настройка параллелизации

Для первого последовательного запуска оставить
[data/optimization_config_example.json](../data/optimization_config_example.json)
без изменений. Для батчей изменить только два поля этого JSON до сборки образа.

| Сценарий | `batch_size` | `max_workers` |
|---|---:|---:|
| Последовательно, без батчей (по умолчанию) | `null` | 1 |
| 4 вопроса, два батча | 2 | 2 |
| 100 вопросов, четыре батча | 25 | 4 |

Батчи идут в порядке выборки. Одновременно работают до
`min(max_workers, число батчей)` потоков. При `max_workers=1` батчи идут
по очереди, при `batch_size=null` число потоков не влияет на запуск.
Учитывать память для процессов Skim и лимиты провайдера.

API читает конфигурацию из `/srv/project/data/optimization_config_example.json`
в образе. После её изменения нужна новая сборка. Размер выборки, целевая метрика,
режим остановки и число итераций задаются в `POST /experiments`. Передача
`batch_size` или `max_workers` в этом запросе даст `422`.

## 5. Запуск приложения

Проверить конфигурацию Docker Compose:

```bash
docker compose config --quiet
```

Собрать образ и запустить оба сервиса в фоновом режиме.

```bash
docker compose up --build -d --wait
```

При запуске автоматически выполняются:

1. Запуск PostgreSQL.
2. Применение миграций Alembic.
3. Создание начального пользователя при его отсутствии.
4. Запуск FastAPI.

Проверить состояние контейнеров:

```bash
docker compose ps
```

Ожидается `healthy` для `db` и `app`. Если `app` завершился после
проверки, сверить `APP_MODE=api` (в шаблоне стоит `check`).
Команда `up --build` может пересоздать контейнеры, поэтому перед её
повторением дождаться окончания активных задач.

Просмотр логов приложения:

```bash
docker compose logs -f app
```

Ctrl+C завершает просмотр логов, но не останавливает контейнеры.

## 6. Проверка готовности

```bash
BASE_URL=http://127.0.0.1:8000
curl -sS "$BASE_URL/health"
```

Ожидаемый ответ:

```json
{
  "status": "ok",
  "app": "ok",
  "database": "ok"
}
```

Проверить информацию о датасете и доступных режимах оптимизации:

```bash
curl -fsS "$BASE_URL/info" | jq .
```

Открыть [Swagger UI](http://127.0.0.1:8000/docs) или
[схему OpenAPI](http://127.0.0.1:8000/openapi.json).
При другом `APP_PORT` заменить `8000` в `BASE_URL` и ссылках.
Проверить `dataset.available_questions` (для среза из 100 вопросов — `100`)
и `optimization.stopping_modes` (`["max_iterations"]`). При `null` вместо
числа вопросов проверить имена файлов, корпус, разметку и доступ к каталогу.
`/health` проверяет подключение к PostgreSQL, доступ к модели он не проверяет.

Проверить наличие ключа OpenRouter в запущенном контейнере без вывода значения.

```bash
docker compose exec -T app python -c '
import os
key = os.getenv("LLM_API_KEY", "").strip()
if key in ("", "EMPTY") or key.startswith("your_"):
    raise SystemExit("Задать LLM_API_KEY для OpenRouter")
print("Ключ задан")
'
```

Пустой ключ Compose заменяет на `EMPTY`. Проверка не обращается к провайдеру
и не подтверждает действительность ключа, баланс или доступность модели.
Если ключ добавлен в `.env` после запуска, дождаться завершения активных
задач, выполнить `docker compose up -d --wait app` и повторить проверку.
Команда `docker compose restart` сохраняет старое окружение контейнера.

Для экспериментов через API использовать `APP_MODE=api`. В режиме
`api-check` пропускаются миграции и seed, в `pipeline` запускается CLI.

## 7. Авторизация

### Swagger

Нажать **Authorize**, ввести `DEMO_USERNAME` и `DEMO_PASSWORD` из `.env`
в поля `username` и `password`, подтвердить вход и закрыть диалог.

Swagger автоматически получит JWT-токен через POST /auth/token
и будет использовать его для последующих запросов.

При необходимости можно создать нового пользователя через
POST /auth/register:

```json
{
  "username": "test_user",
  "password": "your_test_password"
}
```

После регистрации необходимо авторизоваться под новым пользователем.

Пользователь имеет доступ только к собственным экспериментам
и истории вызовов агента.

### Терминал

Использовать `BASE_URL` из раздела 6. Выполнить блок целиком, затем
вводить логин и пароль только после соответствующих приглашений.
`POST /auth/token` принимает поля формы. Пароль передаётся через стандартный
ввод, токен сохраняется в переменной оболочки. Функция `project180_api`
добавляет заголовок авторизации к следующим запросам.

```bash
set +x
set -o pipefail
project180_login() {
  local login_name login_pass
  unset TOKEN
  printf 'Логин: '
  IFS= read -r login_name || return 1
  printf 'Пароль: '
  IFS= read -r -s login_pass || return 1
  printf '\n'
  TOKEN=$(printf '%s' "$login_pass" |
    curl -fsS "$BASE_URL/auth/token" --data-urlencode "username=$login_name" \
      --data-urlencode 'password@-' | jq -er '.access_token // empty')
}

project180_api() {
  test -n "$TOKEN" || return 1
  printf 'Authorization: Bearer %s\n' "$TOKEN" | curl -fsS -H @- "$@"
}
project180_login && project180_api "$BASE_URL/experiments?limit=1" | jq '{total}'
```

При ошибке остановиться и проверить ответ перед переходом к следующему блоку.
JWT действует 30 минут. При `401` повторить `project180_login` под тем же пользователем.
Истечение токена не прерывает работающий эксперимент. Запускать его заново
для получения результатов не требуется.

## 8. Запуск эксперимента

**Запуск через OpenRouter расходует средства.** Начать с небольшой выборки.
В Swagger выбрать `POST /experiments` → **Try it out**, заменить всё тело
запроса и нажать **Execute**.

Для первого тестового запуска:

```json
{
  "target_metric": "fact_recall",
  "stopping_mode": "max_iterations",
  "sample_size": 4,
  "max_iterations": 1
}
```

Для запуска на 100 вопросах при наличии такой выборки заменить
`sample_size` на `100`. В режиме `max_iterations` исключить поле
`improvement_threshold`, даже если Swagger предлагает его со значением `null`.

Если выбран терминал, отправить тот же запрос один раз.

```bash
EXPERIMENT_ID=$(project180_api "$BASE_URL/experiments" -H 'Content-Type: application/json' \
  --data '{"target_metric":"fact_recall","stopping_mode":"max_iterations","sample_size":4,"max_iterations":1}' |
  jq -er '.experiment_id // empty') &&
  printf '%s\n' "$EXPERIMENT_ID"
```

При успешном принятии запроса сервер возвращает HTTP 202:

```json
{
  "experiment_id": "...",
  "status": "pending"
}
```

Сохранить `experiment_id`. Если запрос отправлен из Swagger, для дальнейших
команд в терминале пройти авторизацию и ввести полученный ID командой
`IFS= read -r EXPERIMENT_ID`. Если ответ потерян, проверить историю
`GET /experiments` до повторной отправки.

Эксперимент выполняется в фоновом режиме.
Закрытие Swagger не прерывает выполнение эксперимента.

У всех пользователей один общий слот на эксперимент или `POST /forward`.
При занятом слоте новый запуск получает `409`. Чтение результатов доступно.

Допустимое количество итераций оптимизации: от 1 до 5.

Режим `auto` в API временно отключён до реализации серверного лимита
итераций. Валидный запрос с этим режимом получает `503`.

## 9. Мониторинг через API

Использовать эндпоинты:

| Эндпоинт | Назначение |
|---|---|
| GET /experiments | История экспериментов |
| GET /experiments?id=... | Страница с одной записью в `items` или пустой список |
| GET /experiments/{id}/metrics | Метрики и версии агента |
| GET /models/compare | Сравнение двух опубликованных версий и разница промптов |
| GET /experiments/{id}/final | Архив итоговой версии агента |

В Swagger указывать `experiment_id` в поле `id`. В терминале периодически
повторять запросы статуса и метрик.

```bash
project180_api "$BASE_URL/experiments?id=$EXPERIMENT_ID" | jq '.items[0]'
project180_api "$BASE_URL/experiments/$EXPERIMENT_ID/metrics" |
  jq '.versions[] | {iteration, status, evaluation_status, expected_questions,
    evaluated_questions, successful_questions, failed_questions, metrics}'
```

Статусы эксперимента:

- pending — ожидает выполнения;
- running — выполняется;
- completed — завершён;
- failed — завершён с ошибкой.

Следить за `current_stage` и `current_iteration`. Номер 0 соответствует
baseline. `iterations_count` считает завершённые попытки. Пока нет первой
публикации, запрос метрик может возвращать `409`. После неё у новой версии
`evaluation_status=running`, счётчики могут долго оставаться нулевыми.

| Как запущена версия | Когда видны оценки и счётчики в API и БД |
|---|---|
| Без батчей | Runner публикует ответы всей версии. После завершения Evaluator оркестратор сохраняет сводку версии целиком. |
| Батчи, в том числе с одним потоком | У каждого батча свои файлы. Общие показатели появляются после завершения всех батчей и агрегации. У baseline в батчи входит и Diagnostics. |
| Ошибка батча или агрегации | Оркестратор пытается собрать `batches/partial_summary.json` из доступных полных оценок батчей и записать их в БД. Если таких оценок нет, счётчики могут остаться нулевыми. Эксперимент получает `failed`. |

`expected_questions` — размер выборки, `evaluated_questions` и `total_questions`
в ответе — число строк опубликованной оценки, включая ошибки.
`successful_questions` и `failed_questions` разделяют эти строки по статусу
Evaluator. У отдельной метрики может быть меньше значений — проверить `count`
рядом с `mean`. При ошибке ранее сохранённые результаты остаются доступны.
При `failed` проверить `error` эксперимента и файлы из следующего раздела.
Если `error=pipeline_failed` ещё до появления baseline, проверить логи
`app` и доступность модели. Перед началом pipeline `LLMService` запрашивает
`/models` по адресу `LLM_BASE_URL`. Эта проверка выполняется уже после
постановки эксперимента в очередь.

## 10. Проверка PostgreSQL и файлов

Для локальной диагностики при наличии доступа к Docker можно подключиться
к PostgreSQL. Прямой доступ к БД и файлам обходит разграничение прав API.
Передать `EXPERIMENT_ID` из раздела 8 в переменную `eid` клиента psql.

```bash
docker compose exec db psql -X -U project180 -d project180 -v eid="$EXPERIMENT_ID"
```

Посмотреть список таблиц:

```sql
\dt
```

Основные таблицы:

- users — пользователи;
- experiments — эксперименты и их конфигурации;
- agent_versions — версии агентов и сводные метрики;
- forward_history — история вызовов агента;
- alembic_version — текущая версия миграций.

Проверить состояние выбранного эксперимента.

```sql
SELECT
    id,
    work_dir,
    status,
    current_stage,
    current_iteration,
    baseline_metric_value,
    final_metric_value,
    improvement,
    final_version_id,
    stop_reason,
    error
FROM experiments WHERE id = :'eid';
```

Проверить сохранённые версии:

```sql
SELECT
    id,
    parent_version_id,
    iteration,
    status,
    evaluation_status,
    evaluated_questions,
    successful_questions,
    failed_questions,
    target_metric_value,
    improvement,
    patch_path
FROM agent_versions WHERE experiment_id = :'eid' ORDER BY iteration;
```

Проверить метрики:

```sql
SELECT
    experiment_id,
    version_key,
    metrics
FROM agent_versions WHERE experiment_id = :'eid' ORDER BY iteration;
```

Для выхода из PostgreSQL:

```sql
\q
```

### Файлы эксперимента

Имя рабочего каталога генерируется отдельно от `experiment_id` и `run_id`.
В терминале получить `work_dir` из БД и посмотреть опубликованные файлы.

```bash
WORK_DIR=$(docker compose exec -T db psql -XAt -U project180 -d project180 \
  -v ON_ERROR_STOP=1 -v eid="$EXPERIMENT_ID" <<'SQL'
SELECT work_dir FROM experiments WHERE id = :'eid';
SQL
)
RUN_DIR="/var/lib/project/experiments/$WORK_DIR"
test -n "$WORK_DIR" && docker compose exec -T app find "$RUN_DIR" -type f \
  \( -name experiment.json -o -name progress.json -o -name results.jsonl \
     -o -name '*summary.json' -o -name prompt.patch \)
```

После подготовки входов в каталоге появится `experiment.json`.
Проверить в нём текущий этап и фактические параметры батчей.

```bash
docker compose exec -T app cat "$RUN_DIR/experiment.json" |
  jq '{status, current_stage, iteration, batch_size: .config.batch_size,
       max_workers: .config.max_workers, stop_reason}'
```

Runner публикует `runner/results.jsonl` после обхода всей выборки или батча.
В ходе оценки Evaluator обновляет `evaluator/progress.json` после расчёта
отдельной метрики. В последовательном режиме после появления файла можно
посчитать вопросы baseline, для которых уже есть записи.

```bash
docker compose exec -T app cat "$RUN_DIR/baseline/evaluator/progress.json" |
  jq '.rows | length'
```

В число записей входят и вопросы с частичными оценками.
Для первого батча подставить `baseline/batches/batch_001` вместо `baseline`,
для кандидата — `iteration_001` или `iteration_001/batches/batch_001`.
Общий `progress.json` в режиме батчей появляется при объединении.
В `evaluator/results.jsonl` находятся оценки по вопросам, в `evaluator/summary.json` —
сводка. Каталог `iteration_001/diagnostics/` содержит диагнозы родителя,
`iteration_001/optimizer/` — результат работы L1.

## 11. Сравнение версий и получение результата

После `completed` открыть `GET /experiments/{id}/metrics`. Сохранить
`final_version_id` для запуска агента. У каждой физической версии есть
`version_id`, номер итерации и собственные оценки. У baseline номер 0,
у первого кандидата — 1. В терминале сохранить ответ и выделить ID итоговой версии.

```bash
unset FINAL_ID
METRICS=$(project180_api "$BASE_URL/experiments/$EXPERIMENT_ID/metrics") &&
  printf '%s\n' "$METRICS" | jq . &&
  FINAL_ID=$(printf '%s\n' "$METRICS" | jq -er '.final_version_id // empty')
```

У завершённой итерации с `optimizer_status=skipped` или `rejected` нет
физического кандидата. В этом случае `version_id` итерации равен `null`,
сравнение пропустить и перейти к скачиванию. Если кандидат был создан,
для сравнения выбрать именно его, даже когда он отклонён. В Swagger вызвать
`GET /models/compare`, указать в `version_a` ID родителя, в `version_b`
ID кандидата, в `metric` целевую метрику. Команды ниже сравнивают первую
итерацию с baseline.

```bash
PAIR=$(printf '%s\n' "$METRICS" | jq -ec '.versions[] | select(.iteration == 1)') &&
  VERSION_A=$(printf '%s\n' "$PAIR" | jq -er '.parent_version_id // empty') &&
  VERSION_B=$(printf '%s\n' "$PAIR" | jq -er '.version_id // empty') &&
  METRIC=$(printf '%s\n' "$METRICS" | jq -er '.target_metric // empty') &&
  project180_api -G "$BASE_URL/models/compare" --data-urlencode "version_a=$VERSION_A" \
    --data-urlencode "version_b=$VERSION_B" --data-urlencode "metric=$METRIC" |
    jq -r '({comparable, reason, expected_count, paired_count, improvement}), .changes[].diff'
```

`improvement` в этом ответе — среднее изменение B относительно A при полном
покрытии. При `comparable=false` оно равно `null`, пояснение даёт `reason`.
`changes` содержит разницу промптов, при совпадении текстов это пустой массив.
Посмотреть исходный Git-патч первой предложенной правки можно и в контейнере
после определения `RUN_DIR` в разделе 10.

```bash
docker compose exec -T app cat "$RUN_DIR/iteration_001/optimizer/prompt.patch"
```

В режиме `max_iterations` кандидат принимается только при положительном
среднем приросте по всем парам. При равенстве, снижении или неполном
наборе пар он отклоняется. Его оценки сохраняются. Итоговое `improvement`
эксперимента сравнивает последнюю принятую версию с baseline.

В Swagger скачать файл из ответа `GET /experiments/{id}/final`. Для этого
маршрута нужен ID **эксперимента**. В терминале сохранить ZIP и проверить
его целостность и наличие промпта.

```bash
ARCHIVE="runs/exports/agent-$EXPERIMENT_ID.zip"
mkdir -p runs/exports &&
  project180_api "$BASE_URL/experiments/$EXPERIMENT_ID/final" -o "$ARCHIVE" &&
  unzip -tq "$ARCHIVE" &&
  unzip -Z1 "$ARCHIVE" | grep -Fx 'agent_search/tasks/research/prompt.md'
```

В архив входит экспорт итогового агента. Отчёты, корпус и индексы остаются
в хранилище эксперимента.

### Запуск сохранённого агента

**`POST /forward` снова обращается к модели и расходует средства OpenRouter.**
В Swagger вместо строки `final_version_id` подставить значение из ответа
`GET /experiments/{id}/metrics`. Заменить пример вопросом по своему корпусу.

```json
{
  "version_id": "final_version_id",
  "question": "Who wrote The Lord of the Rings?"
}
```

Если запрос уже отправлен через Swagger, перейти сразу к истории.
Для запуска через терминал проверить, что в разделе 11 получен `FINAL_ID`.

```bash
test -n "$FINAL_ID" &&
  BODY=$(jq -n --arg id "$FINAL_ID" --arg q 'Who wrote The Lord of the Rings?' \
    '{version_id: $id, question: $q}') &&
  project180_api "$BASE_URL/forward" -H 'Content-Type: application/json' --data "$BODY" | jq .
```

Проверить историю и статистику отдельно. Если ответ потерян, сначала проверить
историю, чтобы не повторить платный запрос. Для вызова из Swagger использовать
тот же аккаунт и ID версии.

```bash
test -n "$FINAL_ID" &&
  project180_api "$BASE_URL/history?version_id=$FINAL_ID&limit=10" | jq . &&
  project180_api "$BASE_URL/stats" | jq .
```

Запрос ждёт ответа агента. При успехе возвращаются `call_id`, `version_id`,
`answer` и `duration_ms`. В `GET /history` можно дополнительно задать
`status=ok` или `status=error`. `GET /stats` считает все сохранённые вызовы
пользователя, среднее время и перцентили — только по успешным.
Для запуска требуются совместимые модель, адрес API, ревизия Skim и артефакты.
Коды ошибок приведены в [контракте API](API_INTEGRATION.md).

При необходимости снова открыть psql, как в разделе 10, и проверить
вызовы версий этого эксперимента.

```sql
SELECT
    h.version_id, h.question, h.answer, h.duration_ms, h.status, h.error
FROM forward_history AS h
JOIN agent_versions AS v ON v.id = h.version_id
WHERE v.experiment_id = :'eid'
ORDER BY h.created_at DESC;
\q
```

После работы в терминале очистить токен командой `unset TOKEN`.

## 12. Хранение результатов

Используются три Docker volumes:

| Volume | Содержимое |
|---|---|
| pgdata | PostgreSQL |
| experiments | Артефакты экспериментов |
| indexes | Индексы для CLI и инфраструктурных проверок |

Полные результаты Runner, оценщика, диагностики,
оптимизации и версии агентов хранятся в файловой системе
контейнера в /var/lib/project/experiments.

Индексы API-экспериментов также находятся в каталогах
соответствующих экспериментов.

В PostgreSQL хранятся метаданные, статусы, сводные метрики,
пути к артефактам и история вызовов.

Запуск пайплайна непосредственно через CLI сохраняет результаты
в файлы, но не создаёт полноценную историю эксперимента в БД.
Для проверки интеграции PostgreSQL необходимо запускать эксперимент
через POST /experiments.

## 13. Остановка и повторный запуск

Маршрута для отмены эксперимента нет. Дождаться `completed` или `failed`
и окончания активного forward. Для паузы без удаления контейнеров выполнить
`docker compose stop`, затем `docker compose start`.

Если нужно удалить контейнеры, после окончания работы использовать
`down` без флага удаления томов.

```bash
docker compose down
```

Запустить повторно:

```bash
docker compose up -d --wait
```

Использовать то же имя проекта Compose, те же тома и настройки подключения.
При смене каталога или имени проекта Compose может подключить новые тома.
Снова проверить `/health`, авторизоваться под тем же пользователем и запросить
`GET /experiments?id=...`, `GET /experiments/{id}/metrics`,
`GET /experiments/{id}/final` и `GET /history`. Новый
`POST /experiments` создаёт отдельную запись и каталог.

**`docker compose down -v` удаляет тома.** Для сохранения данных не использовать
этот флаг.

При штатном завершении сервис ждёт исполнителя. После прерывания оставшиеся
`pending` и `running` при успешном восстановлении получают `failed` с
`error=interrupted`. Уже записанные данные и файлы сохраняются.
Автоматическое продолжение прерванных экспериментов не реализовано.

## 14. Автоматические проверки

Интеграционные тесты PostgreSQL:

```bash
sh docker/test_db.sh
```

Проверка Docker, API, авторизации и сохранения данных:

```bash
sh docker/verify.sh
```

Эти проверки не требуют платного запуска модели и используют отдельные
проекты Compose. Скрипты удаляют собственные тестовые тома при выходе.
`verify.sh` проверяет сохранность пользователей, кластера, индекса и результата
Runner, в проверку не входит сохранность непустой истории forward.

## 15. Сценарий проверки интеграции БД

1. Запустить приложение через Docker.
2. Авторизоваться или зарегистрировать пользователя.
3. Запустить эксперимент на 4 вопросах с одной итерацией.
4. Проверить изменение статуса эксперимента.
5. Проверить сохранение промежуточных и итоговых метрик.
6. Проверить записи в PostgreSQL.
7. При наличии кандидата сравнить версии, затем скачать итогового агента.
8. Выполнить запрос через POST /forward.
9. Проверить историю вызовов.
10. Пересоздать контейнеры без удаления томов.
11. Проверить доступность ранее сохранённых результатов.

**Результат ручной проверки основного сценария.** На macOS Apple Silicon
через Compose и OpenRouter (`qwen/qwen3-30b-a3b-instruct-2507`) на срезе
из 100 вопросов выполнен запуск с параметрами из раздела 8 (4 вопроса,
одна итерация). Эксперимент завершился со статусом `completed`. Обе версии
обработали по 4 вопроса и получили Fact Recall 0,125. Прирост составил 0,
кандидат отклонён, итоговой версией остался baseline. В PostgreSQL сохранены
обе версии и их метрики. `GET /experiments/{id}/final` вернул `200`,
ZIP прошёл проверку целостности и содержал `prompt.md`.

`GET /models/compare`, `POST /forward` и сохранность истории вызовов
после пересоздания контейнеров в эту ручную проверку не входили.
