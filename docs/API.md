# Публичный API Project 180

API запускает эксперименты по оптимизации промптов SkimSearchAgent на уровне L1, предоставляет опубликованные оценки и экспорт агента, а также выполняет запросы к сохранённым версиям и ведёт историю вызовов.

При стандартном локальном запуске базовый адрес — `http://127.0.0.1:8000`. Интерактивная документация доступна в [Swagger UI](http://127.0.0.1:8000/docs), машиночитаемая схема — в [OpenAPI](http://127.0.0.1:8000/openapi.json). Если задан другой `APP_PORT`, измените порт в ссылках и примерах.

Порядок запуска, настройка датасета и модели описаны в [инструкции запуска эксперимента](RUN_EXPERIMENT.md). Внутренние интерфейсы хранилищ, транзакции и восстановление описаны в [контракте интеграции](API_INTEGRATION.md).

## Операции

| Метод | Путь | Назначение | Успех | JWT |
|---|---|---|---|---|
| GET | `/info` | Сведения о сервисе, датасете, метриках и доступных режимах оптимизации | `200` | Нет |
| GET | `/health` | Проверка готовности приложения и подключения к PostgreSQL | `200` | Нет |
| POST | `/auth/register` | Регистрация пользователя | `201` | Нет |
| POST | `/auth/token` | Получение токена по логину и паролю | `200` | Нет |
| POST | `/experiments` | Постановка эксперимента на фоновое выполнение | `202` | Да |
| GET | `/experiments` | Список и состояние экспериментов текущего пользователя | `200` | Да |
| GET | `/experiments/{id}/metrics` | Опубликованные метрики, версии и итерации эксперимента | `200` | Да |
| GET | `/experiments/{id}/final` | Скачивание итоговой версии агента в ZIP | `200` | Да |
| GET | `/models/compare` | Сравнение оценок и промптов двух сохранённых версий | `200` | Да |
| POST | `/forward` | Запуск сохранённой версии на одном вопросе | `200` | Да |
| GET | `/history` | История вызовов текущего пользователя | `200` | Да |
| DELETE | `/history` | Очистка истории текущего пользователя | `204` | Да |
| GET | `/stats` | Счётчики и статистика длительности вызовов текущего пользователя | `200` | Да |

`GET /info` возвращает в `dataset.available_questions` размер развёрнутого набора. Значение `null` означает, что число вопросов определить не удалось. `GET /health` проверяет подключение к БД. При готовой БД запрос `curl -fsS http://127.0.0.1:8000/health` возвращает следующий JSON.

```json
{"status": "ok", "app": "ok", "database": "ok"}
```

## Авторизация

`POST /auth/register` принимает JSON с полями `username` и `password`. Логин содержит от 3 до 50 символов. Пробельные символы и управляющие символы ASCII запрещены. Пароль содержит от 8 до 128 символов. Ответ содержит `id` и `username`.

`POST /auth/token` принимает поля `username` и `password` в форме `application/x-www-form-urlencoded`. Успешный ответ содержит `access_token` и `token_type: "bearer"`. В Swagger для защищённых операций используйте кнопку **Authorize** и введите логин и пароль.

В HTTP-клиенте передавайте токен в заголовке `Authorization: Bearer <access_token>`. Токен подписан алгоритмом `HS256`, содержит идентификатор пользователя в `sub` и истекает через 30 минут. При каждом защищённом запросе сервер проверяет подпись, срок действия и наличие активного пользователя. Отсутствующий, неверный или просроченный токен даёт `401` с заголовком `WWW-Authenticate: Bearer`. Для получения нового токена повторите вход.

## Эксперименты

### Параметры запроса

| Поле `POST /experiments` | Тип и ограничения |
|---|---|
| `target_metric` | Обязательная строка. Одно из значений `fact_recall`, `fact_precision`, `retrieval_fact_recall`, `faithfulness`. |
| `stopping_mode` | Обязательная строка. Запуск доступен с `max_iterations`. |
| `sample_size` | Обязательное целое число от 1 до `dataset.available_questions` из `GET /info`. |
| `max_iterations` | Обязательное целое число от 1 до 5 в режиме `max_iterations`. |
| `improvement_threshold` | Применяется только к режиму `auto` и должен быть конечным числом больше нуля. В запросе с `max_iterations` поле должно отсутствовать, в том числе со значением `null`. |

Дополнительные поля запрещены. `sample_size` и `max_iterations` в JSON должны быть целыми числами. Режим `auto` присутствует в схеме Swagger. Корректный запрос с `auto` и `improvement_threshold` получает `503` до создания эксперимента.

### Состояние и публикация результатов

`POST /experiments` возвращает `202` с `experiment_id` и `status: "pending"` после принятия задачи фоновым исполнителем. Для чтения текущего состояния используйте `GET /experiments?id=<experiment_id>` и первый элемент `items`.

| Статус | Значение |
|---|---|
| `pending` | Запись создана, задача ожидает начала выполнения. |
| `running` | Исполнитель выполняет эксперимент. `current_stage` и `current_iteration` показывают последний сохранённый прогресс. |
| `completed` | Эксперимент завершён, итоговая версия указана в `final_version_id`. |
| `failed` | Выполнение завершилось с ошибкой или было прервано. Поле `error` содержит код причины. Ранее опубликованные оценки могут оставаться доступными. |

`GET /experiments/{id}/metrics` показывает версии и итерации по мере публикации. До первой публикации он возвращает `409`. Фильтры `version_id` и `version_status` ограничивают выборку версий. Значения `version_status` — `baseline`, `accepted` и `rejected`. Поля версии `evaluation_status` и `evaluated_questions` показывают состояние и объём оценки, а `metrics` содержит среднее значение `mean` и число оценок `count` для каждой метрики. Если оценок нет, `mean` равен `null`. У опубликованной итерации без созданной версии `version_id` может быть `null`.

Экспорт доступен для завершённого эксперимента с опубликованной итоговой версией. Она может совпадать с базовой версией, если ни один кандидат не был принят. При восстановлении состояния на старте приложения оставшиеся `pending` и `running` переходят в `failed` с кодом `interrupted`.

## Фильтрация и пагинация

| Маршрут | Фильтры | Порядок |
|---|---|---|
| `GET /experiments` | `id`, `status` эксперимента, `target_metric` | `created_at DESC, experiment_id DESC` |
| `GET /history` | `version_id`, `status` (`ok` или `error`) | `created_at DESC, call_id DESC` |

`offset` задаёт число пропускаемых записей и по умолчанию равен 0. `limit` задаёт размер страницы от 1 до 100 и по умолчанию равен 10. Устаревший `skip` используется, если `offset` не передан. В ответе `skip` дублирует `offset`.

Сервис сначала ограничивает выборку записями текущего пользователя и применяет фильтры. `total` показывает число совпадений до пагинации, `items` содержит страницу. Если совпадений нет, сервис возвращает `200`, `items: []` и `total: 0`. За пределами последней страницы `items` пуст, а `total` сохраняет число совпадений.

Для двух последовательных страниц используйте один набор фильтров с `limit=2&offset=0` и `limit=2&offset=2`. При неизменных данных сортировка по времени и ID сохраняет порядок между страницами.

```http
GET /experiments?status=completed&target_metric=fact_recall&limit=2&offset=0
GET /experiments?status=completed&target_metric=fact_recall&limit=2&offset=2
```

## Полный пользовательский сценарий

Команды рассчитаны на Bash, `curl` и `jq`. Для запуска эксперимента и `forward` понадобятся настроенный датасет и доступная модель. При использовании платного провайдера эти операции расходуют средства. Идентификаторы и числа в ответах приведены для примера.

### 1. Зарегистрируйтесь и получите токен

```sh
BASE_URL=http://127.0.0.1:8000
USERNAME=reviewer180
read -r -s -p 'Пароль для нового пользователя: ' PASSWORD
printf '\n'
jq -cn --arg username "$USERNAME" --arg password "$PASSWORD" '{username, password}' |
  curl -fsS -H 'Content-Type: application/json' --data-binary @- "$BASE_URL/auth/register"

TOKEN=$(curl -fsS --data-urlencode "username=$USERNAME" \
  --data-urlencode "password=$PASSWORD" "$BASE_URL/auth/token" | jq -er '.access_token')
unset PASSWORD
api() {
  curl -fsS -H "Authorization: Bearer $TOKEN" "$@"
}
```

Ответ регистрации `201` выглядит следующим образом.

```json
{"id": "60a8ec30-627e-41ab-a7d6-1018c23da7db", "username": "reviewer180"}
```

Запрос токена возвращает `200`, например `{"access_token":"<JWT>","token_type":"bearer"}`. Команда сохраняет из ответа только `access_token`.

### 2. Запустите эксперимент и дождитесь завершения

```sh
EXPERIMENT=$(api -H 'Content-Type: application/json' \
  --data '{"target_metric":"fact_recall","stopping_mode":"max_iterations","sample_size":4,"max_iterations":1}' \
  "$BASE_URL/experiments")
printf '%s\n' "$EXPERIMENT"
EXPERIMENT_ID=$(printf '%s\n' "$EXPERIMENT" | jq -er '.experiment_id')
```

Ответ `202` подтверждает постановку задачи.

```json
{"experiment_id": "9b486f1d-1274-4c8a-8f37-62dbd6c6d91c", "status": "pending"}
```

Повторяйте запрос состояния до `completed`. При `failed` проверьте `error`. Если истёк токен, получите новый и повторите запрос состояния с тем же ID.

```sh
api "$BASE_URL/experiments?id=$EXPERIMENT_ID" |
  jq '.items[0] | {status, current_stage, current_iteration, error}'
```

Пример вывода после завершения — `{"status":"completed","current_stage":"completed","current_iteration":1,"error":null}`.

### 3. Получите метрики и выберите версии

```sh
METRICS=$(api "$BASE_URL/experiments/$EXPERIMENT_ID/metrics")
printf '%s\n' "$METRICS" | jq '{
  final_version_id,
  versions: [.versions[] | {version_id, status, fact_recall: .metrics.fact_recall}]
}'
BASELINE_ID=$(printf '%s\n' "$METRICS" | jq -er '.versions[] | select(.status == "baseline") | .version_id')
FINAL_ID=$(printf '%s\n' "$METRICS" | jq -er '.final_version_id')
```

Команда выводит выбранные поля ответа `200`. Пример с принятой версией.

```json
{
  "final_version_id": "ab35afa2-60a3-4f97-8ac4-1e1ea42adcb5",
  "versions": [
    {"version_id": "e6ad2451-6dbb-4efb-9bae-9dbb72bb53b3", "status": "baseline", "fact_recall": {"mean": 0.5, "count": 4}},
    {"version_id": "ab35afa2-60a3-4f97-8ac4-1e1ea42adcb5", "status": "accepted", "fact_recall": {"mean": 0.75, "count": 4}}
  ]
}
```

### 4. Сравните базовую и итоговую версии

```sh
api "$BASE_URL/models/compare?version_a=$BASELINE_ID&version_b=$FINAL_ID&metric=fact_recall" |
  jq '{metric, comparable, reason, expected_count, paired_count, improvement}'
```

В ответе `200` есть обе версии и список `changes` с текстом изменений промпта. `metric` по умолчанию равна `fact_recall`. При полном парном сравнении `improvement` показывает разницу оценок B и A. При несопоставимости сервер возвращает `comparable: false`, `improvement: null` и причину в `reason`. Для версий из разных экспериментов причина — `unknown_evaluation_context`.

Пример выбранных полей для сравнения на четырёх вопросах.

```json
{"metric": "fact_recall", "comparable": true, "reason": null, "expected_count": 4, "paired_count": 4, "improvement": 0.25}
```

### 5. Скачайте экспорт агента

```sh
api --output agent.zip "$BASE_URL/experiments/$EXPERIMENT_ID/final"
```

Ответ `200` содержит бинарный архив с `Content-Type: application/zip`. Имя вложения в `Content-Disposition` имеет вид `agent-<experiment_id>.zip`.

### 6. Задайте вопрос сохранённой версии

Для `POST /forward` передайте `version_id` сохранённой версии и `question`. Длина вопроса после удаления пробелов по краям — от 1 до 4096 символов. Сервер выполняет запрос к сохранённым артефактам версии по её ID.

```sh
jq -cn --arg version_id "$FINAL_ID" \
  '{version_id: $version_id, question: "Who wrote The Lord of the Rings?"}' |
  api -H 'Content-Type: application/json' --data-binary @- "$BASE_URL/forward"
```

Пример ответа `200` с длительностью работы Runner в миллисекундах.

```json
{
  "call_id": "9b3c7810181e49bfa967a2cd8701aa6d",
  "version_id": "ab35afa2-60a3-4f97-8ac4-1e1ea42adcb5",
  "duration_ms": 1842.5,
  "answer": "J. R. R. Tolkien wrote The Lord of the Rings."
}
```

### 7. Просмотрите историю

```sh
api "$BASE_URL/history?version_id=$FINAL_ID&limit=10&offset=0"
```

Пример ответа `200` после одного вызова этой версии.

```json
{
  "total": 1,
  "offset": 0,
  "limit": 10,
  "items": [
    {
      "call_id": "9b3c7810181e49bfa967a2cd8701aa6d",
      "version_id": "ab35afa2-60a3-4f97-8ac4-1e1ea42adcb5",
      "duration_ms": 1842.5,
      "question": "Who wrote The Lord of the Rings?",
      "answer": "J. R. R. Tolkien wrote The Lord of the Rings.",
      "status": "ok",
      "error": null,
      "created_at": "2026-12-21T09:00:00Z"
    }
  ],
  "skip": 0
}
```

У сохранённого неудачного вызова `status` равен `error`, `answer` равен `null`, а поле `error` содержит `agent_failed` или `agent_timeout`. `GET /stats` агрегирует все записи пользователя. Средняя длительность и перцентили рассчитываются только по успешным вызовам и равны `null` при их отсутствии.

`DELETE /history` очищает записи текущего пользователя и возвращает `204` с пустым телом, в том числе для уже пустой истории. Если вызов `forward` выполнялся одновременно с удалением, завершившийся после удаления вызов может добавить новую запись.

## HTTP-коды

| Код | Когда возникает |
|---|---|
| `200` | Чтение данных, выдача токена, сравнение версий, скачивание архива или успешный `forward`. |
| `201` | Пользователь зарегистрирован. |
| `202` | Эксперимент принят к фоновому выполнению. |
| `204` | История очищена. Тело ответа отсутствует. |
| `401` | Неверные учётные данные при входе или отсутствующий, неверный либо просроченный JWT. |
| `404` | Запрошенный по ID эксперимент или версия не найдены среди данных текущего пользователя. Списки при отсутствии совпадений возвращают `200` с пустой страницей. |
| `409` | Логин занят, исполнитель занят, результат ещё не опубликован или профиль сохранённой версии несовместим с текущим запуском `forward`. |
| `422` | Невалидное тело, параметры пути или строки запроса. Например, `limit=0`, `offset=-1` или `sample_size` больше доступного числа вопросов. |
| `500` | В частности, опубликованные артефакты отсутствуют, повреждены или не прошли проверку целостности. |
| `502` | Агент не завершил вызов успешно. |
| `503` | Недоступны БД, авторизация, датасет, исполнитель или модельная конфигурация. Код также возвращается при попытке запуска в режиме `auto`. |
| `504` | Подтверждённый таймаут адаптера агента при `forward`. |

Ошибки прикладных операций обычно содержат строку `detail`. Для `422` поле `detail` содержит список ошибок с путём `loc`, типом `type` и сообщением `msg`. У `GET /health` ответ `503` использует ту же схему, что `200`, со значениями `status: "unavailable"` и `database: "unavailable"`.

## Как запрос проходит через приложение

На примере `GET /history?status=ok&limit=10&offset=0` обработку можно представить как **Router → Pydantic → Depends → Service → Repository → PostgreSQL**.

1. **Router.** FastAPI направляет запрос в `list_history`.
2. **Pydantic.** FastAPI валидирует фильтры и параметры страницы по объявленным типам и ограничениям. `ForwardHistoryResponse` задаёт схему JSON-ответа и отображается в OpenAPI.
3. **Depends.** `get_current_user` проверяет JWT и возвращает текущего пользователя. `get_pagination` возвращает параметры страницы. `get_inference_service` подключает репозиторий, которому `get_session_factory` передаёт фабрику SQLAlchemy-сессий.
4. **Service.** `InferenceService.list_calls` передаёт ID владельца, фильтры и страницу в `ForwardStore`.
5. **Repository и PostgreSQL.** `SQLAlchemyForwardStore.list_calls` в одной сессии получает общий счётчик и отсортированную страницу. Маршрут преобразует результат в `ForwardHistoryResponse`.

## Текущие ограничения

- Запуск оптимизации доступен для SkimSearchAgent на подготовленном 2Wiki с уровнем L1 и режимом `max_iterations`. Агент, датасет и конфигурация модели задаются на сервере.
- Развёртывание рассчитано на один экземпляр API с одним Uvicorn worker. `POST /experiments` и `POST /forward` используют общий слот. Если слот занят, запрос получает `409`. `POST /forward` ждёт результат в рамках HTTP-запроса, а `POST /experiments` возвращает ID фоновой задачи.
- Продолжение прерванного эксперимента с точки остановки через API недоступно.
- `POST /forward` требует опубликованной версии с завершённой оценкой и совместимым профилем запуска. Повторный запуск требует сохранённых артефактов и индекса эксперимента.
- Обновление JWT выполняется повторным входом. Отдельных операций обновления токена, отмены и удаления эксперимента в публичном API нет.
