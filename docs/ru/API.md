# REST API

> **Примечание:** это перевод, он может отставать от [английской версии](../en/API.md), которая является основной.

Все эндпоинты возвращают / принимают JSON. Управленческим эндпоинтам нужен cookie-сессии (браузерный вход) или `Authorization: Bearer <key>`. Эндпоинты обслуживания моделей также требуют API-ключ, когда `require_auth` включён (по умолчанию): `Authorization: Bearer <key>` или `x-api-key: <key>`, как его отправляют клиенты Anthropic. Подробности аутентификации: [Authentication](CONFIGURATION.md#authentication-detail).

## Содержание

- [Аутентификация и ключи](#auth--keys) · [Инстансы](#instances) · [Загрузки, модели, пресеты](#downloads-models-presets) · [Ошибки моделей на маршрутах инференса](#model-errors-on-inference-routes) · [Настройки, система, журнал запросов](#settings-system-request-log) · [Совместимость с Ollama, OpenAI и Anthropic](#ollama--openai-compat)

<a id="auth--keys"></a>
## Аутентификация и ключи

| Метод | Эндпоинт | Описание |
|---|---|---|
| `GET` / `POST` | `/login` | Страница входа / аутентификация |
| `GET` / `POST` | `/setup` | Настройка первого запуска |
| `GET` | `/logout` | Завершить сессию |
| `GET` / `POST` | `/api/api-keys` | Список / создание API-ключей |
| `DELETE` | `/api/api-keys/<id>` | Отозвать |

**Список ключей** (`GET /api/api-keys`): для каждого ключа `id`, `name`, `prefix`, `created_at` и `last_used_on` - дата UTC (`YYYY-MM-DD`), когда ключ в последний раз был принят где угодно (API моделей, порт инстанса, API управления, MCP-эндпоинт базы знаний), или `null`, если ключ ни разу не использовался. Она записывается не чаще раза в день на ключ, поэтому это день, а не время. Сам ключ и его хеш никогда не возвращаются.

<a id="instances"></a>
## Инстансы

| Метод | Эндпоинт | Описание |
|---|---|---|
| `GET` / `POST` | `/api/instances` | Список / запуск |
| `GET` / `DELETE` | `/api/instances/<id>` | Получить / остановить и удалить |
| `POST` | `/api/instances/<id>/restart` | Перезапустить остановленный/спящий инстанс |
| `DELETE` | `/api/instances/<id>/remove` | Удалить запись остановленного инстанса |
| `GET` | `/api/instances/<id>/logs`, `.../logs/stream` | Хвост / SSE-поток логов |
| `GET` | `/api/next-port` | Получить следующий доступный порт из пула |
| `POST` | `/api/preview-command` | Отрендерить эквивалентную команду `llama-server ...` для тела запуска (используется инструментом UI "Copy llama.cpp command"; ничего не запускает) |

**Тело запуска** (`POST /api/instances`): поля формы запуска, сериализованные в JSON. См. [Справочник настроек запуска](LAUNCH-SETTINGS.md#launch-settings-reference) по каждому полю и его значению по умолчанию; поля с enum (`flash_attn`, `reasoning_format`, `split_mode`, `cache_type_k/v`, `spec_type`) принимают только перечисленные там значения и по умолчанию берут значение из справочника. Числовые поля, оставленные `null` или пропущенные, используют значение из справочника; неизвестные поля игнорируются. Запуск или перезапуск, отклонённый из-за текущего состояния узла (порт занят, достигнут лимит моделей, один инстанс на модель, запуск уже идёт), возвращает `409`.

Пограничные особенности, которые стоит запомнить:

- `n_gpu_layers`: `-1` = **auto** (llama.cpp оценивает VRAM), `-2` = **all** (принудительно все слои), `0` = только CPU (GPU к контейнеру не подключается), положительное N = ровно N слоёв.
- `n_cpu_moe_layers`: `0` (по умолчанию) не выпускает оба флага MoE. `-1` выпускает `--cpu-moe` (все маршрутизированные эксперты на CPU). Положительное N выпускает `--n-cpu-moe N` (эксперты первых N слоёв на CPU). На плотных моделях не действует.
- `threads`: когда задано, применяет `--threads N` к llama-server **и** ставит контейнеру CPU-квоту в N ядер.
- `threads_batch`: null / пропущено → флаг не выпускается, и llama-server откатывается на `--threads`.
- `flash_attn`: легаси-значения `true` / `false` из конфигов до трёхпозиционной схемы сворачиваются при чтении (`true` → `"on"`, `false` → `"off"`), так что миграция хранилища не нужна.
- Квантованные значения `cache_type_v` требуют `flash_attn: "on"` — `"auto"` не является гарантией; иначе llama-server откажется запускаться.
- `spec_draft_model` обязателен, когда `spec_enabled: true` и `spec_type` — что угодно, кроме `"draft-mtp"`: запрос без него отклоняется с 400.
- `spec_draft_n_min` / `_p_split` / `_p_min`: null / пропущено — флаг не выпускается. `0` — реальное значение, отличное от null, и оно передаётся.

<a id="downloads-models-presets"></a>
## Загрузки, модели, пресеты

| Метод | Эндпоинт | Описание |
|---|---|---|
| `GET` / `POST` | `/api/downloads` | Список / начать |
| `GET` / `DELETE` | `/api/downloads/<id>` | Получить / отменить |
| `DELETE` | `/api/downloads/<id>/remove` | Удалить завершённую/упавшую запись |
| `GET` | `/api/downloads/<id>/logs`, `.../logs/stream` | Хвост / SSE-поток |
| `GET` | `/api/models` | Обнаруженные модели (включает `repo_id`, когда известен; архивированные модели помечены `archived` с `restore_path`) |
| `POST` | `/api/models/delete` | Удалить с диска (`{"path": "/models/..."}`) |
| `GET` | `/api/model-layers?path=<path>` | Прочитать число слоёв из метаданных GGUF |
| `GET` | `/api/disk-space` | Свободное/занятое место на томе моделей |
| `GET` / `PUT` / `DELETE` | `/api/presets/<model_path>` | Получить / сохранить / удалить пресет (`GET /api/presets` перечисляет все) |
| `GET` | `/api/engines` | Движки инференса этого узла: доступность (с причиной), возможности, поля запуска, каталог моделей Strata, рекомендуемые модели whisper.cpp (каждая с состоянием загрузки на этом узле) и его языки |
| `GET` | `/api/archive` | Статус архива (`enabled`, `available`, `reason`, `free_bytes`) и задачи перемещения |
| `POST` | `/api/archive` | Архивировать модель: `{"path": "/models/..."}` (перемещает её папку целиком). 409, когда используется |
| `POST` | `/api/archive/restore` | Восстановить архивированную модель: `{"path": "<ARCHIVE_DIR>/..."}` |
| `DELETE` | `/api/archive/jobs/<id>` | Отменить поставленное в очередь/идущее перемещение (источник сохраняется) или убрать завершённую |
| `POST` | `/api/engines/strata/download` | Предварительно скачать шарды модели Strata (`{"model": "strata/qwen-IQ2_XS"}`, опционально `hf_token_id` / `speed_limit_mbps`) |
| `POST` | `/api/engines/whisper/download` | Скачать одну из рекомендуемых моделей whisper.cpp (`{"model": "ggml-base.bin"}`, необязательно `hf_token_id` / `speed_limit_mbps`). 409, если она уже скачана или у неё есть незавершённая загрузка |

Тело загрузки: `{"repo_id": "...", "filename": "...", "hf_token": "...", "speed_limit_mbps": 0}`. Пустой `filename` тянет весь репозиторий.

Инстансы и пресеты принимают опциональный `engine` (`llamacpp` по умолчанию, или `strata`; выводится из пути модели `/strata/...`) плюс, для Strata, `strata_vision` (`no`/`yes`/`cpu`), `strata_kv` (`""`/`int8`/`q4_0`/`k8v4`) `strata_low_ram` (`auto`/`on`/`off`), `strata_layer_split` (пусто = auto или слой, с которого начинается каждая следующая GPU, например `18` или `16,32`), `strata_watchdog_s` / `strata_watchdog_io_s` (целые секунды; пусто = значение Strata по умолчанию, `0` = выкл.), `strata_conv_cache_mib` (MB; пусто = выбор Strata, `0` = выкл.), `strata_conv_cache_slots` (`1`-`64`; пусто = значение Strata по умолчанию, 4) и `strata_route_tail_skip` (`0` = выкл., по умолчанию, или `1`-`9`; не для Qwen3.6-35B-A3B и Inkling-2-Mini). Qwen3.6-35B-A3B также принимает `strata_parallel` (от `1` до `8`, по умолчанию `1`), а Inkling-2-Mini — от `1` до `64`; любое другое семейство Strata отклоняет значения выше `1`. Запуск из файла `.strata` от Inkling-2-Mini по умолчанию использует `strata`, а `llamacpp` для него отклоняется. Qwen4-35B-A3B принимает `strata_kv` (`int8`/`q4_0`/`k8v4`, по умолчанию `int8`), `strata_mtp` (`auto`/`on`/`off`, по умолчанию `auto`) и `strata_loop` (`off`/`on`, по умолчанию `off`); запуск из его файла `.strata` тоже по умолчанию использует `strata`. Его `thinking_override` принимает `off`/`low`/`high`/`xhigh`; старый `strata_effort` читается как он. Ling-3.2-Air принимает `strata_thinking` (`off`/`on`, по умолчанию `off`), `strata_mtp` (`auto`/`on`/`off`, по умолчанию `auto`) и `strata_tier` (`auto`/`A`/`B`/`C`, по умолчанию `auto`). Каждый из них принимает и `""`, по умолчанию: без флага, выбирает setup образа (указанные значения по умолчанию — значения образа). Пути моделей Strata виртуальные: `/strata/<family>-<SIZE>`, например `PUT /api/presets/strata/qwen-IQ2_XS`. См. [Strata](STRATA.md).

Движок `whisper` (whisper.cpp) принимает `whisper_cpu_only` (`true`/`false`), `whisper_threads` (целое число; `0`, по умолчанию, — половина ядер узла) и `whisper_language` (`auto`, по умолчанию, или код языка, который знает whisper.cpp, например `en`). Ему не нужен `ctx_size`, а `max_concurrent` всегда `1`. Файл модели whisper.cpp (`ggml-*.bin`) по умолчанию идёт на `whisper`, а остальные движки его отклоняют. См. [Речь в текст](WHISPER.md).

<a id="model-errors-on-inference-routes"></a>
## Ошибки моделей на маршрутах инференса

Когда модель не может быть обслужена, маршруты Ollama возвращают `{"error": "<message>"}`, а маршруты OpenAI — `{"error": {"message": "<message>", "code": "<code>"}}`. Маршруты Anthropic возвращают `{"type": "error", "error": {"type": "<type>", "message": "<message>", "details": {"error_code": "<code>"}}}`, тип зависит от статуса: `invalid_request_error` (400, 422), `authentication_error` (401), `not_found_error` (404), `rate_limit_error` (429), `api_error` (500, 502), `overloaded_error` (503) и `timeout_error` (504).

| Статус | Код | Значение |
|---|---|---|
| `429` | `group_full` | Группу размещают другие узлы, и очередь хотя бы одного пира заполнена. Повторная попытка может сработать. |
| `503` | `group_unavailable` | Группу размещают другие узлы, но ни один не может принять запрос. В сообщении указаны все узлы и причины. |
| `503` | `group_stopped` | Все члены группы на этом узле остановлены |
| `503` | `model_stopping` | Член группы завершает работу |
| `503` | `wake_failed` | Не удалось разбудить модель |
| `503` | `wake_timeout` | Модель не стала healthy вовремя |
| `503` | `model_limit` | Достигнут **Max models loaded at once** (Settings → Node & limits), и вытеснить нечего |

Просто неизвестная модель возвращает `model '<name>' not found`: `500` на маршрутах Ollama, `503` на маршрутах OpenAI и `404` (`not_found_error`) на маршрутах Anthropic, без кода. Пересланный запрос, превысивший тайм-аут на пире, возвращает `504`. Модель, которая была запущена или уже загружалась, но так и не стала готовой, возвращает `500` без кода, и запрос не пробует другого члена группы. Когда сама модель отклоняет запрос, например из-за промпта длиннее её контекста, каждый маршрут передаёт статус и сообщение модели как есть.

<a id="settings-system-request-log"></a>
## Настройки, система, журнал запросов

| Метод | Эндпоинт | Описание |
|---|---|---|
| `GET` / `POST` | `/api/settings` | Получить / сохранить глобальные настройки. Ключи на уровне узла включают `eager_wake_enabled` и `eager_wake_polls`; см. [Пробуждение под нагрузкой](CLUSTERING.md#waking-under-load) |
| `GET` | `/api/system-info` | Загрузка CPU, число ядер, использование RAM |
| `GET` | `/api/gpu-info` | VRAM и загрузка по каждому GPU (нативно; откатывается к exec в контейнере). GPU, не входящий в **GPUs instances may use**, помечен `excluded: true` |
| `GET` | `/health` | `{"status": "ok"}` — всегда открыт, аутентификация не требуется |
| `GET` | `/api/request-log/conversations` | Недавние беседы со свёрнутыми метаданными (`limit` в query, по умолчанию 100, максимум 500) |
| `GET` | `/api/request-log/conversations/<id>` | Все записанные ходы одной беседы, от старых к новым |
| `GET` | `/api/request-log/stats` | Сводные метрики (токены, средние/пиковые токены/с, TTFT, задержка, ошибки, счётчики стриминга). Опционально `inst_id` + `window_hours` |

<a id="ollama--openai-compat"></a>
## Совместимость с Ollama, OpenAI и Anthropic

Ollama: `/api/tags`, `/api/version`, `/api/show`, `/api/ps`, `/api/chat`, `/api/generate` (chat/generate автозапускаются).
OpenAI: `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings` (chat автозапускается). В кластере `/v1/embeddings` маршрутизируется между узлами, как и другие маршруты инференса.
Anthropic: `/v1/messages` (автозапускается) и `/v1/messages/count_tokens`, маршрутизируются по `model`, как маршруты OpenAI, в том числе в кластере. Ключ можно передать в `x-api-key`. Переопределения сэмплинга задают только `temperature`, `top_p` и `top_k`; Thinking и лимиты токенов применяются так же, как на порту инстанса. Клиенты Anthropic следуют переключателю вытеснения OpenAI API.
`/v1/models` содержит поля OpenAI и поля Anthropic (`type`, `display_name`, `created_at`, `max_input_tokens`, `has_more`, `first_id`, `last_id`), поэтому оба SDK читают один и тот же список. `/v1/models/<id>` возвращает одну модель.
Rerank: `/v1/rerank` (а также `/rerank`, `/v1/reranking`), маршрутизируется по `model`, как `/v1/embeddings`, и автозапускается. Инстанс должен запускать llama-server с `--reranking` (например, Extra Args `--reranking`); иначе возвращается собственная ошибка 501 от llama-server.
Модели решений: `/v1/systemone` (автозапускается) — см. [Decision-модели](MODELS.md#decision-models).
Речь в текст: `/v1/audio/transcriptions` и `/v1/audio/translations` (`multipart/form-data`, автозапуск), маршрутизируются по `model`, как и остальные маршруты, в том числе в кластере. `/v1/models` показывает речевые модели; API Ollama их не показывает. Модель не того вида для маршрута возвращает `422`, а загрузка сверх лимита — `413`. См. [Речь в текст](WHISPER.md#api).
База знаний: `/api/kb/*` (только для админов) и MCP-эндпоинт `/mcp/knowledge` — см. [Knowledge Base & MCP](KNOWLEDGE-BASE.md). Межузловые эндпоинты кластера используют `X-Cluster-Secret` — см. [Clustering](CLUSTERING.md).
