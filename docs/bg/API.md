# REST API

> **Забележка:** това е превод и може да изостава от [английската версия](../en/API.md), която е водеща.

Всички ендпойнти връщат / приемат JSON. Ендпойнтите за управление изискват сесийна бисквитка (вход през браузъра) или `Authorization: Bearer <key>`. Ендпойнтите, обслужващи модели, също изискват API ключ, когато `require_auth` е включено (по подразбиране): `Authorization: Bearer <key>` или `x-api-key: <key>`, както го изпращат Anthropic клиентите. Подробности за удостоверяването: [Удостоверяване](CONFIGURATION.md#authentication-detail).

## Съдържание

- [Удостоверяване и ключове](#auth--keys) · [Инстанции](#instances) · [Изтегляния, модели, пресети](#downloads-models-presets) · [Грешки при модели в маршрутите за инференс](#model-errors-on-inference-routes) · [Настройки, система, журнал на заявките](#settings-system-request-log) · [Съвместимост с Ollama, OpenAI и Anthropic](#ollama--openai-compat)

<a id="auth--keys"></a>
## Удостоверяване и ключове

| Метод | Ендпойнт | Описание |
|---|---|---|
| `GET` / `POST` | `/login` | Страница за вход / удостоверяване |
| `GET` / `POST` | `/setup` | Първоначална настройка |
| `GET` | `/logout` | Край на сесията |
| `GET` / `POST` | `/api/api-keys` | Списък / създаване на API ключове |
| `DELETE` | `/api/api-keys/<id>` | Отнемане |

**Списък с ключове** (`GET /api/api-keys`): за всеки ключ `id`, `name`, `prefix`, `created_at` и `last_used_on` - UTC датата (`YYYY-MM-DD`), на която ключът е бил приет за последно където и да е (API за модели, портът на инстанция, API за управление, MCP крайната точка на базата знания), или `null`, ако никога не е използван. Записва се най-много веднъж на ден за ключ, така че е ден, а не час. Самият ключ и хешът му никога не се връщат.

<a id="instances"></a>
## Инстанции

| Метод | Ендпойнт | Описание |
|---|---|---|
| `GET` / `POST` | `/api/instances` | Списък / стартиране |
| `GET` / `DELETE` | `/api/instances/<id>` | Получаване / спиране и премахване |
| `POST` | `/api/instances/<id>/restart` | Рестартиране на спряна/заспала инстанция |
| `DELETE` | `/api/instances/<id>/remove` | Премахване на записа на спряна инстанция |
| `GET` | `/api/instances/<id>/logs`, `.../logs/stream` | Опашка / SSE поток на логовете |
| `GET` | `/api/next-port` | Следващ свободен порт от пула |
| `POST` | `/api/preview-command` | Генерира еквивалентната команда `llama-server ...` за тяло на стартиране (използва се от инструмента "Copy llama.cpp command" в UI; нищо не стартира) |

**Тяло на стартирането** (`POST /api/instances`): полетата от формата за стартиране, сериализирани като JSON. Вижте [справочника за настройки при стартиране](LAUNCH-SETTINGS.md#launch-settings-reference) за всяко поле и стойността му по подразбиране; полетата с изброени стойности (`flash_attn`, `reasoning_format`, `split_mode`, `cache_type_k/v`, `spec_type`) приемат само изброените там стойности и по подразбиране ползват стойността от справочника. Числови полета, оставени `null` или пропуснати, ползват стойността по подразбиране от справочника; непознати полета се игнорират. Стартиране или рестарт, отказани заради текущото състояние на възела (зает порт, достигнат лимит на моделите, една инстанция на модел, стартиране в ход), връщат `409`.

Гранични особености, които си струва да се запомнят:

- `n_gpu_layers`: `-1` = **auto** (llama.cpp оценява VRAM), `-2` = **all** (принудително всички слоеве), `0` = само CPU (към контейнера не се закача GPU), положително N = точно N слоя.
- `n_cpu_moe_layers`: `0` (по подразбиране) пропуска и двата MoE флага. `-1` подава `--cpu-moe` (всички маршрутизирани експерти на CPU). Положително N подава `--n-cpu-moe N` (експертите от първите N слоя на CPU). Няма ефект при плътни модели.
- `threads`: когато е зададено, подава `--threads N` на llama-server **и** задава CPU квота на контейнера от N ядра.
- `threads_batch`: null / пропуснато → флагът не се подава и llama-server използва `--threads`.
- `flash_attn`: старите стойности `true` / `false` от конфигурации отпреди тристепенния режим се преобразуват при четене (`true` → `"on"`, `false` → `"off"`), така че не е нужна миграция на хранилището.
- Квантуваните стойности на `cache_type_v` изискват `flash_attn: "on"` - `"auto"` не е гаранция; иначе llama-server отказва да стартира.
- `spec_draft_model` е задължително, когато `spec_enabled: true` и `spec_type` е различно от `"draft-mtp"` - заявка без него се отхвърля с 400.
- `spec_draft_n_min` / `_p_split` / `_p_min`: null / пропуснато пропуска флага. `0` е реална стойност, различна от null, и се подава.

<a id="downloads-models-presets"></a>
## Изтегляния, модели, пресети

| Метод | Ендпойнт | Описание |
|---|---|---|
| `GET` / `POST` | `/api/downloads` | Списък / стартиране |
| `GET` / `DELETE` | `/api/downloads/<id>` | Получаване / отказ |
| `DELETE` | `/api/downloads/<id>/remove` | Премахване на завършен/неуспешен запис |
| `GET` | `/api/downloads/<id>/logs`, `.../logs/stream` | Опашка / SSE поток |
| `GET` | `/api/models` | Открити модели (включва `repo_id`, когато е известен; архивираните модели са маркирани с `archived` и `restore_path`) |
| `POST` | `/api/models/delete` | Изтриване от диска (`{"path": "/models/..."}`) |
| `GET` | `/api/model-layers?path=<path>` | Брой слоеве от метаданните на GGUF |
| `GET` | `/api/disk-space` | Свободно/заето място на тома с модели |
| `GET` / `PUT` / `DELETE` | `/api/presets/<model_path>` | Получаване / запис / изтриване на пресет (`GET /api/presets` връща всички) |
| `GET` | `/api/engines` | Inference двигателите на този възел: наличност (с причина), възможности, полета за стартиране, каталогът с модели на Strata, препоръчаните модели на whisper.cpp (всеки със състоянието на изтеглянето си на този възел) и неговите езици |
| `GET` | `/api/archive` | Състояние на архива (`enabled`, `available`, `reason`, `free_bytes`) и задачи за преместване |
| `POST` | `/api/archive` | Архивиране на модел: `{"path": "/models/..."}` (премества цялата му папка). 409, когато е в употреба |
| `POST` | `/api/archive/restore` | Възстановяване на архивиран модел: `{"path": "<ARCHIVE_DIR>/..."}` |
| `DELETE` | `/api/archive/jobs/<id>` | Отказ на чакащо/текущо преместване (източникът се запазва) или премахване на завършено |
| `POST` | `/api/engines/strata/download` | Предварително изтегляне на шардовете на Strata модел (`{"model": "strata/qwen-IQ2_XS"}`, по избор `hf_token_id` / `speed_limit_mbps`) |
| `POST` | `/api/engines/whisper/download` | Изтегляне на един от препоръчаните модели на whisper.cpp (`{"model": "ggml-base.bin"}`, по избор `hf_token_id` / `speed_limit_mbps`). 409, когато вече е изтеглен или има незавършено изтегляне |

Тяло на изтеглянето: `{"repo_id": "...", "filename": "...", "hf_token": "...", "speed_limit_mbps": 0}`. Празно `filename` изтегля цялото хранилище.

Инстанциите и пресетите приемат незадължително `engine` (`llamacpp` по подразбиране или `strata`; извежда се от път на модел `/strata/...`), а за Strata и `strata_vision` (`no`/`yes`/`cpu`), `strata_kv` (`""`/`int8`/`q4_0`/`k8v4`) `strata_low_ram` (`auto`/`on`/`off`), `strata_layer_split` (празно = auto или слоят, от който започва всяка следваща GPU, напр. `18` или `16,32`), `strata_watchdog_s` / `strata_watchdog_io_s` (цели секунди; празно = стойността на Strata по подразбиране, `0` = изключено), `strata_conv_cache_mib` (MB; празно = изборът на Strata, `0` = изключено), `strata_conv_cache_slots` (`1`-`64`; празно = стойността на Strata по подразбиране, 4) и `strata_route_tail_skip` (`0` = изключено, по подразбиране, или `1`-`9`; не за Qwen3.6-35B-A3B и Inkling-2-Mini). Qwen3.6-35B-A3B приема и `strata_parallel` (`1` до `8`, по подразбиране `1`), а Inkling-2-Mini - от `1` до `64`; всяко друго семейство на Strata го отказва при стойност над `1`. Стартиране от файл `.strata` на Inkling-2-Mini по подразбиране е `strata`, а `llamacpp` се отказва за него. Qwen4-35B-A3B приема `strata_kv` (`int8`/`q4_0`/`k8v4`, по подразбиране `int8`), `strata_mtp` (`auto`/`on`/`off`, по подразбиране `auto`) и `strata_loop` (`off`/`on`, по подразбиране `off`); стартиране от неговия файл `.strata` също е `strata` по подразбиране. Неговият `thinking_override` приема `off`/`low`/`high`/`xhigh`; по-стар `strata_effort` се чете като него. Ling-3.2-Air приема `strata_thinking` (`off`/`on`, по подразбиране `off`), `strata_mtp` (`auto`/`on`/`off`, по подразбиране `auto`) и `strata_tier` (`auto`/`A`/`B`/`C`, по подразбиране `auto`). Всяко от тях приема и `""`, по подразбиране: без флаг, така че избира setup на образа (посочените стойности по подразбиране са на образа). Пътищата на Strata моделите са виртуални: `/strata/<family>-<SIZE>`, напр. `PUT /api/presets/strata/qwen-IQ2_XS`. Вижте [Strata](STRATA.md).

Двигателят `whisper` (whisper.cpp) приема `whisper_cpu_only` (`true`/`false`), `whisper_threads` (цяло число; `0`, по подразбиране, е половината ядра на възела) и `whisper_language` (`auto`, по подразбиране, или езиков код, който whisper.cpp познава, напр. `en`). Не му трябва `ctx_size`, а `max_concurrent` винаги е `1`. Файл на модел на whisper.cpp (`ggml-*.bin`) по подразбиране отива на `whisper`, а другите двигатели го отказват. Вижте [Реч в текст](WHISPER.md).

<a id="model-errors-on-inference-routes"></a>
## Грешки при модели в маршрутите за инференс

Когато даден модел не може да бъде обслужен, маршрутите на Ollama връщат `{"error": "<message>"}`, а маршрутите на OpenAI връщат `{"error": {"message": "<message>", "code": "<code>"}}`. Маршрутите на Anthropic връщат `{"type": "error", "error": {"type": "<type>", "message": "<message>", "details": {"error_code": "<code>"}}}`, като типът следва статуса: `invalid_request_error` (400, 422), `authentication_error` (401), `not_found_error` (404), `rate_limit_error` (429), `api_error` (500, 502), `overloaded_error` (503) и `timeout_error` (504).

| Статус | Код | Значение |
|---|---|---|
| `429` | `group_full` | Други възли хостват групата и опашката на поне един пиър е пълна. Повторният опит може да сработи. |
| `503` | `group_unavailable` | Други възли хостват групата, но никой не може да поеме заявката. Съобщението посочва всеки възел и причината. |
| `503` | `group_stopped` | Всеки член на групата на този възел е спрян |
| `503` | `model_stopping` | Членът се изключва |
| `503` | `wake_failed` | Моделът не успя да се събуди |
| `503` | `wake_timeout` | Моделът не успя да достигне състояние healthy навреме |
| `503` | `model_limit` | Достигнат е **Max models loaded at once** (Settings → Node & limits) и нищо не може да бъде изместено |

Модел, който просто не е познат, връща `model '<name>' not found`, като `500` при маршрутите на Ollama, `503` при маршрутите на OpenAI и `404` (`not_found_error`) при маршрутите на Anthropic, без код. Препратена заявка, чието време изтече на пиър, връща `504`. Модел, който е бил стартиран или вече се зарежда, но никога не става готов, връща `500` без код и заявката не опитва друг член. Когато самият модел откаже заявка, например заради промпт, по-дълъг от контекста му, всеки маршрут предава статуса и съобщението на модела нататък.

<a id="settings-system-request-log"></a>
## Настройки, система, журнал на заявките

| Метод | Ендпойнт | Описание |
|---|---|---|
| `GET` / `POST` | `/api/settings` | Получаване / запис на глобалните настройки. Ключовете за възел включват `eager_wake_enabled` и `eager_wake_polls`; вижте [Събуждане при натоварване](CLUSTERING.md#waking-under-load) |
| `GET` | `/api/system-info` | Натоварване на CPU, брой ядра, използвана RAM |
| `GET` | `/api/gpu-info` | VRAM и натоварване по GPU (нативно; при нужда през exec в контейнер). GPU, който е изключен от **GPUs instances may use**, има `excluded: true` |
| `GET` | `/health` | `{"status": "ok"}` - винаги отворен, без удостоверяване |
| `GET` | `/api/request-log/conversations` | Скорошни разговори с обобщени метаданни (параметър `limit`, по подразбиране 100, максимум 500) |
| `GET` | `/api/request-log/conversations/<id>` | Всички записани реплики за един разговор, от най-старата |
| `GET` | `/api/request-log/stats` | Обобщени метрики (токени, средни/пикови токени/s, TTFT, латентност, грешки, брой стриймнати). По избор `inst_id` + `window_hours` |

<a id="ollama--openai-compat"></a>
## Съвместимост с Ollama, OpenAI и Anthropic

Ollama: `/api/tags`, `/api/version`, `/api/show`, `/api/ps`, `/api/chat`, `/api/generate` (chat/generate стартират автоматично).
OpenAI: `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings` (chat стартира автоматично). В клъстер `/v1/embeddings` се маршрутизира между възлите както останалите маршрути за инференс.
Anthropic: `/v1/messages` (стартира автоматично) и `/v1/messages/count_tokens`, маршрутизирани по `model` както маршрутите на OpenAI, включително в клъстер. Ключът може да дойде в `x-api-key`. Презаписването на семплирането задава само `temperature`, `top_p` и `top_k`; Thinking и лимитите на токени се прилагат както на порта на инстанцията. Anthropic клиентите следват превключвателя за изместване на OpenAI API.
`/v1/models` носи полетата на OpenAI и тези на Anthropic (`type`, `display_name`, `created_at`, `max_input_tokens`, `has_more`, `first_id`, `last_id`), така че и двата SDK четат един и същ списък. `/v1/models/<id>` връща един модел.
Rerank: `/v1/rerank` (също `/rerank`, `/v1/reranking`), маршрутизира се по `model` като `/v1/embeddings` и стартира автоматично. Инстанцията трябва да изпълнява llama-server с `--reranking` (напр. Extra Args `--reranking`); иначе се връща собствената 501 грешка на llama-server.
Decision модели: `/v1/systemone` (стартира автоматично) - вижте [Decision модели](MODELS.md#decision-models).
Реч в текст: `/v1/audio/transcriptions` и `/v1/audio/translations` (`multipart/form-data`, стартират автоматично), маршрутизирани по `model` като другите маршрути, и в клъстер. `/v1/models` показва речевите модели; API на Ollama ги пропуска. Модел от грешен вид за маршрута връща `422`, а качване над лимита `413`. Вижте [Реч в текст](WHISPER.md#api).
База знания: `/api/kb/*` (само за администратори) и MCP ендпойнтът `/mcp/knowledge` - вижте [База знания и MCP](KNOWLEDGE-BASE.md). Ендпойнтите между възлите в клъстера използват `X-Cluster-Secret` - вижте [Клъстериране](CLUSTERING.md).
