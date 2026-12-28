# API REST

> **Nota:** esta es una traducción y puede ir por detrás de la [versión en inglés](../en/API.md), que es la de referencia.

Todos los endpoints devuelven / aceptan JSON. Los endpoints de gestión necesitan una cookie de sesión (login en navegador) o `Authorization: Bearer <key>`. Los endpoints de servicio de modelos también exigen una API key cuando `require_auth` está activado (por defecto): `Authorization: Bearer <key>`, o `x-api-key: <key>` como la envían los clientes de Anthropic. Detalles de autenticación: [Authentication](CONFIGURATION.md#authentication-detail).

## Contenido

- [Autenticación y claves](#auth--keys) · [Instancias](#instances) · [Descargas, modelos, presets](#downloads-models-presets) · [Errores de modelos en rutas de inferencia](#model-errors-on-inference-routes) · [Ajustes, sistema, registro de peticiones](#settings-system-request-log) · [Compatibilidad con Ollama, OpenAI y Anthropic](#ollama--openai-compat)

<a id="auth--keys"></a>
## Autenticación y claves

| Método | Endpoint | Descripción |
|---|---|---|
| `GET` / `POST` | `/login` | Página de login / autenticarse |
| `GET` / `POST` | `/setup` | Configuración del primer arranque |
| `GET` | `/logout` | Finalizar sesión |
| `GET` / `POST` | `/api/api-keys` | Listar / crear claves API |
| `DELETE` | `/api/api-keys/<id>` | Revocar |

**Lista de claves** (`GET /api/api-keys`): de cada clave, `id`, `name`, `prefix`, `created_at` y `last_used_on`, la fecha UTC (`YYYY-MM-DD`) en que la clave se aceptó por última vez en cualquier parte (API de modelos, el puerto de una instancia, API de gestión, endpoint MCP de la base de conocimiento), o `null` si nunca se usó. Se guarda como mucho una vez al día por clave, así que es un día, no una hora. Nunca se devuelven la clave ni su hash.

<a id="instances"></a>
## Instancias

| Método | Endpoint | Descripción |
|---|---|---|
| `GET` / `POST` | `/api/instances` | Listar / lanzar |
| `GET` / `DELETE` | `/api/instances/<id>` | Obtener / detener y eliminar |
| `POST` | `/api/instances/<id>/restart` | Reiniciar una instancia detenida/dormida |
| `DELETE` | `/api/instances/<id>/remove` | Eliminar un registro de instancia detenida |
| `GET` | `/api/instances/<id>/logs`, `.../logs/stream` | Cola / stream SSE de registros |
| `GET` | `/api/next-port` | Obtener el siguiente puerto disponible del pool |
| `POST` | `/api/preview-command` | Renderiza el comando `llama-server ...` equivalente para un cuerpo de lanzamiento (usado por la herramienta "Copy llama.cpp command" de la UI; no lanza nada) |

**Cuerpo de lanzamiento** (`POST /api/instances`): los campos del formulario de lanzamiento, serializados como JSON. Ver la [referencia de ajustes de lanzamiento](LAUNCH-SETTINGS.md#launch-settings-reference) para cada campo y su valor por defecto; los campos de valor enum (`flash_attn`, `reasoning_format`, `split_mode`, `cache_type_k/v`, `spec_type`) solo aceptan los valores listados allí y por defecto usan el valor por defecto de la referencia. Los campos numéricos dejados como `null` u omitidos usan el valor por defecto de la referencia; los campos desconocidos se ignoran. Un lanzamiento o reinicio rechazado por el estado actual del node (un puerto en uso, el límite de modelos alcanzado, una instancia por modelo, un arranque ya en curso) devuelve `409`.

Rarezas de frontera que conviene fijar:

- `n_gpu_layers`: `-1` = **auto** (llama.cpp estima la VRAM), `-2` = **all** (fuerza todas las capas), `0` = solo CPU (sin GPU adjunta al container), N positivo = exactamente N capas.
- `n_cpu_moe_layers`: `0` (por defecto) omite ambas flags MoE. `-1` emite `--cpu-moe` (todos los expertos enrutados en CPU). N positivo emite `--n-cpu-moe N` (expertos de las primeras N capas en CPU). Inerte en modelos densos.
- `threads`: cuando se define, aplica `--threads N` a llama-server **y** fija la cuota CPU del container a N núcleos.
- `threads_batch`: null / omitido → la flag no se emite y llama-server se repliega a `--threads`.
- `flash_attn`: los valores heredados `true` / `false` de configs pre-tri-estado se pliegan al leer (`true` → `"on"`, `false` → `"off"`), así que no hace falta migración de almacenamiento.
- Los valores cuantizados de `cache_type_v` requieren `flash_attn: "on"` - `"auto"` no es una garantía; de lo contrario llama-server se niega a arrancar.
- `spec_draft_model` es obligatorio cuando `spec_enabled: true` y `spec_type` es cualquier cosa distinta de `"draft-mtp"` - una petición sin él se rechaza con 400.
- `spec_draft_n_min` / `_p_split` / `_p_min`: null / omitido omite la flag. `0` es un valor real distinto de null y se transmite.

<a id="downloads-models-presets"></a>
## Descargas, modelos, presets

| Método | Endpoint | Descripción |
|---|---|---|
| `GET` / `POST` | `/api/downloads` | Listar / iniciar |
| `GET` / `DELETE` | `/api/downloads/<id>` | Obtener / cancelar |
| `DELETE` | `/api/downloads/<id>/remove` | Eliminar una entrada completada/fallida |
| `GET` | `/api/downloads/<id>/logs`, `.../logs/stream` | Cola / stream SSE |
| `GET` | `/api/models` | Modelos descubiertos (incluye `repo_id` cuando se conoce; los modelos archivados se marcan `archived` con `restore_path`) |
| `POST` | `/api/models/delete` | Eliminar del disco (`{"path": "/models/..."}`) |
| `GET` | `/api/model-layers?path=<path>` | Leer el recuento de capas de los metadatos GGUF |
| `GET` | `/api/disk-space` | Espacio libre/usado en el volumen de modelos |
| `GET` / `PUT` / `DELETE` | `/api/presets/<model_path>` | Obtener / guardar / eliminar un preset (`GET /api/presets` lista todos) |
| `GET` | `/api/engines` | Motores de inferencia de este node: disponibilidad (con razón), capacidades, campos de lanzamiento, catálogo de modelos de Strata, los modelos recomendados de whisper.cpp (cada uno con su estado de descarga en este nodo) y sus idiomas |
| `GET` | `/api/archive` | Estado del archivo (`enabled`, `available`, `reason`, `free_bytes`) y trabajos de movimiento |
| `POST` | `/api/archive` | Archivar un modelo: `{"path": "/models/..."}` (mueve su carpeta entera). 409 cuando está en uso |
| `POST` | `/api/archive/restore` | Restaurar un modelo archivado: `{"path": "<ARCHIVE_DIR>/..."}` |
| `DELETE` | `/api/archive/jobs/<id>` | Cancelar un movimiento en cola/en ejecución (se conserva la fuente), o eliminar uno terminado |
| `POST` | `/api/engines/strata/download` | Pre-descargar los shards de un modelo Strata (`{"model": "strata/qwen-IQ2_XS"}`, opcional `hf_token_id` / `speed_limit_mbps`) |
| `POST` | `/api/engines/whisper/download` | Descargar uno de los modelos recomendados de whisper.cpp (`{"model": "ggml-base.bin"}`, opcional `hf_token_id` / `speed_limit_mbps`). 409 si ya está descargado o tiene una descarga sin terminar |

Cuerpo de descarga: `{"repo_id": "...", "filename": "...", "hf_token": "...", "speed_limit_mbps": 0}`. `filename` vacío descarga el repositorio completo.

Las instancias y presets aceptan un `engine` opcional (`llamacpp` por defecto, o `strata`; inferido de una ruta de modelo `/strata/...`) más, para Strata, `strata_vision` (`no`/`yes`/`cpu`), `strata_kv` (`""`/`int8`/`q4_0`/`k8v4`) `strata_low_ram` (`auto`/`on`/`off`), `strata_layer_split` (vacío = auto, o la capa en la que empieza cada GPU siguiente, p. ej. `18` o `16,32`), `strata_watchdog_s` / `strata_watchdog_io_s` (segundos enteros; vacío = valor por defecto de Strata, `0` = desactivado), `strata_conv_cache_mib` (MB; vacío = elección de Strata, `0` = desactivado), `strata_conv_cache_slots` (`1`-`64`; vacío = valor por defecto de Strata, 4) y `strata_route_tail_skip` (`0` = desactivado, por defecto, o `1`-`9`; no para Qwen3.6-35B-A3B ni Inkling-2-Mini). Qwen3.6-35B-A3B también acepta `strata_parallel` (`1` a `8`, por defecto `1`) e Inkling-2-Mini de `1` a `64`; cualquier otra familia de Strata lo rechaza por encima de `1`. Un lanzamiento desde un archivo `.strata` de Inkling-2-Mini usa `strata` por defecto, y `llamacpp` se rechaza para él. Qwen4-35B-A3B acepta `strata_kv` (`int8`/`q4_0`/`k8v4`, por defecto `int8`), `strata_mtp` (`auto`/`on`/`off`, por defecto `auto`) y `strata_loop` (`off`/`on`, por defecto `off`); un lanzamiento desde su archivo `.strata` también usa `strata` por defecto. Su `thinking_override` acepta `off`/`low`/`high`/`xhigh`; un `strata_effort` antiguo se lee como ese valor. Ling-3.2-Air acepta `strata_thinking` (`off`/`on`, por defecto `off`), `strata_mtp` (`auto`/`on`/`off`, por defecto `auto`) y `strata_tier` (`auto`/`A`/`B`/`C`, por defecto `auto`). Cada uno acepta también `""`, el valor por defecto: sin flag, así que elige el setup de la imagen (los valores por defecto indicados son los de la imagen). Las rutas de modelos Strata son virtuales: `/strata/<family>-<SIZE>`, p. ej. `PUT /api/presets/strata/qwen-IQ2_XS`. Ver [Strata](STRATA.md).

El motor `whisper` (whisper.cpp) acepta `whisper_cpu_only` (`true`/`false`), `whisper_threads` (un número entero; `0`, el valor por defecto, es la mitad de los núcleos del nodo) y `whisper_language` (`auto`, el valor por defecto, o un código de idioma que conozca whisper.cpp, como `en`). No necesita `ctx_size`, y `max_concurrent` siempre es `1`. Un archivo de modelo de whisper.cpp (`ggml-*.bin`) usa `whisper` por defecto, y los demás motores lo rechazan. Ver [Voz a texto](WHISPER.md).

<a id="model-errors-on-inference-routes"></a>
## Errores de modelos en rutas de inferencia

Cuando un modelo no se puede servir, las rutas de Ollama devuelven `{"error": "<message>"}` y las rutas de OpenAI devuelven `{"error": {"message": "<message>", "code": "<code>"}}`. Las rutas de Anthropic devuelven `{"type": "error", "error": {"type": "<type>", "message": "<message>", "details": {"error_code": "<code>"}}}`, con el tipo según el estado: `invalid_request_error` (400, 422), `authentication_error` (401), `not_found_error` (404), `rate_limit_error` (429), `api_error` (500, 502), `overloaded_error` (503) y `timeout_error` (504).

| Estado | Código | Significado |
|---|---|---|
| `429` | `group_full` | Otros nodes alojan el grupo y la cola de al menos un peer está llena. Reintentar puede funcionar. |
| `503` | `group_unavailable` | Otros nodes alojan el grupo, pero ninguno puede aceptar la petición. El mensaje nombra a cada node y el motivo. |
| `503` | `group_stopped` | Todos los miembros del grupo en este node están detenidos |
| `503` | `model_stopping` | El miembro se está apagando |
| `503` | `wake_failed` | El modelo no pudo despertar |
| `503` | `wake_timeout` | El modelo no llegó al estado healthy a tiempo |
| `503` | `model_limit` | Se ha alcanzado **Max models loaded at once** (Settings → Node & limits) y nada se puede desalojar |

Un modelo que simplemente no se conoce devuelve `model '<name>' not found`, como `500` en rutas de Ollama, `503` en rutas de OpenAI y `404` (`not_found_error`) en rutas de Anthropic, sin código. Una petición reenviada que agota el tiempo de espera en un peer devuelve `504`. Un modelo que se lanzó o que ya se estaba cargando pero nunca llega a estar listo devuelve `500`, sin código, y la petición no prueba con otro miembro. Cuando el propio modelo rechaza una petición, por ejemplo por un prompt más largo que su contexto, todas las rutas devuelven el estado y el mensaje del modelo.

<a id="settings-system-request-log"></a>
## Ajustes, sistema, registro de peticiones

| Método | Endpoint | Descripción |
|---|---|---|
| `GET` / `POST` | `/api/settings` | Obtener / guardar ajustes globales. Las claves por node incluyen `eager_wake_enabled` y `eager_wake_polls`; ver [Despertar bajo carga](CLUSTERING.md#waking-under-load) |
| `GET` | `/api/system-info` | Uso de CPU, número de núcleos, uso de RAM |
| `GET` | `/api/gpu-info` | VRAM y utilización por GPU (nativo; se repliega a exec en container). Una GPU que no está en **GPUs instances may use** lleva `excluded: true` |
| `GET` | `/health` | `{"status": "ok"}` - siempre abierto, sin autenticación |
| `GET` | `/api/request-log/conversations` | Conversaciones recientes con metadatos agregados (`limit` en query, por defecto 100, máximo 500) |
| `GET` | `/api/request-log/conversations/<id>` | Todos los turnos registrados de una conversación, del más antiguo primero |
| `GET` | `/api/request-log/stats` | Métricas agregadas (tokens, tokens/s medio/pico, TTFT, latencia, errores, conteos en streaming). Opcional `inst_id` + `window_hours` |

<a id="ollama--openai-compat"></a>
## Compatibilidad con Ollama, OpenAI y Anthropic

Ollama: `/api/tags`, `/api/version`, `/api/show`, `/api/ps`, `/api/chat`, `/api/generate` (chat/generate auto-arrancan).
OpenAI: `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings` (chat auto-arranca). En un cluster, `/v1/embeddings` se enruta entre nodes como las demás rutas de inferencia.
Anthropic: `/v1/messages` (auto-arranca) y `/v1/messages/count_tokens`, enrutadas por `model` como las rutas de OpenAI, también en un cluster. La key puede venir en `x-api-key`. Los overrides de muestreo solo fijan `temperature`, `top_p` y `top_k`; Thinking y los límites de tokens se aplican como en el puerto de la instancia. Los clientes de Anthropic siguen el interruptor de desalojo de la API OpenAI.
`/v1/models` lleva los campos de OpenAI y los de Anthropic (`type`, `display_name`, `created_at`, `max_input_tokens`, `has_more`, `first_id`, `last_id`), así que ambos SDK leen la misma lista. `/v1/models/<id>` devuelve un modelo.
Rerank: `/v1/rerank` (también `/rerank`, `/v1/reranking`), enrutado por `model` como `/v1/embeddings` y auto-arrancado. La instancia debe ejecutar llama-server con `--reranking` (p. ej. Extra Args `--reranking`); si no, se devuelve el propio error 501 de llama-server.
Modelos de decisión: `/v1/systemone` (auto-arranca) - ver [Modelos de decisión](MODELS.md#decision-models).
Voz a texto: `/v1/audio/transcriptions` y `/v1/audio/translations` (`multipart/form-data`, arrancan automáticamente), enrutadas por `model` como las demás rutas, también en un clúster. `/v1/models` lista los modelos de voz; la API de Ollama los deja fuera. Un modelo del tipo equivocado para la ruta devuelve `422`, y una subida por encima del límite `413`. Ver [Voz a texto](WHISPER.md#api).
Base de conocimiento: `/api/kb/*` (solo admin) y el endpoint MCP `/mcp/knowledge` - ver [Knowledge Base & MCP](KNOWLEDGE-BASE.md). Los endpoints node-a-node del cluster usan `X-Cluster-Secret` - ver [Clustering](CLUSTERING.md).
