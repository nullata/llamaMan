# REST API

All endpoints return / accept JSON. Management endpoints need a session cookie (browser login) or `Authorization: Bearer <key>`. Model-serving endpoints also require an API key when `require_auth` is on (default): `Authorization: Bearer <key>`, or `x-api-key: <key>` as Anthropic clients send it. Auth details: [Authentication](CONFIGURATION.md#authentication-detail).

## Contents

- [Auth & keys](#auth--keys) · [Instances](#instances) · [Downloads, Models, Presets](#downloads-models-presets) · [Model errors on inference routes](#model-errors-on-inference-routes) · [Settings, System, Request log](#settings-system-request-log) · [Ollama, OpenAI & Anthropic compat](#ollama--openai-compat)

## Auth & keys

| Method | Endpoint | Description |
|---|---|---|
| `GET` / `POST` | `/login` | Login page / authenticate |
| `GET` / `POST` | `/setup` | First-run setup |
| `GET` | `/logout` | End session |
| `GET` / `POST` | `/api/api-keys` | List / create API keys |
| `DELETE` | `/api/api-keys/<id>` | Revoke |

**Key list** (`GET /api/api-keys`): each key's `id`, `name`, `prefix`, `created_at` and `last_used_on`, the UTC date (`YYYY-MM-DD`) the key was last accepted anywhere (model API, an instance's port, the management API, the knowledge base MCP endpoint), or `null` if never. It is stored at most once a day per key, so it is a day, not a time. The key itself and its hash are never returned.

## Instances

| Method | Endpoint | Description |
|---|---|---|
| `GET` / `POST` | `/api/instances` | List / launch |
| `GET` / `DELETE` | `/api/instances/<id>` | Get / stop and remove |
| `POST` | `/api/instances/<id>/restart` | Restart a stopped/sleeping instance |
| `DELETE` | `/api/instances/<id>/remove` | Remove a stopped-instance record |
| `GET` | `/api/instances/<id>/logs`, `.../logs/stream` | Tail / SSE stream logs |
| `GET` | `/api/next-port` | Get next available port from the pool |
| `POST` | `/api/preview-command` | Render the equivalent `llama-server ...` command for a launch body (used by the UI's "Copy llama.cpp command" tool; does not launch anything) |

**Launch body** (`POST /api/instances`): the launch form's fields, serialized as JSON. See the [Launch settings reference](LAUNCH-SETTINGS.md#launch-settings-reference) for every field and its default; enum-valued fields (`flash_attn`, `reasoning_format`, `split_mode`, `cache_type_k/v`, `spec_type`) accept only the values listed there and default to the reference's default. Numeric fields left as `null` or omitted use the reference default; unknown fields are ignored. A launch or restart refused because of the node's current state (a port in use, the model limit reached, one instance per model, a start already in progress) returns `409`.

Boundary quirks worth pinning:

- `n_gpu_layers`: `-1` = **auto** (llama.cpp estimates VRAM), `-2` = **all** (force every layer), `0` = CPU only (no GPU attached to the container), positive N = exactly N layers.
- `n_cpu_moe_layers`: `0` (default) omits both MoE flags. `-1` emits `--cpu-moe` (all routed experts on CPU). Positive N emits `--n-cpu-moe N` (experts of the first N layers on CPU). Inert on dense models.
- `threads`: when set, applies `--threads N` to llama-server **and** sets the container CPU quota to N cores.
- `threads_batch`: null / omitted → the flag is not emitted and llama-server falls back to `--threads`.
- `flash_attn`: legacy `true` / `false` values from pre-tri-state configs are folded on read (`true` → `"on"`, `false` → `"off"`), so no storage migration is needed.
- `cache_type_v` quantized values require `flash_attn: "on"` - `"auto"` is not a guarantee; llama-server refuses to start otherwise.
- `spec_draft_model` is required when `spec_enabled: true` and `spec_type` is anything other than `"draft-mtp"` - a request without it is rejected 400.
- `spec_draft_n_min` / `_p_split` / `_p_min`: null / omitted omits the flag. `0` is a real value distinct from null and is passed through.

## Downloads, Models, Presets

| Method | Endpoint | Description |
|---|---|---|
| `GET` / `POST` | `/api/downloads` | List / start |
| `GET` / `DELETE` | `/api/downloads/<id>` | Get / cancel |
| `DELETE` | `/api/downloads/<id>/remove` | Remove a completed/failed entry |
| `GET` | `/api/downloads/<id>/logs`, `.../logs/stream` | Tail / SSE stream |
| `GET` | `/api/models` | Discovered models (includes `repo_id` when known; archived models flagged `archived` with `restore_path`) |
| `POST` | `/api/models/delete` | Delete from disk (`{"path": "/models/..."}`) |
| `GET` | `/api/model-layers?path=<path>` | Read layer count from GGUF metadata |
| `GET` | `/api/disk-space` | Free/used space on the models volume |
| `GET` / `PUT` / `DELETE` | `/api/presets/<model_path>` | Get / save / delete a preset (`GET /api/presets` lists all) |
| `GET` | `/api/engines` | This node's inference engines: availability (with reason), capabilities, launch fields, Strata's model catalogue, whisper.cpp's recommended models (each with its download state on this node) and languages |
| `GET` | `/api/archive` | Archive status (`enabled`, `available`, `reason`, `free_bytes`) and move jobs |
| `POST` | `/api/archive` | Archive a model: `{"path": "/models/..."}` (moves its whole folder). 409 when in use |
| `POST` | `/api/archive/restore` | Restore an archived model: `{"path": "<ARCHIVE_DIR>/..."}` |
| `DELETE` | `/api/archive/jobs/<id>` | Cancel a queued/running move (source kept), or remove a finished one |
| `POST` | `/api/engines/strata/download` | Pre-download a Strata model's shards (`{"model": "strata/qwen-IQ2_XS"}`, optional `hf_token_id` / `speed_limit_mbps`) |
| `POST` | `/api/engines/whisper/download` | Download one of whisper.cpp's recommended models (`{"model": "ggml-base.bin"}`, optional `hf_token_id` / `speed_limit_mbps`). 409 when it is already downloaded or has an unfinished download |

Download body: `{"repo_id": "...", "filename": "...", "hf_token": "...", "speed_limit_mbps": 0}`. Blank `filename` pulls the full repo.

Instances and presets take an optional `engine` (`llamacpp` default, or `strata`; inferred from a `/strata/...` model path) plus, for Strata, `strata_vision` (`no`/`yes`/`cpu`), `strata_kv` (`""`/`int8`/`q4_0`/`k8v4`) `strata_low_ram` (`auto`/`on`/`off`), `strata_layer_split` (empty = auto, or the layer each later GPU starts at, e.g. `18` or `16,32`), `strata_watchdog_s` / `strata_watchdog_io_s` (whole seconds; empty = Strata's default, `0` = off), `strata_conv_cache_mib` (MB; empty = Strata's choice, `0` = off), `strata_conv_cache_slots` (`1`-`64`; empty = Strata's default, 4) and `strata_route_tail_skip` (`0` = off, the default, or `1`-`9`; not for Qwen3.6-35B-A3B or Inkling-2-Mini). Qwen3.6-35B-A3B also takes `strata_parallel` (`1` to `8`, default `1`) and Inkling-2-Mini takes it from `1` to `64`; any other Strata family refuses it above `1`. Qwen4-35B-A3B takes `strata_kv` (`int8`/`q4_0`/`k8v4`, default `int8`), `strata_mtp` (`auto`/`on`/`off`, default `auto`) and `strata_loop` (`off`/`on`, default `off`). Its `thinking_override` takes `off`/`low`/`high`/`xhigh`; an older `strata_effort` is read as that. Ling-3.2-Air takes `strata_thinking` (`off`/`on`, default `off`), `strata_mtp` (`auto`/`on`/`off`, default `auto`) and `strata_tier` (`auto`/`A`/`B`/`C`, default `auto`). Each of these also takes `""`, the default: no flag, so the image's setup picks (the defaults named are the image's). A launch from an Inkling-2-Mini or Qwen4-35B-A3B `.strata` file defaults to `strata`, and `llamacpp` is refused for it. Strata model paths are virtual: `/strata/<family>-<SIZE>`, e.g. `PUT /api/presets/strata/qwen-IQ2_XS`. See [Strata](STRATA.md).

The engine `whisper` (whisper.cpp) takes `whisper_cpu_only` (`true`/`false`), `whisper_threads` (a whole number; `0`, the default, is half the node's cores) and `whisper_language` (`auto`, the default, or a language code whisper.cpp knows, such as `en`). It needs no `ctx_size`, and `max_concurrent` is always `1`. A whisper.cpp model file (`ggml-*.bin`) defaults to `whisper`, and the other engines refuse it. See [Speech to text](WHISPER.md).

## Model errors on inference routes

When a model can't be served, the Ollama routes return `{"error": "<message>"}` and the OpenAI routes return `{"error": {"message": "<message>", "code": "<code>"}}`. The Anthropic routes return `{"type": "error", "error": {"type": "<type>", "message": "<message>", "details": {"error_code": "<code>"}}}`, with the type from the status: `invalid_request_error` (400, 422), `authentication_error` (401), `not_found_error` (404), `rate_limit_error` (429), `api_error` (500, 502), `overloaded_error` (503) and `timeout_error` (504).

| Status | Code | Meaning |
|---|---|---|
| `429` | `group_full` | Other nodes host the group and at least one peer's queue is full. Retrying can work. |
| `503` | `group_unavailable` | Other nodes host the group, but none can take the request. The message names each node and why. |
| `503` | `group_stopped` | Every member of the group on this node is stopped |
| `503` | `model_stopping` | The member is shutting down |
| `503` | `wake_failed` | The model failed to wake |
| `503` | `wake_timeout` | The model didn't become healthy in time |
| `503` | `model_limit` | The model limit is reached and nothing can be evicted |

A model that simply isn't known returns `model '<name>' not found`, as `500` on Ollama routes, `503` on OpenAI routes and `404` (`not_found_error`) on Anthropic routes, with no code. A forwarded request that times out on a peer returns `504`. A model that was launched or was already loading but never becomes ready returns `500`, with no code, and the request doesn't try another member. When the model itself refuses a request, for example with a prompt longer than its context, every route passes the model's status and message on.

## Settings, System, Request log

| Method | Endpoint | Description |
|---|---|---|
| `GET` / `POST` | `/api/settings` | Get / save global settings. Per-node keys include `eager_wake_enabled` and `eager_wake_polls`; see [Waking under load](CLUSTERING.md#waking-under-load) |
| `GET` | `/api/system-info` | CPU usage, core count, RAM usage |
| `GET` | `/api/gpu-info` | Per-GPU VRAM and utilization (native; falls back to container exec). A GPU left out of **GPUs instances may use** has `excluded: true` |
| `GET` | `/health` | `{"status": "ok"}` - always open, no auth required |
| `GET` | `/api/request-log/conversations` | Recent conversations with rolled-up metadata (`limit` query, default 100, max 500) |
| `GET` | `/api/request-log/conversations/<id>` | All recorded turns for one conversation, oldest first |
| `GET` | `/api/request-log/stats` | Aggregate metrics (tokens, avg/peak tokens/s, TTFT, latency, errors, streamed counts). Optional `inst_id` + `window_hours` |

<a id="ollama--openai-compat"></a>
## Ollama, OpenAI & Anthropic compat

Ollama: `/api/tags`, `/api/version`, `/api/show`, `/api/ps`, `/api/chat`, `/api/generate` (chat/generate auto-start).
OpenAI: `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings` (chat auto-starts). In a cluster, `/v1/embeddings` routes across nodes like the other inference routes.
Anthropic: `/v1/messages` (auto-starts) and `/v1/messages/count_tokens`, routed by `model` like the OpenAI routes, across a cluster too. The key can come in `x-api-key`. Sampling overrides set only `temperature`, `top_p` and `top_k`; Thinking and token limits apply as on the instance port. Anthropic clients follow the OpenAI API's eviction toggle.
`/v1/models` carries OpenAI's fields and Anthropic's (`type`, `display_name`, `created_at`, `max_input_tokens`, `has_more`, `first_id`, `last_id`), so both SDKs read the same list. `/v1/models/<id>` returns one model.
Rerank: `/v1/rerank` (also `/rerank`, `/v1/reranking`), routed by `model` like `/v1/embeddings` and auto-started. The instance must run llama-server with `--reranking` (e.g. Extra Args `--reranking`); otherwise llama-server's own 501 error is returned.
Decision models: `/v1/systemone` (auto-starts) - see [Decision Models](MODELS.md#decision-models).
Speech to text: `/v1/audio/transcriptions` and `/v1/audio/translations` (`multipart/form-data`, auto-start), routed by `model` like the other routes, across a cluster too. `/v1/models` lists speech models; the Ollama API leaves them out. A model of the wrong kind for the route returns `422`, and an upload over the limit `413`. See [Speech to text](WHISPER.md#api).
Knowledge base: `/api/kb/*` (admin-only) and the MCP endpoint `/mcp/knowledge` - see [Knowledge Base & MCP](KNOWLEDGE-BASE.md). Cluster node-to-node endpoints use `X-Cluster-Secret` - see [Clustering](CLUSTERING.md).
