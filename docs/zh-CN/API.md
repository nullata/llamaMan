# REST API

> **注意：** 本文为译文，可能落后于[英文版](../en/API.md)；以英文版为准。

所有 endpoint 均接收 / 返回 JSON。管理类 endpoint 需要 session cookie（浏览器登录）或 `Authorization: Bearer <key>`。当开启 `require_auth` 时（默认开启），模型服务类 endpoint 同样需要 API key：`Authorization: Bearer <key>`，或 Anthropic 客户端发送的 `x-api-key: <key>`。认证详情参见：[认证](CONFIGURATION.md#authentication-detail)。

## 目录

- [认证与密钥](#认证与密钥) · [实例](#实例) · [下载、模型、预设](#下载模型预设) · [推理路由上的模型错误](#model-errors-on-inference-routes) · [设置、系统、请求日志](#设置系统请求日志) · [Ollama、OpenAI 与 Anthropic 兼容](#ollama--openai-compat)

## 认证与密钥

| Method | Endpoint | 描述 |
|---|---|---|
| `GET` / `POST` | `/login` | 登录页面 / 认证 |
| `GET` / `POST` | `/setup` | 首次运行初始化设置 |
| `GET` | `/logout` | 结束会话 |
| `GET` / `POST` | `/api/api-keys` | 列出 / 创建 API key |
| `DELETE` | `/api/api-keys/<id>` | 撤销 API key |

**Key 列表** (`GET /api/api-keys`)：每个 key 的 `id`、`name`、`prefix`、`created_at` 和 `last_used_on`。`last_used_on` 是该 key 最后一次在任意位置被接受的 UTC 日期（`YYYY-MM-DD`）（模型 API、实例的端口、管理 API、知识库的 MCP 端点），从未使用过则为 `null`。每个 key 每天最多写入一次,所以它是日期而不是时间。不会返回 key 本身或其哈希。

## 实例

| Method | Endpoint | 描述 |
|---|---|---|
| `GET` / `POST` | `/api/instances` | 列出 / 启动实例 |
| `GET` / `DELETE` | `/api/instances/<id>` | 获取 / 停止并删除实例 |
| `POST` | `/api/instances/<id>/restart` | 重启已停止/休眠的实例 |
| `DELETE` | `/api/instances/<id>/remove` | 删除已停止实例的记录 |
| `GET` | `/api/instances/<id>/logs`, `.../logs/stream` | 查看尾部日志 / SSE 流式日志 |
| `GET` | `/api/next-port` | 从端口池中获取下一个可用端口 |
| `POST` | `/api/preview-command` | 将启动请求体渲染为等效的 `llama-server ...` 命令（UI 中“Copy llama.cpp command”工具所用；不启动任何实例） |

**启动请求体（Launch body）** (`POST /api/instances`)：启动表单中的各项字段，序列化为 JSON。有关每个字段及其默认值，请参见[启动设置参考](LAUNCH-SETTINGS.md#launch-settings-reference)；枚举值字段（`flash_attn`、`reasoning_format`、`split_mode`、`cache_type_k/v`、`spec_type`）仅接受参考文档中列出的值，并默认为参考文档中的默认值。数值字段若为 `null` 或省略则使用参考默认值；未知字段会被忽略。因节点当前状态（端口被占用、达到模型数量上限、每个模型仅一个实例、已有启动在进行）而被拒绝的启动或重启返回 `409`。

值得注意的边界行为：

- `n_gpu_layers`：`-1` = **auto**（llama.cpp 自动估算 VRAM），`-2` = **all**（强制卸载所有层），`0` = 仅 CPU（容器不附加 GPU），正整数 N = 恰好卸载 N 层。
- `n_cpu_moe_layers`：`0`（默认）省略两个 MoE 标志。`-1` 生成 `--cpu-moe`（所有路由的专家置于 CPU）。正整数 N 生成 `--n-cpu-moe N`（前 N 层的专家置于 CPU）。在稠密（dense）模型上无效。
- `threads`：设置时，向 llama-server 应用 `--threads N` **并**将容器 CPU 配额限制为 N 核。
- `threads_batch`：null / 省略 → 不生成该标志，llama-server 回退至 `--threads`。
- `flash_attn`：从早期非三态配置遗留的 `true` / `false` 值在读取时会被折叠（`true` → `"on"`，`false` → `"off"`），因此无需存储迁移。
- `cache_type_v` 量化值需要 `flash_attn: "on"` —— `"auto"` 不保证可用；否则 llama-server 会拒绝启动。
- 当 `spec_enabled: true` 且 `spec_type` 为除 `"draft-mtp"` 之外的任何值时，必须提供 `spec_draft_model` —— 缺少该参数的请求会被拒绝并返回 400。
- `spec_draft_n_min` / `_p_split` / `_p_min`：null / 省略时会省略该标志。`0` 是有意义的有效值（不同于 null），会被正常透传。

## 下载、模型、预设

| Method | Endpoint | 描述 |
|---|---|---|
| `GET` / `POST` | `/api/downloads` | 列出 / 开始下载 |
| `GET` / `DELETE` | `/api/downloads/<id>` | 获取 / 取消下载 |
| `DELETE` | `/api/downloads/<id>/remove` | 移除已完成/失败的下载记录 |
| `GET` | `/api/downloads/<id>/logs`, `.../logs/stream` | 查看尾部日志 / SSE 流 |
| `GET` | `/api/models` | 已发现的模型（已知时包含 `repo_id`；已归档模型标记为 `archived` 并带有 `restore_path`） |
| `POST` | `/api/models/delete` | 从磁盘删除（`{"path": "/models/..."}`） |
| `GET` | `/api/model-layers?path=<path>` | 从 GGUF 元数据中读取层数 |
| `GET` | `/api/disk-space` | 模型卷的可用/已用空间 |
| `GET` / `PUT` / `DELETE` | `/api/presets/<model_path>` | 获取 / 保存 / 删除预设（`GET /api/presets` 列出所有预设） |
| `GET` | `/api/engines` | 当前节点的推理引擎：可用性（附原因）、功能特性、启动字段、Strata 的模型目录、whisper.cpp 的推荐模型（每个都带有在本节点上的下载状态）及其支持的语言 |
| `GET` | `/api/archive` | 归档状态（`enabled`、`available`、`reason`、`free_bytes`）及迁移任务 |
| `POST` | `/api/archive` | 归档模型：`{"path": "/models/..."}`（移动其整个文件夹）。使用中时返回 409 |
| `POST` | `/api/archive/restore` | 恢复已归档模型：`{"path": "<ARCHIVE_DIR>/..."}` |
| `DELETE` | `/api/archive/jobs/<id>` | 取消排队中/运行中的迁移（保留源文件），或移除已完成的任务 |
| `POST` | `/api/engines/strata/download` | 预下载 Strata 模型的分片（`{"model": "strata/qwen-IQ2_XS"}`，可选 `hf_token_id` / `speed_limit_mbps`） |
| `POST` | `/api/engines/whisper/download` | 下载 whisper.cpp 的一个推荐模型（`{"model": "ggml-base.bin"}`，可选 `hf_token_id` / `speed_limit_mbps`）。已下载或有未完成的下载时返回 409 |

下载请求体：`{"repo_id": "...", "filename": "...", "hf_token": "...", "speed_limit_mbps": 0}`。留空 `filename` 会拉取整个仓库。

实例和预设支持可选的 `engine`（默认 `llamacpp`，或 `strata`；可从 `/strata/...` 模型路径推断），对于 Strata 还支持 `strata_vision`（`no`/`yes`/`cpu`）、`strata_kv`（`""`/`int8`/`q4_0`/`k8v4`）、`strata_low_ram`（`auto`/`on`/`off`）、`strata_layer_split`（留空 = auto，或后续每块 GPU 起始的层，例如 `18` 或 `16,32`）、`strata_watchdog_s` / `strata_watchdog_io_s`（整数秒；留空 = Strata 默认值，`0` = 关闭）、`strata_conv_cache_mib`（MB；留空 = Strata 的选择，`0` = 关闭）、`strata_conv_cache_slots`（`1`-`64`；留空 = Strata 默认值，4）以及 `strata_route_tail_skip`（`0` = 关闭，默认，或 `1`-`9`；不适用于 Qwen3.6-35B-A3B 和 Inkling-2-Mini）。Qwen3.6-35B-A3B 还支持 `strata_parallel`（`1` 到 `8`，默认 `1`），Inkling-2-Mini 支持 `1` 到 `64`；其他 Strata 系列会拒绝大于 `1` 的值。从 Inkling-2-Mini 的 `.strata` 文件启动时默认使用 `strata`，并拒绝 `llamacpp`。Qwen4-35B-A3B 支持 `strata_kv`（`int8`/`q4_0`/`k8v4`，默认 `int8`）、`strata_mtp`（`auto`/`on`/`off`，默认 `auto`）和 `strata_loop`（`off`/`on`，默认 `off`）；从其 `.strata` 文件启动时同样默认使用 `strata`。其 `thinking_override` 支持 `off`/`low`/`high`/`xhigh`；旧的 `strata_effort` 会按此读取。Ling-3.2-Air 接受 `strata_thinking`（`off`/`on`，默认 `off`）、`strata_mtp`（`auto`/`on`/`off`，默认 `auto`）和 `strata_tier`（`auto`/`A`/`B`/`C`，默认 `auto`）。每一项也接受 `""`（默认）：不传参数，由镜像的 setup 决定（所写默认值为镜像的默认值）。Strata 模型路径为虚拟路径：`/strata/<family>-<SIZE>`，例如 `PUT /api/presets/strata/qwen-IQ2_XS`。参见 [Strata](STRATA.md)。

引擎 `whisper`（whisper.cpp）接受 `whisper_cpu_only`（`true`/`false`）、`whisper_threads`（整数；默认的 `0` 表示节点核心数的一半）和 `whisper_language`（默认的 `auto`，或 whisper.cpp 支持的语言代码，例如 `en`）。它不需要 `ctx_size`，`max_concurrent` 始终为 `1`。whisper.cpp 模型文件（`ggml-*.bin`）默认使用 `whisper`，其他引擎会拒绝它。参见[语音转文字](WHISPER.md)。

<a id="model-errors-on-inference-routes"></a>
## 推理路由上的模型错误

当模型无法提供服务时，Ollama 路由返回 `{"error": "<message>"}`，OpenAI 路由返回 `{"error": {"message": "<message>", "code": "<code>"}}`。Anthropic 路由返回 `{"type": "error", "error": {"type": "<type>", "message": "<message>", "details": {"error_code": "<code>"}}}`，type 取决于状态码：`invalid_request_error` (400, 422), `authentication_error` (401), `not_found_error` (404), `rate_limit_error` (429), `api_error` (500, 502), `overloaded_error` (503)、`timeout_error` (504)。

| 状态码 | 错误码 | 含义 |
|---|---|---|
| `429` | `group_full` | 其他节点托管该分组，且至少一个对等节点的队列已满。重试可能成功。 |
| `503` | `group_unavailable` | 其他节点托管该分组，但没有节点能接受请求。消息中会列出每个节点及原因。 |
| `503` | `group_stopped` | 该分组在本节点上的所有成员都已停止 |
| `503` | `model_stopping` | 该成员正在关闭 |
| `503` | `wake_failed` | 模型唤醒失败 |
| `503` | `wake_timeout` | 模型未能及时变为 healthy |
| `503` | `model_limit` | 已达到 **Max models loaded at once** (Settings → Node & limits)，且没有可逐出的模型 |

仅仅是未知的模型会返回 `model '<name>' not found`，在 Ollama 路由上为 `500`，在 OpenAI 路由上为 `503`，在 Anthropic 路由上为 `404`（`not_found_error`），不带错误码。转发的请求在对等节点上超时会返回 `504`。已启动或已在加载、但始终未就绪的模型会返回不带错误码的 `500`，且该请求不会尝试其他成员。当模型本身拒绝请求时（例如 prompt 超出其上下文长度），每个路由都会原样返回模型的状态码和消息。

## 设置、系统、请求日志

| Method | Endpoint | 描述 |
|---|---|---|
| `GET` / `POST` | `/api/settings` | 获取 / 保存全局设置。节点级键包括 `eager_wake_enabled` 和 `eager_wake_polls`；参见[负载下唤醒](CLUSTERING.md#waking-under-load) |
| `GET` | `/api/system-info` | CPU 使用率、核心数、RAM 使用量 |
| `GET` | `/api/gpu-info` | 每张 GPU 的 VRAM 和利用率（原生读取；回退至容器内 exec 读取）。未包含在 **GPUs instances may use** 中的 GPU 带有 `excluded: true` |
| `GET` | `/health` | `{"status": "ok"}` - 始终公开，无需认证 |
| `GET` | `/api/request-log/conversations` | 包含汇总元数据的近期对话（`limit` 查询参数，默认 100，最大 500） |
| `GET` | `/api/request-log/conversations/<id>` | 单个对话的所有记录轮次，按时间从旧到新排列 |
| `GET` | `/api/request-log/stats` | 聚合指标（token 数、平均/峰值 token/s、TTFT、延迟、错误、流式请求数）。可选 `inst_id` + `window_hours` |

<a id="ollama--openai-compat"></a>
## Ollama、OpenAI 与 Anthropic 兼容

Ollama：`/api/tags`、`/api/version`、`/api/show`、`/api/ps`、`/api/chat`、`/api/generate`（chat/generate 会自动按需启动）。
OpenAI：`/v1/models`、`/v1/chat/completions`、`/v1/completions`、`/v1/embeddings`（chat 会自动按需启动）。在集群中，`/v1/embeddings` 与其他推理路由一样在节点间路由。
Anthropic：`/v1/messages`（自动按需启动）和 `/v1/messages/count_tokens`，与 OpenAI 路由一样按 `model` 路由，集群中亦然。key 可以放在 `x-api-key` 中。采样覆盖只设置 `temperature`、`top_p` 和 `top_k`；Thinking 和 token 上限的作用与实例端口上相同。Anthropic 客户端遵循 OpenAI API 的逐出开关。
`/v1/models` 同时带有 OpenAI 的字段和 Anthropic 的字段 (`type`, `display_name`, `created_at`, `max_input_tokens`, `has_more`, `first_id`, `last_id`)，因此两种 SDK 读取的是同一个列表。`/v1/models/<id>` 返回单个模型。
Rerank：`/v1/rerank`（也可用 `/rerank`、`/v1/reranking`），与 `/v1/embeddings` 一样按 `model` 路由并自动启动。实例必须以 `--reranking` 运行 llama-server（例如在 Extra Args 中加入 `--reranking`）；否则会返回 llama-server 自身的 501 错误。
决策模型：`/v1/systemone`（自动启动）- 参见[决策模型](MODELS.md#decision-models)。
语音转文字：`/v1/audio/transcriptions` 与 `/v1/audio/translations`（`multipart/form-data`，自动启动），与其他路由一样按 `model` 路由，集群中也是如此。`/v1/models` 会列出语音模型；Ollama API 不列出它们。模型类型与路由不符时返回 `422`，上传超过上限时返回 `413`。参见[语音转文字](WHISPER.md#api)。
知识库：`/api/kb/*`（仅限管理员）及 MCP endpoint `/mcp/knowledge` - 参见[知识库与 MCP](KNOWLEDGE-BASE.md)。集群节点间 endpoint 使用 `X-Cluster-Secret` - 参见[集群](CLUSTERING.md)。
