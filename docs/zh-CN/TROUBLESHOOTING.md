# 故障排除

> **注意：** 本文为译文，可能落后于[英文版](../en/TROUBLESHOOTING.md)；以英文版为准。

完整的“故障现象 → 解决方法”速查表。[README](../../README.md#troubleshooting) 中保留了最常见的 9 个首次运行问题；其余所有内容均在此处。

| 故障现象 | 解决方法 |
|---|---|
| 实例卡在 **starting** 状态 | 点击 Logs 按钮查看日志。常见原因：OOM（内存不足）、模型路径拼写错误、GGUF 文件损坏、镜像尚未拉取 |
| 刚启动后处于 **starting** 且日志为空 | 模型的 Docker 镜像仍在下载，容器启动后日志才会出现。**Stop** 可取消启动 |
| embeddings 或 rerank 请求返回 429 或 504 | 实例的 **Max Concurrent** 会像限制聊天请求一样限制它们。请调高该值或 **Max Queue Depth**，或设为 `0` |
| _"Docker image not found"_ | 拉取对应的镜像：`docker pull ghcr.io/ggml-org/llama.cpp:server-cuda`（或 `server-rocm` / `server-sycl` / `server`） |
| 启动时出现 _"Docker API error"_ | 确保已挂载 `/var/run/docker.sock`（`docker-compose.yml` 中的默认配置） |
| 无 GPU / CUDA 错误 | 确保已安装 NVIDIA Container Toolkit，并且在宿主机上运行 `docker run --gpus all` 正常 |
| 无 GPU / ROCm 错误 | 确保 `/dev/kfd` 和 `/dev/dri` 存在，且你的用户属于 `video`/`render` 用户组 |
| 无 GPU / Intel Arc 错误 | 确保 `/dev/dri` 可访问，且你的用户属于 `video`/`render` 用户组 |
| Vulkan 镜像报错 _"Unable to find group render"_ | 设置 **GPU type** `vulkan` (Settings → Node & limits)，以便 llamaMan 按数字形式附加宿主机的 render/video GID（对于 /etc/group 中未提供 `render` 条目的镜像，基于名称的 group_add 会失败） |
| GPU 状态统计不可用 | NVIDIA：取消 `deploy.resources.reservations` 块的注释。AMD/Intel：确保已挂载 `/sys/class/drm:ro`。Intel Arc 显存显示为 n/a：还需将 `/dev/dri` 作为设备传给 llamaMan 容器（使用 `devices:`，而非卷），并为 A 系列显卡或 6.18 之前的内核添加 `PERFMON` 权能 |
| 检测到错误的 GPU 厂商 | 设置 **GPU type** `cuda`/`rocm`/`intel` (Settings → Node & limits) 进行强制覆盖 |
| 裸机运行时实例卡在 **starting** 状态 | 容器本身健康，但 llamaman 无法连接到该容器。如果自动检测对你的运行环境有误，请显式设置 `LLAMAMAN_IN_DOCKER=false`/`true` |
| whisper.cpp 实例启动后立即停止，退出码 127 | GPU 镜像没有找到 GPU（没有 GPU 时缺少 `libcuda.so.1`）。在启动表单中打开 **CPU only**，或修复 GPU 配置。参见[语音转文字](WHISPER.md#images) |
| `/v1/audio/transcriptions` 返回 `413` | 文件大于 **Largest audio upload**（**Settings → Node & limits**，默认 25 MB）。调高上限，或发送更短的文件 |
| _"the file is not audio the model can read"_（`400`） | whisper.cpp 镜像中的 ffmpeg 无法读取上传的文件。请发送音频：mp3、wav、m4a、ogg、flac、webm |
| _"... is a speech-to-text model; send audio to /v1/audio/transcriptions"_（`422`） | whisper.cpp 模型被发送到了聊天或其他文本路由。语音模型只接受音频 |
| Ollama 客户端的列表中没有 whisper.cpp 模型 | Ollama API（`/api/tags`）不列出语音模型；`/v1/models` 会列出它们。参见[语音转文字](WHISPER.md#api) |
| Strata：_"Docker image 'strata:latest' not found"_ | 在 Settings → Docker Images 中拉取或构建 Strata 镜像（或在克隆的 Strata 仓库中执行 `docker build -t strata .`）。参见 [Strata](STRATA.md) |
| 未列出 Strata 模型 | 设置 **Strata engine** (Settings → Node & limits)；节点必须为 NVIDIA，或处于 ROCm 模式的 AMD（若检测失败请设置 **GPU type** `cuda` / **GPU type** `rocm`；**GPU type** `vulkan` 会被拒绝）。`GET /api/engines` 会显示原因 |
| **Strata** 引擎选项呈灰色 | 模型库中选中了 Strata 无法运行的模型。Strata 只运行其自身的模型文件（包括 Inkling-2-Mini 的 `.strata` 和 GGUF 文件）、这些文件的重命名副本以及 Qwen3.6-35B-A3B 微调模型（参见 [Strata](STRATA.md#qwen36-35b-a3b-与微调模型)）。再次点击所选模型以取消选择，然后选择 Strata 并打开其 **Models** 列表下载一个模型 |
| Strata 实例卡在 **starting** 状态 | 首次启动时需要数分钟属于正常现象（下载 + 打包）。卡片会显示阶段；日志会显示 Strata 的安装设置过程。“setup failed”表示其安装设置中断 —— 查看日志中的 `[X]` 行 |
| Strata 卡片显示 _"this Strata image can't run ... yet: update it"_ | 镜像的引擎没有该模型系列。请在 Settings → Docker Images 中拉取或构建更新的 Strata 镜像 |
| Coder 模型的 Strata 日志出现 _"... is not the published file (SHA-256 ..."_ | Strata 0.2.17 为 Coder 重新固定了 IQ1_M 分片 1。旧文件仍可用，但使用的是旧权重。要使用新版本，请删除 `MODELS_DIR/strata/` 下该模型的文件夹，在 llamaMan 中重新下载并重新启动 |
| Stats 弹窗为空 | 启用 **Settings → App Settings → Request recording**（参见 [Request Recording & Stats](CONFIGURATION.md#request-recording--stats)） |
| 在没有 GPU 直通的主机上启动因 GPU/CDI 错误而失败 | 若没有连接 GPU 设备且仅使用 CPU，请将 **GPU Layers** 设置为 `0`，或修复 GPU 运行时配置 |
| 端口冲突 | 表单会自动建议未使用的端口；如有需要可手动调整 |
| 模型未在 OpenWebUI 中显示 | 确保 `OLLAMA_BASE_URL=http://llamaman:42069`。检查 `/api/tags` 是否能返回模型 |
| OpenWebUI 收到 401 | `require_auth` 处于开启状态（默认）。创建一个 API key 并在 OpenWebUI 中设置 `OPENAI_API_KEYS` |
| 模型满载时 OpenAI 或 Anthropic 客户端收到 503 | 已达到 **Max models loaded at once** (Settings → Node & limits) 上限，且 OpenAI API 和 Anthropic API 默认不执行逐出。提高上限或启用逐出开关：[Model Eviction](MODELS.md#model-eviction) |
| 停止后容器未被清理 | llamaMan 在停止时会删除容器。若崩溃后残留孤儿容器：执行 `docker ps --filter name=llamaman-`，或重启 llamaMan（启动时会自动执行孤儿容器认领机制） |
| 客户端（Hermes / OpenWebUI 等）报告模型训练的 context 窗口而非预设上限 | 升级到 1.1.2+。`/api/ps` 现已包含设置为实例启动时运行时 ctx 的 `context_length`，并且 `/api/show` 的 `model_info["<arch>.context_length"]` 会被实际有效上限覆盖 |
| 客户端查询队列分组名称时获取到自身默认 ctx（例如 128k）而非实际部署的 ctx | `/api/show` 和 `/v1/models` 现在可以在任何集群节点上对队列分组进行响应 —— 即使本地没有该成员 —— 使用来自共享状态的对等节点运行时 ctx。多成员分组报告所有活跃成员中的最小值，确保宣告的值对任何调度目标都是安全的。参见 [Clustering](CLUSTERING.md) |
| 队列分组请求返回 `group_full` 或 `group_unavailable` | 没有节点能接受该请求，消息中列出了每个节点及原因。`group_full` 重试可能成功。其他情况请检查列出的节点：[分组无法提供服务时](CLUSTERING.md#when-a-group-cant-be-served) |
| 队列分组名称未出现在 `/api/tags` 和 `/v1/models` 中 | 已停止的成员以及离线或仅查看节点上的成员不会列出。请确认成员正在运行，并检查其节点上的 `CLUSTER_ADVERTISE_URL`：[队列分组](CLUSTERING.md#queue-groups) |
| 队列分组的休眠成员在没有请求到达时启动 | 分组持续饱和时属于预期行为：[负载下唤醒](CLUSTERING.md#waking-under-load)。要关闭它，请在该节点上将 `eager_wake_enabled` 设为 `false` |
| 启动、唤醒或重启时出现 _"unknown engine 'X' (this node's version is too old)"_ | 模型的设置指定了本节点的 llamaMan 没有的引擎，由更新版本的节点保存。请更新本节点，或在有该引擎的节点上运行该模型 |
