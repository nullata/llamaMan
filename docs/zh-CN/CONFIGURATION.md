# 配置与存储

> **注意：** 本文为译文，可能落后于[英文版](../en/CONFIGURATION.md)；以英文版为准。

裸机运行安装、认证模型详解、GPU 统计信息、请求记录、存储后端以及完整的环境变量参考。

## 目录

- [裸机运行](#running-bare-metal) · [认证详情](#authentication-detail) · [GPU 统计信息](#gpu-统计信息) · [请求记录与统计](#request-recording--stats) · [存储后端](#storage-backends) · [数据库故障应对 (本地镜像)](#surviving-a-database-outage-local-mirror) · [环境变量](#environment-variables)

<a id="running-bare-metal"></a>
## 裸机运行

适用于开发环境或直接在 Docker 中运行管理器本身不太方便的宿主机环境（如 WSL）。llama-server 仍运行在容器中。

```bash
pip install -r requirements.txt
MODELS_DIR=./models DATA_DIR=./data LOGS_DIR=./logs \
  LLAMAMAN_NODE_NAME=dev python app.py
# or under gunicorn:
MODELS_DIR=./models DATA_DIR=./data LOGS_DIR=./logs \
  LLAMAMAN_NODE_NAME=dev gunicorn -c gunicorn.conf.py app:app
```

gunicorn 下的单个进程即可在 `:5000` 上提供 UI/API 服务，并在 `:42069` 上提供 proxy 服务（不使用 gunicorn 的 `python app.py` 仅在 `:5000` 上运行 Flask 开发服务器）。容器与裸机模式会自动检测；如果检测结果与你的运行环境不符，可显式设置 `LLAMAMAN_IN_DOCKER=true` 或 `false`。

<a id="authentication-detail"></a>
## 认证详情

两种凭据类型：

- **Session cookie** 用于 UI（首次启动时通过 `/setup` 创建）
- **API key** 用于外部客户端（`Authorization: Bearer llm-xxxxxxxxxx`），在 UI 的 **API Keys** 下管理

**"Require authentication for all endpoints"** 开关（默认开启）控制模型服务 endpoint 是否要求提供 bearer token：

| 开关状态 | 模型 endpoint（`/api/chat`、`/v1/chat/completions`、每实例端口） | 管理类 endpoint（`/api/instances` 等） |
|--------|--------------------------------------------------------------------------|-----------------------------------------------|
| **开启**（默认） | 必须提供 Bearer token | 必须提供 Bearer token 或 session |
| **关闭** | 公开访问 | 必须提供 Bearer token 或 session |

所有三个端口暴露面（5000、42069、8000-8020）均通过同一个认证 hook。

## GPU 统计信息

每张 GPU 的显存（VRAM）和利用率，原生查询 —— 无需运行中的 llama-server。

| 厂商 | 方法 | 前置要求 |
|---|---|---|
| NVIDIA | `nvidia-ml-py`（直接调用 NVML） | 在 `docker-compose.yml` 中取消 `deploy.resources.reservations` 的注释，以获得 NVIDIA toolkit `utility` 权能 |
| AMD | `/sys/class/drm` sysfs | 挂载 `/sys/class/drm:ro` 卷（默认已包含） |
| Intel Arc | 负载和温度来自 `/sys/class/drm` sysfs；显存来自驱动在 `/dev/dri/renderD*` 上的内存查询 | 与 AMD 相同的挂载配置。若要显示显存，还需将 `/dev/dri` 作为设备传给 llamaMan 容器（使用 `devices:`，而非卷）。A 系列显卡（i915 驱动），以及内核早于 6.18 的 B 系列显卡（xe 驱动），还需要 `PERFMON` 权能（`cap_add: [PERFMON]`）才能报告显存。缺少这些时，仪表盘会将显存显示为 n/a，并附注说明需要添加什么 |

GPU 名称在显卡提供时取自 sysfs。其他 AMD 显卡按 llamaMan 自带的 libdrm `amdgpu.ids` 命名；如需更新的版本，可将宿主机的 `/usr/share/libdrm` 以只读方式挂载。列表中没有的修订版本，如果该芯片已列出的所有修订版本名称相同，则使用该名称。Intel Arc 显卡以及 `amdgpu.ids` 中没有的桌面版 Ryzen 9000 集成显卡按内置列表命名。两者都没有的显卡会在已挂载的系统 `pci.ids` 中查找，否则显示为 "AMD GPU" 或 "Intel GPU"。参见 `docker-compose.yml` 中被注释掉的行。

若无原生访问权限，llamaMan 会回退到在运行中的容器内执行 `nvidia-smi` / `rocm-smi`。统计信息始终反映宿主机 GPU 的完整状态。

<a id="request-recording--stats"></a>
## 请求记录与统计

位于 **Settings → App Settings → Request recording**：**Off**（默认关闭）/ **Per request** / **Per conversation**（按 system prompt + 第一条用户消息的内容哈希对对话轮次进行分组）。每条记录都会捕获请求体 + 信封字段（模型、endpoint、状态、耗时、token 计数）以及**精确的单轮指标**（在生成时间窗口内测量的吞吐量；TTFT）。记录存储在 `RECORDINGS_DIR`（JSON）或 `request_log` 表（MariaDB）中。**Retention (days)** 每小时执行修剪清理（`0` = 永久保留）。 语音转文字请求会记录音频的文件名、大小和哈希以及转写结果，从不记录音频本身：参见[语音转文字](WHISPER.md#request-log)。

每个实例卡片都提供一个 **Stats** 按钮（请求数、平均/峰值吞吐量、平均 TTFT/延迟、token 总数、活跃时间跨度），由请求日志汇总生成 —— 因此在实例停止后数据依然保留，而在关闭记录功能时显示为空状态。顶部的 **Logging** 链接可打开全页面仪表盘（概览卡片、近期对话、单对话下钻详情），支持 24h / 7d / 30d / 全部 时间窗口选择器，并在对话列表上提供按模型和按日期的筛选。

<a id="storage-backends"></a>
## 存储后端

### JSON（默认）

零配置。文件位于 `DATA_DIR`（`/data`）：`state.json`、`presets.json`、`users.json`、`settings.json`、`api_keys.json`、`request_log/`。实例和下载日志输出到 `LOGS_DIR`（`/tmp/llama-logs`）。

### MariaDB / MySQL

```sql
CREATE DATABASE llamaman CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
CREATE USER 'llamaman'@'%' IDENTIFIED BY 'yourpassword';
GRANT ALL PRIVILEGES ON llamaman.* TO 'llamaman'@'%';
```

```yaml
environment:
  - DATABASE_URL=mysql+pymysql://llamaman:yourpassword@host:3306/llamaman
```

数据表在首次连接时自动创建。请求日志写入 `request_log` 表而不是 JSON 的 `request_log/` 目录（使用 MariaDB 时 `RECORDINGS_DIR` 无效）。

按节点划分的模型元数据（源仓库 + 内容哈希）保存在节点作用域的 `model_files` 表中，以 `(node_id, model_path)` 为键。在升级时，每个节点会从传统的共享设置 blob 中复制出自己的条目（仅保留其自身磁盘上存在的路径），并将该 blob 保留作为读取回退和回滚路径。数据库迁移按节点进行版本控制。

> **InnoDB 说明：** 在 utf8mb4 下，`(node_id, model_path)` 大小为 `(64 + 700) × 4 = 3056` 字节，刚好低于 InnoDB 的 3072 字节索引限制，因此建表时使用 `ROW_FORMAT=DYNAMIC`。

MariaDB 同样是启用[集群](CLUSTERING.md)和[知识库](KNOWLEDGE-BASE.md)的前提条件。

<a id="surviving-a-database-outage-local-mirror"></a>
## 数据库故障应对 (本地镜像)

*可选功能，默认关闭。*

配置了 `DATABASE_URL` 后，数据库处于**每个**请求的关键路径上（认证检查每次调用都会读取设置并验证 API key）。如果数据库不可访问，节点将停止服务，且故障期间若容器重启，将完全无法启动。

开启 **Settings → App settings → "Keep a local mirror of the database"**（或设置 `LLAMAMAN_DB_MIRROR=1`），节点就会在 `DATA_DIR/db_mirror/` 中维护一份写透（write-through）本地副本。

| 离线期间仍可工作 | 离线期间受阻 |
|---|---|
| 所有推理（两个端口） | 创建第一个用户（`/setup`）- 全新安装本来就没有镜像可回退 |
| 启动 / 停止 / 休眠 / 唤醒模型 | |
| 下载、模型哈希计算与更新检查 | |
| 创建与编辑**预设**（包括针对刚下载的模型） | |
| 创建与撤销 **API key** | |
| 修改下载和应用**设置** | |
| 添加与移除 **Hugging Face token** | |

离线期间所做的变更会进入一个仅追加的日志，并在重新连接后重放（每 10 秒探测一次）。重放时记录的是*编辑操作*而非最终的行数据，因此另一节点在故障期间所做的修改得以保留（不同的预设字段、不同的设置键、不同的 HF token 均完好保留）。

**要求与注意事项：**

- **`DATA_DIR` 必须是持久化卷**（在示例 compose 文件中已是如此）。
- **每个节点需要独立的 `DATA_DIR`。** 镜像盖有所属节点的 node id 印章；两个节点共享一个目录会直接关闭镜像功能，以避免损坏任一视图。
- **机密数据会落到本地磁盘。** 设置项被原样复制；**Hugging Face token 以明文形式镜像。** 密码与 API key 本就只以哈希形式存储。如果你选择 MariaDB 的部分原因是为了让机密数据不落在单台主机上，那么这一权衡正是该功能需要手动开启（opt-in）的原因。
- **故障期间跨节点负载均衡停止。** 对等节点的存活性数据保存在数据库中；处于降级状态的节点只能感知自己。
- **API key 的变更在重新连接前仅在本地生效。** 离线创建的密钥仅在本节点有效；离线**撤销**的密钥在重新连接前在其他节点依然有效。请据此合理规划密钥撤销。
- 离线期间**请求日志会被丢弃而不是缓冲**（记录中包含完整请求体；在长时间故障中持续缓存可能会填满磁盘卷）。
- **在故障中途关闭镜像功能将被推迟**至重新连接后执行。
- 模式迁移绝不会在降级状态下运行；它们会在重新连接后、执行任何日志重放之前对照真实数据库执行。

<a id="environment-variables"></a>
## 环境变量

只有三个是必需的：`LLAMAMAN_NODE_NAME`、`HOST_MODELS_DIR` 和 `HOST_LOGS_DIR`。其余的有默认值、会自动检测，或在应用中设置。

### 已移至 Settings

这些现在在应用中设置。每个变量在 **Settings 中保存该值之前** 仍然有效；保存后以存储的值（数据库或 JSON 后端）为准，变量将被忽略。通过环境变量配置它们已弃用并将被移除——Settings 页面和启动日志会列出仍在使用的变量。

| 变量 | 设置 | 范围 |
|---|---|---|
| `LLAMAMAN_MAX_MODELS` | Node & limits → Max models loaded at once (默认 `1`) | 每个节点 |
| `GPU_TYPE` | Node & limits → GPU type | 每个节点 |
| `LLAMA_GPU_DEVICES` | Node & limits → GPUs instances may use | 每个节点 |
| `STRATA_ENABLED` | Node & limits → Strata engine | 每个节点 |
| `LLAMA_IMAGE` | Docker Images → Default llama.cpp image (留空 = 按 GPU 类型) | 每个节点 |
| `STRATA_IMAGE` / `STRATA_BUILD_IMAGE` | Docker Images → Default Strata image / Built image name | 每个节点 |
| `LLAMAMAN_IDLE_TIMEOUT` | Node & limits → Idle timeout for API-loaded models | 所有节点 |
| `HEALTH_CHECK_TIMEOUT` / `MODEL_LOAD_TIMEOUT` / `REQUEST_TIMEOUT` / `STRATA_LOAD_TIMEOUT` | Node & limits → 各项超时 | 所有节点 |
| `LLAMAMAN_PDF_MAX_CONCURRENT` | Node & limits → PDF pages rasterized at once | 所有节点 |
| `CLUSTER_NODE_ONLINE_WINDOW_S` | Node & limits → Node offline after | 所有节点 |
| `STRATA_REPO` / `STRATA_REPO_REF` / `STRATA_WEB_HOSTS` | Docker Images → Strata | 所有节点 |

### 核心变量

| 变量名 | 默认值 | 描述 |
|---|---|---|
| `LLAMAMAN_NODE_NAME` | *(必填)* | **必填。** 唯一且稳定的标识符 —— 存储状态的分区键以及集群身份标识。可为任意字符串；选定后请保持不变（后续更改会导致已存储状态变成孤儿数据）。 |
| `MODELS_DIR` | `/models` | 扫描模型文件的目录（容器内路径） |
| `DATA_DIR` | `/data` | 持久化配置/状态的目录（JSON 文件） |
| `RECORDINGS_DIR` | `{DATA_DIR}/request_log` | 存放按对话划分的请求日志记录的目录。仅限 JSON 后端；当配置了 `DATABASE_URL` 时被忽略 |
| `LOGS_DIR` | `/tmp/llama-logs` | 存放实例和下载日志的目录（容器内路径） |
| `HOST_MODELS_DIR` | *(与 `MODELS_DIR` 相同)* | 模型卷在**宿主机端**的绝对路径。必须与 `-v /host/path:/models` 的左侧匹配 —— 在生成同级容器时传递给 Docker daemon |
| `HOST_LOGS_DIR` | *(与 `LOGS_DIR` 相同)* | 日志卷在宿主机端的绝对路径。要求与 `HOST_MODELS_DIR` 相同 |
| `ARCHIVE_DIR` | 挂载时为 `/archive` | 在 `/archive` 挂载卷即可启用 [模型归档](MODELS.md#model-archive)。仅在使用其他容器路径时设置 |
| `PORT_RANGE_START` / `PORT_RANGE_END` | `8000` / `8020` | 实例的公共端口池。llamaMan 代理后面的实例在 **llamaMan 容器内** 监听这些端口，因此发布时容器一侧必须是该范围（例如 `18000-18020:8000-8020`）；未发布时启动日志会发出警告 |
| `INTERNAL_PORT_RANGE_START` / `INTERNAL_PORT_RANGE_END` | `9000` / `9020` | 在代理后运行的 llama-server 容器所发布的主机端口。仅在与主机上的其他服务冲突时修改 |
| `LLAMAMAN_PROXY_PORT` | `42069` | Ollama 兼容 proxy 的端口 |
| `SECRET_KEY` | *(自动)* | Flask session 密钥。未设置时自动生成一次随机密钥并保存在 `DATA_DIR/secret_key`；要更换密钥，请删除该文件并重启（所有会话都会退出登录）。多副本部署时请显式设置。docker-compose 旧的示例值 `change-me-to-something-random` 会被忽略 |
| `SESSION_COOKIE_NAME` | `llamaman_session` | Session cookie 名称。使用命名空间以确保 llamaman 能与同一主机上的其他 Flask 应用共存 —— cookie 的作用域取决于 host+path，而非端口 |
| `DATABASE_URL` | *(未设置)* | MariaDB/MySQL 连接字符串。未设置 = 使用 JSON 文件 |
| `LLAMAMAN_DB_MIRROR` | *(未设置)* | 强制开启（`1`）/ 关闭（`0`）本地 DB 镜像，覆盖按节点的设置。仅在设置了 `DATABASE_URL` 时有意义 |

### Docker / GPU

| 变量名 | 默认值 | 描述 |
|---|---|---|
| `LLAMA_NETWORK` | *（本容器所在网络）* | llama-server 容器加入的 Docker 网络。从 llamaMan 容器自动检测；仅在需要覆盖时设置（容器未接入的网络会在启动时报告） |
| `LLAMA_CONTAINER_PREFIX` | `llamaman-` | 生成的 llama-server 容器的名称前缀 |
| `LLAMAMAN_IN_DOCKER` | *(自动)* | llamaman 本身是否运行在容器中。根据标记文件 + cgroups 自动检测。可显式设置 `true`/`false` 覆盖 |
| `LLAMA_HOST_ADDR` | `localhost` | 裸机运行时用于访问生成容器映射端口的主机地址 |

### Strata

可选配置；参见 [Strata](STRATA.md)。

| 变量名 | 默认值 | 描述 |
|---|---|---|
| `STRATA_DATA_VOLUME` | `llamaman-strata-data` | 挂载在每个 Strata 容器中 `/data` 下的 Docker 具名卷（模型文件、pack、MTP 层、按模型 setup；每个模型 70-120 GB）。Docker 首次使用时自动创建 |
| `HOST_STRATA_DATA_DIR` | *(未设置)* | 替代具名卷挂载到 `/data` 的宿主机路径。优先级高于 `STRATA_DATA_VOLUME` |
| `STRATA_SRC_DIR` | `$DATA_DIR/engines/Strata` | 保存已下载仓库的目录（构建上下文）。其 commit 记录在旁边的 `Strata.source.json` 中 |

<a id="clustering"></a>
### 集群

可选配置。Core 下的 `LLAMAMAN_NODE_NAME` 兼作集群身份标识，且所有安装方式均需要设置。

| 变量名 | 默认值 | 描述 |
|---|---|---|
| `CLUSTER_ENABLED` | `false` | 设为真值以将此节点加入集群。需要配置 `CLUSTER_SECRET`；若密钥为空则发出警告并忽略 |
| `CLUSTER_SECRET` | *(未设置)* | 用于所有节点间 HTTP 通信的共享 bearer token（`X-Cluster-Secret`）。在每个节点上必须相同。请在受信任网络或 TLS 保护下使用较长的随机值 |
| `CLUSTER_ADVERTISE_URL` | *(未设置)* | 对等节点访问**本节点** UI/API 的地址 —— 其他主机可路由访问的主机名/IP（不能是 `localhost`）。缺少此项时节点为只读状态 |
| `CLUSTER_NODE_ONLINE_WINDOW_S` | `45` | 节点显示为离线前距离上次心跳的秒数。若节点在负载下或时钟偏差时发生抖动，请调大此值 |
| `LLAMAMAN_PERF_LOG` | *(关闭)* | 诊断日志。设为真值可针对疑似较慢的路径记录每阶段耗时（`perf <name> <ms>`）：远程实例停止、集群 proxy 转发、可达性探测、心跳快照、认证检查、`save_state`、容器统计。默认关闭；关闭时开销可忽略不计 |
