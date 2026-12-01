<p align="center">
  <img src="https://raw.githubusercontent.com/nullata/llamaMan/main/docs/images/llamaman-logo.png" alt="llamaMan" width="720">
</p>

<h3 align="center">One endpoint for all your local models.</h3>

<p align="center">
  Launch, sleep, wake and evict <a href="https://github.com/ggml-org/llama.cpp">llama.cpp</a> and <a href="https://github.com/Niko1221/Strata">Strata</a> containers on one machine or a whole cluster,<br>
  behind a single Ollama- and OpenAI-compatible API, driven from a browser UI.
</p>

<p align="center">
  <a href="https://github.com/nullata/llamaMan/releases"><img src="https://img.shields.io/github/v/release/nullata/llamaMan?style=flat-square&color=10b981&label=release" alt="Release"></a>
  <a href="https://hub.docker.com/r/nullata/llamaman"><img src="https://img.shields.io/docker/pulls/nullata/llamaman?style=flat-square&color=10b981&logo=docker&logoColor=white" alt="Docker pulls"></a>
  <a href="https://github.com/nullata/llamaMan/pkgs/container/llamaman"><img src="https://img.shields.io/badge/ghcr.io-nullata%2Fllamaman-10b981?style=flat-square&logo=github" alt="GHCR"></a>
  <a href="https://github.com/nullata/llamaMan/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Elastic%202.0-10b981?style=flat-square" alt="License"></a>
  <a href="https://github.com/nullata/llamaMan/stargazers"><img src="https://img.shields.io/github/stars/nullata/llamaMan?style=flat-square&color=10b981" alt="Stars"></a>
</p>

<p align="center">
  <b><a href="https://github.com/nullata/llamaMan">Source & full docs on GitHub</a></b>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/nullata/llamaMan/main/docs/images/dashboard.png" alt="llamaMan dashboard: systems, GPUs and instances" width="900">
</p>

## 🦙 What it is

llamaMan is an orchestration engine for local inference servers, and it drops in for [Open WebUI](https://github.com/open-webui/open-webui). It has no inference code and no GPU dependency of its own: engines run as sibling containers over the Docker socket, so upgrading llama.cpp means pulling a newer `server` image.

Requests for a model that isn't running start or wake it on demand, and when you hit your limit on concurrently loaded models, the one idle longest is evicted to make room. With clustering turned on, nodes share state through a common database and heartbeats, and a request for a queue group goes to the least-loaded awake member on any node — if its local queue backs up, it moves to a peer with free capacity.

## ✨ Features

- 🎛️ **Universal GPU image** - one image, auto-detects NVIDIA / AMD (ROCm) / Intel Arc / CPU. Vulkan is opt-in (GPU type in **Settings → Node & limits**) for AMD/Intel hosts falling back off ROCm/SYCL.
- 📚 **Model library + downloader** - scans `/models` for GGUF, pulls from HuggingFace with speed limits, resume, auto-retry, and republish detection with atomic re-pull
- 🚀 **One-click launch + presets** - per-model launch settings with live updates for the fields that don't need a relaunch (idle-timeout, gates, sampling overrides)
- 📈 **Instance management** - stop / restart / logs / stats; per-GPU VRAM, container CPU% + RAM, and per-instance throughput / TTFT / latency rolled up from the request log
- 🔌 **Ollama + OpenAI proxy on `:42069`** - Open WebUI drops in, auto-starts models on demand, LRU-evicts once the model limit is hit
- 🎯 **Decision models** - typed-question models (Jev-style System One) served on `POST /v1/systemone` with auto-start and cluster routing; chat endpoints refuse them. See the [Decision Models docs on GitHub](https://github.com/nullata/llamaman/blob/main/docs/en/MODELS.md#decision-models)
- ⚙️ **Flash Attention + KV cache quant + reasoning format + load mode** - `--flash-attn`, `--cache-type-k/v`, `--reasoning-format`, `--load-mode` (mmap/mlock/dio) all exposed; UI enforces the quantized-V-requires-FA-On constraint
- 🔁 **Anti-Loop** - DRY sampler (soft, sampling-time) + proxy-side output loop detection that watches the streamed text and hard-kills the turn when a large chunk repeats often enough. Both off by default, tuned per preset
- ⏩ **Speculative decoding** - all five draft-model families (`draft-simple/-mtp/-dflash/-dspark/-eagle3`) with advanced knobs (`n-min`, `p-split`, `p-min`)
- 🧩 **MoE offload** - `--cpu-moe` / `--n-cpu-moe` exposed as a sentinel int; shrinks big-MoE VRAM ~4-10x by pinning routed experts to CPU while attention / embeddings stay on GPU
- 🖼️ **Image & PDF input** - `--mmproj` for vision models, PDFs rasterized page-by-page (or inlined as text via the born-digital shortcut). Works on OpenAI `image_url`/`file` and Ollama `images[]`
- 🔐 **Auth** - user accounts, API keys (bearer tokens), toggle for whether model endpoints require auth
- 🌐 **Persistent state, JSON or MariaDB** - MariaDB unlocks multi-node clustering (shared dashboard, cross-node launch/download, shared-queue load balancing) and an optional local write-through mirror that keeps the node serving through a DB outage
- 📝 **Request recording + logging dashboard** - opt-in per-request or per-conversation recording with retention, plus a dedicated logging page
- 🧠 **Knowledge base + MCP server** - opt-in (MariaDB 11.8+): store documents as topics, search them by meaning with your own embedding model, and serve them to MCP clients at `:42069/mcp/knowledge`, with an optional private knowledge base per API key. See the [Knowledge Base & MCP docs on GitHub](https://github.com/nullata/llamaman/blob/main/docs/en/KNOWLEDGE-BASE.md)
- ⚡ **Strata engine** - opt-in (NVIDIA or AMD): launch [Strata](https://github.com/Niko1221/Strata) instances next to llama.cpp ones. See the [Strata docs on GitHub](https://github.com/nullata/llamaman/blob/main/docs/en/STRATA.md)

## 🏷️ Tags

- `latest`, `<version>` - universal image, auto-detects GPU vendor

## 🚀 Quick Start

Pull the llama.cpp server image for your GPU, then run llamaMan. `HOST_MODELS_DIR` / `HOST_LOGS_DIR` MUST be the absolute paths on the Docker host - llamaMan passes them to the daemon when spawning sibling llama-server containers.

```bash
docker network create llamaman-net

docker run -d \
  --name llamaman \
  --network llamaman-net \
  -p 5000:5000 -p 42069:42069 -p 18000-18020:8000-8020 \
  -v /path/to/models:/models \
  -v /path/to/data:/data \
  -v /path/to/logs:/tmp/llama-logs \
  -v /var/run/docker.sock:/var/run/docker.sock \
  -v /sys/class/drm:/sys/class/drm:ro \
  -e HOST_MODELS_DIR=/path/to/models \
  -e HOST_LOGS_DIR=/path/to/logs \
  -e LLAMAMAN_NODE_NAME=srv1 \
  --restart unless-stopped \
  nullata/llamaman:latest
```

The same image is also published to GitHub's registry as `ghcr.io/nullata/llamaman:latest` (and `:<version>`), for hosts where Docker Hub's pull rate limits are a problem. Substitute it wherever `nullata/llamaman` appears below.

`LLAMAMAN_NODE_NAME` is **required** - the container refuses to start without it. Pick it once and keep it (changing later orphans stored state). See the full env-var list below.

For native NVIDIA VRAM monitoring (via `nvidia-ml-py`), also add:
```bash
  --gpus '"driver=nvidia,capabilities=utility"' \
```

### Docker Compose

```yaml
services:
  llamaman:
    image: nullata/llamaman:latest
    ports:
      - "5000:5000"
      - "42069:42069"
      - "18000-18020:8000-8020"
    volumes:
      - /path/to/models:/models
      - /path/to/data:/data
      - /path/to/logs:/tmp/llama-logs
      - /var/run/docker.sock:/var/run/docker.sock
      - /sys/class/drm:/sys/class/drm:ro
    environment:
      - LLAMAMAN_NODE_NAME=srv1
      - HOST_MODELS_DIR=/path/to/models
      - HOST_LOGS_DIR=/path/to/logs
    # NVIDIA native GPU monitoring - uncomment on NVIDIA hosts.
    # deploy:
    #   resources:
    #     reservations:
    #       devices:
    #         - driver: nvidia
    #           capabilities: [utility]
    networks: [llamaman-net]
    restart: unless-stopped

networks:
  llamaman-net:
    driver: bridge
    name: llamaman-net
```

## 🏁 First Launch

1. Open <http://localhost:5000>
2. Create an admin account on `/setup`
3. Drop GGUF files into `/models` (or download via the UI)

## 🔌 Ports & Volumes

| Port | Purpose |
|---|---|
| `5000` | Management UI + REST API |
| `42069` | Ollama-compatible API proxy |
| `18000-18020` | Instances behind llamaMan's proxy (container ports 8000-8020) |

| Path | Purpose |
|---|---|
| `/models` | GGUF model files |
| `/data` | Persistent state: instances, presets, users, API keys, settings, request logs |
| `/tmp/llama-logs` | Instance and download logs (optional; mount to preserve across restarts) |

## ⚙️ Environment Variables

Only the ones you'll typically touch. The model limit, timeouts, GPU type and devices, default images and Strata options are set in the app (**Settings → Node & limits** and **Settings → Docker Images**); their old variables still apply until saved there, but are deprecated. See the [full reference on GitHub](https://github.com/nullata/llamaman/blob/main/docs/en/CONFIGURATION.md#environment-variables).

| Variable | Default | Description |
|---|---|---|
| `LLAMAMAN_NODE_NAME` | *(required)* | **Required.** Unique stable identity for this deployment - partition key for its stored state and its cluster identity. Pick once, keep it. |
| `HOST_MODELS_DIR` | *(same as `MODELS_DIR`)* | **Host-side** absolute path of the models volume. Must match the left side of `-v /host/path:/models`. |
| `HOST_LOGS_DIR` | *(same as `LOGS_DIR`)* | Same requirement as `HOST_MODELS_DIR`. |
| `LLAMAMAN_PROXY_PORT` | `42069` | Port for the Ollama-compatible proxy. |
| `DATABASE_URL` | *(unset)* | MariaDB/MySQL connection string (`mysql+pymysql://user:pass@host/db`). Unset = JSON files. Required for clustering. |
| `LLAMAMAN_DB_MIRROR` | *(unset)* | Force local DB mirror on (`1`) / off (`0`), overriding the per-node setting. Only meaningful with `DATABASE_URL`. |
| `CLUSTER_ENABLED` | `false` | Set truthy to join this node to a cluster. Requires `CLUSTER_SECRET` + shared `DATABASE_URL`. |
| `CLUSTER_SECRET` | *(unset)* | Shared bearer token for node-to-node calls (`X-Cluster-Secret`). Identical on every node. |
| `CLUSTER_ADVERTISE_URL` | *(unset)* | How peers reach this node's UI/API - hostname/IP routable from other hosts (e.g. `http://srv1:5000`). |

## 🧩 OpenWebUI Integration

Point OpenWebUI at the Ollama proxy (with an API key when `require_auth` is on, which it is by default):

```yaml
open-webui:
  environment:
    - OLLAMA_BASE_URL=http://llamaman:42069
    - OPENAI_API_BASE_URLS=http://llamaman:42069/v1
    - OPENAI_API_KEYS=llm-your-api-key-here
```

Models are listed by GGUF filename stem; set a per-model **Display Name** to have OpenWebUI show/accept a friendly name instead. In a cluster, live shared-queue group aliases on nodes that can receive traffic are advertised as selectable models too, so a client can send the alias and have it routed to the least-loaded awake member. Group context length is reported as the **min across those live members**, and any node answers `/api/show` / `/v1/models` for a group even when it has no local member of it - so OpenWebUI sees the truthful runtime ctx instead of falling back to its built-in default.

**Reranker for hybrid search:** launch a reranker GGUF (e.g. `bge-reranker-v2-m3`) with `--reranking` in Extra Args, then set OpenWebUI's external reranker URL to `http://llamaman:42069/v1/rerank` with the same API key. Requests are routed by `model` and auto-start the instance, like embeddings (`/rerank` and `/v1/reranking` work too).

## 💾 Persistent State

**JSON (default):** zero-config, stored in `/data`. Fine for single-node.

**MariaDB / MySQL:** set `DATABASE_URL`. Tables auto-created on first connect.

```sql
CREATE DATABASE llamaman CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
CREATE USER 'llamaman'@'%' IDENTIFIED BY 'yourpassword';
GRANT ALL PRIVILEGES ON llamaman.* TO 'llamaman'@'%';
```

MariaDB unlocks two optional features:

- **Local DB mirror** - write-through copy in `DATA_DIR/db_mirror/` keeps the node serving through a DB outage (inference, launches, presets, API keys, settings; only first-user `/setup` is blocked). Offline writes are journalled and replayed on reconnect. Off by default; needs a persistent `DATA_DIR` per node. **Hugging Face tokens land on local disk in plaintext** if mirroring is on.
- **Multi-node clustering** - multiple llamaMan deployments share the DB and act as one logical cluster: aggregated dashboard, cross-node launch/pull/download, shared-queue load balancing. Requires `CLUSTER_ENABLED=true`, the same `CLUSTER_SECRET` on every node, and a per-node `CLUSTER_ADVERTISE_URL` for cross-node actions (a node without one is view-only).

## 🛡️ Per-Instance Proxy

When **Idle Timeout**, **Max Concurrent**, or **Proxy Sampling Overrides** are on for an instance, llamaMan puts a proxy in front of that instance's port. It handles auth, concurrency gating, wake-on-request, and model-name validation - requests with a `"model"` field are checked against the loaded model's filename stem (prefix match accepted; mismatch → 404, no wake for sleeping instances).

## ♻️ Model Eviction

The model limit (**Settings → Node & limits**, default 1) caps concurrent **chat** models via the proxy. Instances with **Exclude from Max Models** on (launch form; auto-on for embedding and decision models) are not counted and never evicted; sleeping instances still count.

| Launcher | Evicts | Cannot evict |
|---|---|---|
| **Admin UI** | Ollama-managed first, then admin-launched | - |
| **Ollama API** | Ollama-managed (LRU) | Admin-launched (by default) |
| **OpenAI API** | Nothing (by default; 503 when full) | Everything (by default) |

Three toggles under **Settings → App Settings** relax these defaults ("Enforce cap for admin UI launches", "Allow Ollama API to evict admin-launched", "Allow OpenAI API to evict admin-launched").

## 📋 Requirements

- Docker with access to `/var/run/docker.sock`
- One of: [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html), a [ROCm-compatible setup](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/), Intel Arc with `/dev/dri` access, a Vulkan-capable GPU with `/dev/dri` access (opt-in: GPU type **Vulkan** in Settings), or CPU-only

## 🙏 Credits

This work would not be possible without [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) and [Strata](https://github.com/Niko1221/Strata).

## 🔗 Links

- **Source & full docs**: [github.com/nullata/llamaman](https://github.com/nullata/llamaman)
- **llama.cpp server flags**: [server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)

## 📄 License

[Elastic License 2.0](https://github.com/nullata/llamaman/blob/main/LICENSE). No hosting as a managed service; no removing license notices.
