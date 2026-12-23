# Architecture, request flow & design decisions

How llamaMan works under the hood. The single-node picture is in the [README](../../README.md#architecture); this page adds the cluster view plus the deep detail.

## Contents

- [Cluster view](#cluster-view) · [How it works](#how-it-works) · [Ports and how clients connect](#ports-and-clients) · [Request Flow](#request-flow) · [Design Decisions & Trade-offs](#design-decisions--trade-offs)

## Cluster view

```mermaid
flowchart TB
  client([Client])
  subgraph A[Node A]
    lmA[llamaMan]
    a1[qwen2.5-14b]
    a2[gpt-oss-20b]
  end
  subgraph B[Node B]
    lmB[llamaMan]
    b1[qwen2.5-14b]
    b2[deepseek-v3]
  end
  db[(Shared MariaDB<br/>presets · instance state · heartbeats)]
  client -->|prompt| lmA
  lmA ==>|forward when peer is less loaded| lmB
  lmA --> a1
  lmA --> a2
  lmB --> b1
  lmB --> b2
  lmA -.- db
  lmB -.- db
  classDef core fill:#4f46e5,stroke:#312e81,color:#fff
  classDef worker fill:#0d9488,stroke:#134e4a,color:#fff
  classDef ext fill:#64748b,stroke:#334155,color:#fff
  class lmA,lmB core
  class a1,a2,b1,b2 worker
  class client,db ext
```

## How it works

**Containerized vs bare-metal.** llamaMan runs in Docker by default (`llamaman-net`, reaching siblings by container name) or bare-metal on the host (reaches spawned containers via `localhost` on their published ports). Mode is auto-detected; force with `LLAMAMAN_IN_DOCKER`.

**Heterogeneous clusters.** Every node has its own hardware (GPU count/vendor/VRAM), its own model files on disk, its own llama.cpp image, and its own hardware-scoped preset overrides. The shared DB carries presets, users, API keys, per-node instance state, and cluster heartbeats - not the model files. See [Clustering](CLUSTERING.md).

**Queue-aware dispatch + cross-node work stealing.** When two nodes serve the same model (or the same `share_queue_group` alias), an inbound request for that name gets routed to the awake member with the fewest in-flight requests. Healthy members come first, then ones still loading, and sleeping members only after everything awake, fallbacks included. If the picked node is saturated its `RequestGate` still tries to hand the request off to a peer with a free slot on a healthy member instead of queueing. When a group stays saturated, one sleeping member wakes ahead of need; see [Waking under load](CLUSTERING.md#waking-under-load). Stopped members are never started to balance load.

**Model loading + LRU eviction.** The `:42069` compat proxy auto-launches models on demand. Once the model limit is hit, the least-recently-used non-admin instance is stopped to make room. Sleeping instances still count against the slot; idle timeout is a separate axis. Full rules: [Model Eviction](MODELS.md#model-eviction).

**Resilient storage.** MariaDB is on the critical path of every request (auth reads settings and keys per call). A local JSON mirror in `DATA_DIR/db_mirror/` write-throughs each node-scoped update; when the breaker opens, reads fall back to the mirror and writes are journalled + replayed on reconnect. Off by default, one setting to turn on: [Surviving a database outage](CONFIGURATION.md#surviving-a-database-outage-local-mirror).

**Multimodal.** Vision models load their `--mmproj` projector alongside the main GGUF. OpenAI `image_url` / `file` and Ollama `images[]` both work. PDFs are rasterized page-by-page, or fast-pathed as extracted text when the PDF is born-digital. Details: [Image & PDF Input](LAUNCH-SETTINGS.md#image--pdf-input).

**Failure behavior.** A dead container is detected by the poller and marked, and the instance's slot is freed on the next tick. A killed llamaman process, on restart, re-adopts labelled containers that are still up (their gate, sidecar proxy, and log-tail relay are all rebuilt), so no `--restart=always` gymnastics needed. A peer node that misses its heartbeat window drops out of dispatch until it comes back.

**Update llama.cpp without rebuilding llamaman:** pull a newer `server-*` image from the UI (Settings → Docker Images, see [Docker Image Management](MODELS.md#docker-image-management)), or hit the pull endpoint. New instances launch on the new image; existing ones keep running until you restart them.

<a id="ports-and-clients"></a>
## Ports and how clients connect

Each running model has its own port, taken from a pool (`PORT_RANGE_START`–`PORT_RANGE_END`, default 8000–8020). One port serves one model at a time.

### Use the model API

The recommended way to connect is llamaMan's model API: Ollama, OpenAI and Anthropic compatible, on `:42069` (`LLAMAMAN_PROXY_PORT`) and on the UI port `:5000`. A client sends a model name, and llamaMan starts or wakes the model, enforces the model limit, queues requests and routes them across nodes. A model's own port does none of this.

A model can be requested by any of the names the API lists in `/api/tags` and `/v1/models`:

| Name | Where it comes from | What a request does |
|---|---|---|
| File name | The GGUF file, e.g. `Qwen2.5-14B-Instruct-Q4_K_M` | Runs that model on this node |
| **Display Name** | Set in the launch form. Replaces the file name in the list. | Same as the file name |
| **Queue group name** | Queue sharing on, with a group name set in the launch form | Goes to the least busy member of the group, on any node. Each member is still listed under its own name on its node, and that name reaches that one deployment only. |
| `name@node` | **Settings → Cluster → Advertise hosted node tag** | Runs the model on that node only |
| Another node's model | **Settings → Cluster → Advertise remote node models** | Goes to the node that has it |

### A model's own port

You can connect to a model's port directly. llamaMan doesn't manage those connections: no model limit, no queue across nodes, no wake on a stopped instance. The port also isn't fixed:

| Instance | Its port |
|---|---|
| Running or starting | Held by the instance |
| Asleep | Kept, so the instance wakes on the same port |
| Stopped | Returned to the pool for other instances |
| Started again after a stop | Takes a port from the pool: its old one if still free, otherwise another |

### Model limit

**Settings → Node & limits → Max models loaded at once** (default 1, set per node; formerly the `LLAMAMAN_MAX_MODELS` env var) caps how many models run on a node at once.

| Case | Counts against the limit |
|---|---|
| New launch | Yes |
| Stopped instance started again | Yes, like a new launch: an idle model is evicted to make room, or the start is refused. The rules are in [Model Eviction](MODELS.md#model-eviction). |
| Sleeping instance woken | No new slot. It already counts while asleep. |
| Model with **Exclude from Max Models** on (launch form) | Never counted, never evicted |

## Request Flow

A concrete OpenAI-compatible chat request against a two-node cluster:

1. Client `POST /v1/chat/completions` to `nodeA:42069` with model `qwen2.5-14b`.
2. `nodeA` looks up the target: it's a live model on this node **and** on `nodeB`. Both belong to the same effective queue group.
3. Dispatcher polls each candidate's live load (a short-lived cached probe + short-window inflight counter), and ranks awake members ahead of sleeping ones. A peer that doesn't answer the probe stays a candidate from its snapshot, but ranks last. `nodeB` is less loaded → the request is forwarded to `nodeB`'s advertise URL (its `:5000` UI/API port) on the same path.
4. `nodeB` claims a gate slot (429 if the queue is full and no peer has room). If sampling overrides are on, they're injected. If a per-instance sidecar exists (idle / max-concurrent / proxy-sampling), the request lands on the sidecar first, which wakes the container if it's sleeping.
5. Sidecar forwards to `llama-server` on its internal port. Stream flows back through the sidecar → `nodeB` → `nodeA` → client.
6. On stream end: the request-log worker records TTFT / throughput / final token count; the gate slot is released; the LRU timestamp is bumped so this instance won't get evicted next.

If `nodeB` had gone offline between the heartbeat and this call, the dispatcher would have detected the connection error and re-picked the next candidate (locally in this case). The same happens if `nodeB`'s queue is full, or if it can't serve the request because its member is stopping or stopped, or its wake failed. If no node can take the request, the client gets a `429` or `503` naming each node and why.

## Design Decisions & Trade-offs

- **One gunicorn worker, `gthread`, `preload_app=False`.** Live state (instances, gates, downloads, idle proxies) is in-memory Python dicts; multi-worker would fragment it. Concurrency comes from threads (`threads=32` - sized for cluster-forwarded generations holding a thread for their whole duration). Trade-off: no horizontal scale within one host; scale by adding cluster nodes instead.
- **`LLAMAMAN_NODE_NAME` is mandatory.** It's the storage partition key. Changing it after first boot orphans that node's rows. Trade-off: one extra env var required for even single-node installs, but a shared DB stays sane across a cluster and legacy rows are auto-adopted on first boot.
- **Entry node holds the connection.** A forwarded request keeps a thread on both the entry node and the target for the whole generation - no client-side dispatch, so any OpenAI/Ollama client works unchanged. Trade-off: the entry node's thread pool caps concurrent cross-node inference.
- **Sentinel forwarding.** llama.cpp values like `-2 = all` for `--n-gpu-layers` or `-1 = --cpu-moe` are passed through verbatim rather than being translated on our side. Trade-off: fragile against upstream changing what those sentinels mean, but zero translation drift and every llama-server release lands the same day.
- **In-memory state, DB is the mirror.** Runtime truth is the module-level dicts under a lock; the DB is a durable mirror. Trade-off: a crash between save points loses seconds, not requests - every state-changing call snapshots to the backend before returning.
- **`ResilientBackend` is off by default.** With a shared MariaDB, one setting turns on a local JSON mirror + write journal so a DB outage doesn't 500 every request or fail startup. Off by default so single-DB deployments keep the simpler code path. Trade-off: mirror mode reconciles wholesale for node-scoped rows on reconnect, so it doesn't fit a cluster where two nodes concurrently mutate the same partitioned data (they don't, by design).
