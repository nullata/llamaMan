# Troubleshooting

The full symptom → fix table. The [README](../../README.md#troubleshooting) keeps the nine most common first-run rows; everything else is here.

| Symptom | Fix |
|---|---|
| Instance stuck on **starting** | Check logs via the Logs button. Common: OOM, model path typo, corrupt GGUF, image not pulled |
| **starting** with an empty log right after a launch | The model's Docker image is still downloading; the log fills once the container starts. **Stop** cancels the launch |
| Embedding or rerank requests get 429 or 504 | The instance's **Max Concurrent** gates them like chat requests. Raise it or **Max Queue Depth**, or set it to `0` |
| _"Docker image not found"_ | Pull the matching image: `docker pull ghcr.io/ggml-org/llama.cpp:server-cuda` (or `server-rocm` / `server-sycl` / `server`) |
| _"Docker API error"_ on launch | Ensure `/var/run/docker.sock` is mounted (default in `docker-compose.yml`) |
| No GPU / CUDA error | Ensure NVIDIA Container Toolkit is installed and `docker run --gpus all` works on the host |
| No GPU / ROCm error | Ensure `/dev/kfd` and `/dev/dri` exist and your user is in `video`/`render` |
| No GPU / Intel Arc error | Ensure `/dev/dri` is accessible and your user is in `video`/`render` |
| Vulkan image fails with _"Unable to find group render"_ | Set the GPU type to **Vulkan** (**Settings -> Node & limits**) so llamaMan attaches the host render/video GIDs numerically (name-based group_add fails on images whose /etc/group doesn't ship a `render` entry) |
| GPU stats unavailable | NVIDIA: uncomment the `deploy.resources.reservations` block. AMD/Intel: ensure `/sys/class/drm:ro` is mounted. Intel Arc VRAM shows n/a: also pass `/dev/dri` to the llamaMan container as a device (`devices:`, not a volume), and add the `PERFMON` capability for A-series cards or kernels before 6.18 |
| Wrong GPU vendor detected | Set the GPU type in **Settings -> Node & limits** |
| Instance stuck on **starting** running bare-metal | The container is healthy but llamaman can't reach it. Set `LLAMAMAN_IN_DOCKER=false`/`true` explicitly if auto-detection is wrong for your runtime |
| whisper.cpp instance stops right after it starts, exit code 127 | The GPU image found no GPU (`libcuda.so.1` is missing without one). Turn on **CPU only** in the launch form, or fix the GPU setup. See [Speech to text](WHISPER.md#images) |
| `413` from `/v1/audio/transcriptions` | The file is larger than **Largest audio upload** (**Settings → Node & limits**, default 25 MB). Raise it, or send a shorter file |
| _"the file is not audio the model can read"_ (`400`) | ffmpeg in the whisper.cpp image can't read the upload. Send audio: mp3, wav, m4a, ogg, flac, webm |
| _"... is a speech-to-text model; send audio to /v1/audio/transcriptions"_ (`422`) | A whisper.cpp model was sent to a chat or other text route. Speech models take audio only |
| whisper.cpp models missing from an Ollama client's list | The Ollama API (`/api/tags`) leaves speech models out; `/v1/models` lists them. See [Speech to text](WHISPER.md#api) |
| Strata: _"Docker image 'strata:latest' not found"_ | Pull or build a Strata image in Settings → Docker Images (or `docker build -t strata .` in a clone of the Strata repo). See [Strata](STRATA.md) |
| Strata models not listed | Turn on **Strata engine** in **Settings -> Node & limits**; the node must be NVIDIA or AMD in ROCm mode (set the GPU type there if detection fails; Vulkan is refused). `GET /api/engines` shows the reason |
| The **Strata** engine option is greyed out | A model Strata can't run is selected in the library. Strata runs only its own model files (including Inkling-2-Mini's `.strata` and GGUF files), renamed copies of them and Qwen3.6-35B-A3B fine-tunes (see [Strata](STRATA.md#qwen36-35b-a3b-and-fine-tunes)). Click the selected model again to deselect it, then pick Strata and open its **Models** list to download one |
| Strata instance stuck on **starting** | Normal for minutes on a first start (download + pack). The card shows the stage; the log shows Strata's setup. "setup failed" means its setup stopped - read the log's `[X]` line |
| Strata card says _"this Strata image can't run ... yet: update it"_ | The image's engine doesn't have that model family. Pull or build a newer Strata image in Settings → Docker Images |
| Strata log: _"... is not the published file (SHA-256 ..."_ on a Coder model | Strata 0.2.17 re-pinned the Coder's IQ1_M shard 1. The old file still works but serves the old weights. To get the new build, delete the model's folder under `MODELS_DIR/strata/`, download it again in llamaMan and relaunch |
| Stats modal is empty | Enable **Settings → App Settings → Request recording** (see [Request Recording & Stats](CONFIGURATION.md#request-recording--stats)) |
| Launch fails with GPU/CDI error on a host without GPU passthrough | Set **GPU Layers** to `0` for CPU-only with no GPU device attached, or fix the GPU runtime |
| Port conflict | The form auto-suggests an unused port; adjust if needed |
| Model not showing in OpenWebUI | Ensure `OLLAMA_BASE_URL=http://llamaman:42069`. Check `/api/tags` returns models |
| OpenWebUI gets 401 | `require_auth` is on (default). Create an API key and set `OPENAI_API_KEYS` in OpenWebUI |
| OpenAI or Anthropic client gets 503 when models are full | Model limit reached and the OpenAI and Anthropic APIs can't evict by default. Raise the cap or enable the eviction toggles: [Model Eviction](MODELS.md#model-eviction) |
| Containers not cleaned up after stop | llamaMan removes containers on stop. Orphans after a crash: `docker ps --filter name=llamaman-`, or restart llamaMan (orphan adoption runs on startup) |
| Client (Hermes / OpenWebUI / etc.) reports the trained context window instead of the preset cap | Upgrade to 1.1.2+. `/api/ps` now includes `context_length` set to the runtime ctx the instance was launched with, and `/api/show`'s `model_info["<arch>.context_length"]` is overridden with the effective cap |
| Client asking about a queue-group name gets its own default ctx (e.g. 128k) instead of the real deployment ctx | `/api/show` and `/v1/models` now answer for a queue group on any clustered node — even one with no local member — using the peer's runtime ctx from shared state. Multi-member groups report the min across live members so the advertised value is safe for any dispatch target. See [Clustering](CLUSTERING.md) |
| Queue group request returns `group_full` or `group_unavailable` | No node could take it, and the message names each node and why. `group_full` can work on a retry. For the rest, check the named nodes: [When a group can't be served](CLUSTERING.md#when-a-group-cant-be-served) |
| Queue group name missing from `/api/tags` and `/v1/models` | Stopped members and members on offline or view-only nodes aren't listed. Check that the member is running, and check `CLUSTER_ADVERTISE_URL` on its node: [Queue groups](CLUSTERING.md#queue-groups) |
| Sleeping queue group member starts with no request reaching it | Expected when its group stays saturated: [Waking under load](CLUSTERING.md#waking-under-load). Set `eager_wake_enabled` to `false` on that node to turn it off |
| _"unknown engine 'X' (this node's version is too old)"_ on start, wake or restart | The model's settings name an engine this node's llamaMan doesn't have, saved by a node on a newer version. Update this node, or run the model on a node that has the engine |
