# Speech to text (whisper.cpp)

*(any node, GPU or CPU)* [whisper.cpp](https://github.com/ggml-org/whisper.cpp) turns speech into text. llamaMan runs its `whisper-server` as a sibling container, one model per instance, the same way it runs llama.cpp, and serves it on the model API as OpenAI's transcription and translation endpoints. There is nothing to turn on: every node has the engine.

## Contents

- [Getting started](#getting-started) · [Images](#images) · [API](#api) · [Request log](#request-log) · [Limits and behaviour](#limits-and-behaviour)

## Getting started

**1. Get a model.** In the launcher, with no model picked, choose **whisper.cpp** under **Inference Engine** and click **Models**. The list holds whisper.cpp's own multilingual models from `ggerganov/whisper.cpp`, each at full size and quantized:

| Model | Full | q5 | q8_0 |
|---|---|---|---|
| tiny | 74 MB | 31 MB (q5_1) | 42 MB |
| base | 141 MB | 57 MB (q5_1) | 78 MB |
| small | 465 MB | 181 MB (q5_1) | 252 MB |
| medium | 1.4 GB | 514 MB (q5_0) | 785 MB |
| large-v3-turbo | 1.5 GB | 547 MB (q5_0) | 834 MB |

**Download** starts an ordinary download and opens the **Models** page, where it shows under **Downloads**. Once it finishes, the list says **downloaded**. Any other whisper.cpp model file (`ggml-*.bin`) works too: put it in the models directory, or download it under **Models → Download**. llamaMan tells a whisper model from other `.bin` files by its header. The library lists it with the engine **whisper.cpp** and **Speech to text**.

**2. Launch it.** Pick the model in the library. The engine is already whisper.cpp, and the form shows only what whisper-server uses:

| Setting | Default | Flag | Notes |
|---|---|---|---|
| **Language** | Auto-detect | `-l` | The spoken language, from the languages whisper.cpp knows. A request can send its own `language` |
| **Threads** | half the node's cores | `-t` | A whole number. Blank or `0` uses half the cores llamaMan may use |
| **CPU only** | off | `--no-gpu` | Runs the CPU image with no GPU attached. A node without a GPU always runs on the CPU |
| **Max Concurrent** | `1`, fixed | | whisper-server works on one request at a time. Other requests wait in llamaMan, up to **Max Queue Depth** |

The form also keeps the Docker image, GPU Devices, memory limit, idle timeout, queue sharing, auto-restart and **Exclude from Max Models**. It hides the llama.cpp fields (Context Size, GPU layers, sampling, Thinking, token limits, Anti-Loop, Image & PDF input, Extra Args), and the API refuses the llama.cpp-only fields for a whisper.cpp model.

**3. Send audio.** Use the name `/v1/models` lists for the model: the file name without `.bin`, e.g. `ggml-base`, or its **Display Name**. The first request starts the model, like a chat model.

```bash
curl http://localhost:42069/v1/audio/transcriptions \
  -H "Authorization: Bearer llm-your-api-key-here" \
  -F model=ggml-base -F file=@meeting.mp3
```

OpenAI's client works as it is:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:42069/v1", api_key="llm-your-api-key-here")
with open("meeting.mp3", "rb") as f:
    print(client.audio.transcriptions.create(model="ggml-base", file=f).text)
```

The instance card's link opens whisper-server's own upload page.

## Images

| Node | Image |
|---|---|
| NVIDIA | `ghcr.io/ggml-org/whisper.cpp:main-cuda` |
| AMD, or GPU type Vulkan | `ghcr.io/ggml-org/whisper.cpp:main-vulkan` (no ROCm image is published) |
| Intel Arc | `ghcr.io/ggml-org/whisper.cpp:main-intel` |
| No GPU, or **CPU only** | `ghcr.io/ggml-org/whisper.cpp:main` |

The node's GPU type picks the image (**Settings → Node & limits**). **Settings → Docker Images** has a whisper.cpp card with the node's two images, its GPU one and the CPU one, pulled or not, and any other image pulled for whisper.cpp. Pull, update and delete them there. They are not updated automatically. A launch pulls a missing image itself; the instance shows **starting** with an empty log until the pull ends.

The CUDA image can't start without a GPU, so **CPU only** always runs the CPU image, also when an instance restarts after the switch was changed. The launch form's image list follows the switch. Another image picked in the form, such as your own build, is kept as chosen.

Not yet verified on AMD or Intel hardware; please report what works.

## API

Both routes are on the model API (`:42069`), like the chat routes:

| Method | Endpoint | Answer |
|---|---|---|
| `POST` | `/v1/audio/transcriptions` | The speech as text, in the language spoken |
| `POST` | `/v1/audio/translations` | The speech as English text |

The body is `multipart/form-data`, as OpenAI's API takes it: `file` (the audio, in any format ffmpeg reads, such as mp3, wav, m4a, ogg, flac or webm) and `model`. The optional `language`, `prompt`, `temperature` and `response_format` go to whisper-server as sent.

`response_format` is one of `json` (the default, `{"text": "..."}`), `verbose_json` (with segments and timings), `text`, `srt` or `vtt`. The answer comes back in that format's content type.

Errors have the OpenAI shape ([Model errors on inference routes](API.md#model-errors-on-inference-routes)):

| Status | When |
|---|---|
| `400` | No `file`, an unknown `response_format`, or a file that isn't audio whisper.cpp can read |
| `413` | The upload is larger than **Largest audio upload**, also when it is sent without a `Content-Length` |
| `422` | The `model` is a text model; or a speech model was sent to a text route (chat, completions, embeddings, rerank, `/v1/messages`, Ollama's `/api/chat` and `/api/generate`) |

**Largest audio upload** is under **Settings → Node & limits**, for all nodes (default 25 MB). It is set in Settings only; there is no environment variable for it.

`/v1/models` lists speech models with the others. The Ollama API (`/api/tags`, `/api/ps`, `/api/show`) leaves them out, because Ollama clients only chat. In a cluster, a request for a model on another node goes there with the upload as it was sent.

## Request log

With request recording on, a transcription is recorded like a chat turn: the form fields, the audio's file name, size and `sha256`, and the transcript as the answer. The audio itself is never stored. It is never written to disk either: llamaMan reads the upload in memory, and whisper.cpp converts it in the instance's `/tmp`, an in-memory folder (`tmpfs`) that goes when the instance stops. Each recording is its own conversation, titled by its file name, and the same file sent again joins it.

The instance card counts transcriptions as requests. Its tokens per second and time to first token stay empty, since whisper.cpp reports no tokens.

## Limits and behaviour

- **One request at a time** per instance. For more at once, run the model on more nodes under one queue group ([Queue groups](CLUSTERING.md#queue-groups)).
- **No streaming.** The answer comes when the whole file is done.
- **Translation is into English only**, as in whisper itself.
- The model limit counts whisper.cpp instances like any other. **Exclude from Max Models** keeps a small one out of it.
- **Use the model API, not an instance's own port.** The port is whisper-server itself, and anyone who can reach it can call its `/load`, which replaces or breaks the loaded model. llamaMan never calls it.
