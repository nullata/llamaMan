# 语音转文字 (whisper.cpp)

> **注意：** 本文为译文，可能落后于[英文版](../en/WHISPER.md)；以英文版为准。

*(任意节点，GPU 或 CPU)* [whisper.cpp](https://github.com/ggml-org/whisper.cpp) 把语音转成文字。llamaMan 把它的 `whisper-server` 作为同级容器运行，每个实例一个模型，与运行 llama.cpp 的方式相同，并在模型 API 上以 OpenAI 的转写和翻译端点提供服务。无需开启任何设置：每个节点都有这个引擎。

<a id="contents"></a>
## 目录

- [快速开始](#getting-started) · [镜像](#images) · [API](#api) · [请求日志](#request-log) · [限制与行为](#limits-and-behaviour)

<a id="getting-started"></a>
## 快速开始

**1. 获取模型。** 在启动器中，不选择任何模型，在 **Inference Engine** 中选择 **whisper.cpp**，然后点击 **Models**。列表列出 whisper.cpp 自己的多语言模型，来自 `ggerganov/whisper.cpp`，每个都有完整版和量化版：

| 模型 | 完整 | q5 | q8_0 |
|---|---|---|---|
| tiny | 74 MB | 31 MB (q5_1) | 42 MB |
| base | 141 MB | 57 MB (q5_1) | 78 MB |
| small | 465 MB | 181 MB (q5_1) | 252 MB |
| medium | 1.4 GB | 514 MB (q5_0) | 785 MB |
| large-v3-turbo | 1.5 GB | 547 MB (q5_0) | 834 MB |

**Download** 会开始一次普通下载并打开 **Models** 页面，下载显示在 **Downloads** 中。完成后，列表显示 **downloaded**。其他 whisper.cpp 模型文件 (`ggml-*.bin`) 也可以使用：放进模型目录，或在 **Models → Download** 中下载。llamaMan 通过文件头区分 whisper 模型和其他 `.bin` 文件。模型库中它显示为引擎 **whisper.cpp**、**Speech to text**。

**2. 启动。** 在模型库中选择该模型。引擎已经是 whisper.cpp，表单只显示 whisper-server 用到的设置：

| 设置 | 默认值 | 参数 | 说明 |
|---|---|---|---|
| **Language** | Auto-detect | `-l` | 所说的语言，从 whisper.cpp 支持的语言中选择。请求也可以发送自己的 `language` |
| **Threads** | 节点核心数的一半 | `-t` | 整数。留空或 `0` 表示使用 llamaMan 可用核心数的一半 |
| **CPU only** | 关 | `--no-gpu` | 运行 CPU 镜像，不挂载 GPU。没有 GPU 的节点始终在 CPU 上运行 |
| **Max Concurrent** | `1`，固定 | | whisper-server 一次只处理一个请求。其他请求在 llamaMan 中排队，最多 **Max Queue Depth** 个 |

表单还保留 Docker 镜像、GPU Devices、内存上限、idle timeout、共享队列、自动重启和 **Exclude from Max Models**。它隐藏 llama.cpp 的字段（Context Size、GPU 层数、采样、Thinking、token 上限、Anti-Loop、图像与 PDF 输入、Extra Args），API 也会拒绝 whisper.cpp 模型的 llama.cpp 专用字段。

**3. 发送音频。** 模型名使用 `/v1/models` 列出的名称：去掉 `.bin` 的文件名，例如 `ggml-base`，或它的 **Display Name**。第一个请求会启动模型，与聊天模型一样。

```bash
curl http://localhost:42069/v1/audio/transcriptions \
  -H "Authorization: Bearer llm-your-api-key-here" \
  -F model=ggml-base -F file=@meeting.mp3
```

OpenAI 的客户端可以直接使用：

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:42069/v1", api_key="llm-your-api-key-here")
with open("meeting.mp3", "rb") as f:
    print(client.audio.transcriptions.create(model="ggml-base", file=f).text)
```

实例卡片上的链接会打开 whisper-server 自带的上传页面。

<a id="images"></a>
## 镜像

| 节点 | 镜像 |
|---|---|
| NVIDIA | `ghcr.io/ggml-org/whisper.cpp:main-cuda` |
| AMD，或 GPU 类型为 Vulkan | `ghcr.io/ggml-org/whisper.cpp:main-vulkan`（没有发布 ROCm 镜像） |
| Intel Arc | `ghcr.io/ggml-org/whisper.cpp:main-intel` |
| 没有 GPU，或 **CPU only** | `ghcr.io/ggml-org/whisper.cpp:main` |

镜像由节点的 GPU 类型决定（**Settings → Node & limits**）。**Settings → Docker Images** 中有一张 whisper.cpp 卡片，列出节点的两个镜像（对应其 GPU 的镜像和 CPU 镜像），无论是否已拉取，以及为 whisper.cpp 拉取的其他镜像。在那里拉取、更新和删除它们。它们不会自动更新。启动时会自动拉取缺少的镜像；拉取完成之前，实例显示 **starting**，日志为空。

CUDA 镜像没有 GPU 就无法启动，所以 **CPU only** 始终运行 CPU 镜像，包括切换开关之后实例重启的情况。启动表单的镜像列表会跟随开关变化。在表单中选择的其他镜像（例如你自己构建的镜像）会按所选保留。

尚未在 AMD 或 Intel 硬件上验证；欢迎反馈可用的情况。

<a id="api"></a>
## API

两个路由都在模型 API（`:42069`）上，与聊天路由相同：

| 方法 | 端点 | 返回 |
|---|---|---|
| `POST` | `/v1/audio/transcriptions` | 语音转成文字，使用所说的语言 |
| `POST` | `/v1/audio/translations` | 语音转成英文文字 |

请求体为 `multipart/form-data`，与 OpenAI 的 API 相同：`file`（音频，ffmpeg 能读取的任何格式，例如 mp3、wav、m4a、ogg、flac 或 webm）和 `model`。可选的 `language`、`prompt`、`temperature` 和 `response_format` 按原样传给 whisper-server。

`response_format` 可以是 `json`（默认，`{"text": "..."}`）、`verbose_json`（带分段和时间）、`text`、`srt` 或 `vtt`。返回内容使用该格式的 content type。

错误采用 OpenAI 的格式（[推理路由上的模型错误](API.md#model-errors-on-inference-routes)）：

| 状态码 | 情况 |
|---|---|
| `400` | 没有 `file`、未知的 `response_format`，或文件不是 whisper.cpp 能读取的音频 |
| `413` | 上传大于 **Largest audio upload**，没有 `Content-Length` 时也一样 |
| `422` | `model` 是文本模型；或语音模型被发送到文本路由（chat、completions、embeddings、rerank、`/v1/messages`、Ollama 的 `/api/chat` 和 `/api/generate`） |

**Largest audio upload** 位于 **Settings → Node & limits**，作用于所有节点（默认 25 MB）。它只能在 Settings 中设置，没有对应的环境变量。

`/v1/models` 会把语音模型和其他模型一起列出。Ollama API（`/api/tags`、`/api/ps`、`/api/show`）不列出它们，因为 Ollama 客户端只用于聊天。在集群中，发往其他节点上模型的请求会带着原样的上传内容转发到那个节点。

<a id="request-log"></a>
## 请求日志

开启请求记录后，一次转写会像一轮聊天那样被记录：表单字段、音频的文件名、大小和 `sha256`，以及作为回答的转写结果。音频本身永远不会被保存。它也永远不会写入磁盘：llamaMan 在内存中读取上传的文件，whisper.cpp 在实例的 `/tmp` 中转换它；`/tmp` 是内存中的文件夹（`tmpfs`），实例停止时随之消失。每段录音是一个单独的会话，以文件名为标题；再次发送同一个文件会加入该会话。

实例卡片把转写计为请求。由于 whisper.cpp 不报告 token，每秒 token 数和首 token 时间保持为空。

<a id="limits-and-behaviour"></a>
## 限制与行为

- 每个实例**一次一个请求**。如需同时处理更多请求，请在一个队列组中把模型运行在多个节点上（[队列组](CLUSTERING.md#queue-groups)）。
- **不支持流式输出。** 整个文件处理完后才返回结果。
- 与 Whisper 本身一样，**翻译只能译成英文**。
- 模型上限对 whisper.cpp 实例的计数与其他实例相同。**Exclude from Max Models** 可以让小模型不占上限。
- **请使用模型 API，而不是实例自己的端口。** 那个端口就是 whisper-server 本身，任何能访问它的人都可以调用它的 `/load`，这会替换或破坏已加载的模型。llamaMan 从不调用它。
