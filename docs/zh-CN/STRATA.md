# Strata 引擎

> **注意：** 本文为译文，可能落后于[英文版](../en/STRATA.md)；以英文版为准。

*(可选功能，NVIDIA 或 AMD)* [Strata](https://github.com/Niko1221/Strata) 能够在消费级 NVIDIA 或 AMD (ROCm) GPU 配合系统 RAM 上运行 Qwen3.8-Flash-Next 混合专家（MoE）系列（及其 Coder、Swift 1.5 和 Unsloth 变体）、Qwen3.6-35B-A3B 以及 Inkling-2-Mini。llamaMan 支持启动、监控、proxy 转发、休眠/唤醒以及停止 Strata 实例，与 llama.cpp 实例并存运行。llama.cpp 的运行机制不受任何影响：引擎抽象层（`core/engines/`）保证了 llama.cpp 的启动逻辑逐字节一致（已通过快照测试）。

## 目录

- [快速入门](#快速入门) · [Qwen3.6-35B-A3B 与微调模型](#qwen36-35b-a3b-and-fine-tunes) · [Inkling-2-Mini](#inkling-2-mini) · [Qwen4-35B-A3B](#qwen4-35b-a3b) · [Hy4-Flash 和 Ling-3.2-Air](#hy4-flash-and-ling-32-air) · [Muse-Glimmer 1.5 30B](#muse-glimmer-15-30b) · [NemoChonk-Nano-95B-A7B](#nemochonk-nano-95b-a7b) · [DeepSeek-V4.1-Flash-1214](#deepseek-v41-flash-1214) · [限制与运行机制](#限制与运行机制) · [设计说明与验证](#设计说明与验证)

## 快速入门

**1. 获取镜像。** AMD 请参见下文的 [AMD (ROCm)](#amd-rocm)。NVIDIA 的情况下（宿主机需要 NVIDIA 驱动 **580+**，即 CUDA 13，以及 NVIDIA Container Toolkit）。在启用 Strata（步骤 2）后，可以在 **Settings → Docker Images** 中按名称拉取你信任的镜像（拉取行中选择引擎 *Strata*），或者使用 **Pull repo & build latest**，该操作会将仓库下载到 `STRATA_SRC_DIR` 中并通过 Docker socket 针对当前节点的 GPU 架构代数（从驱动读取；若读取失败则包含所有受支持的架构）构建 **Built image name**，亦可手动构建：

```bash
git clone https://github.com/Niko1221/Strata && cd Strata
docker build -t strata .                                        # all supported GPU generations
docker build -t strata --build-arg CUDA_ARCHITECTURES=89 .      # RTX 40 only (faster build)
```

### AMD (ROCm)

上游为每个 GPU 系列发布一个 ROCm 镜像。在 **Settings → Docker Images**（引擎 *Strata*）中拉取适合你显卡的镜像，或将其设为 **Default Strata image**：

| 显卡 | 镜像 |
|---|---|
| RX 9000 系列、Radeon AI PRO R9700 (RDNA 4) | `ghcr.io/niko1221/strata:latest-rocm-gfx120x` |
| RX 7000 系列 (RDNA 3) | `ghcr.io/niko1221/strata:latest-rocm-gfx110x` |
| Ryzen AI Max "Strix Halo" (Radeon 8060S) | `ghcr.io/niko1221/strata:latest-rocm-gfx1151` |

- 节点必须以 ROCm 模式运行：通过 AMD 显卡自动检测，或设置 **GPU type** `rocm` (Settings → Node & limits)。设置 **GPU type** `vulkan` 时 Strata 会被拒绝，因为 Vulkan 模式不会传入 `/dev/kfd`。当 AMD 显卡旁边还有 Intel 核显时，也请设置 **GPU type** `rocm`。
- AMD 节点上会隐藏 *Pull repo & build latest*：仓库的 Dockerfile 只构建 CUDA 引擎。
- 一个镜像只包含一个 GPU 系列，因此装有两个系列显卡的节点（例如 RX 7900 XTX + RX 9070）需要将 **GPU Devices** 固定到其中一个系列。
- RX 6000 (RDNA 2) 和 780M 没有已发布的镜像，暂不支持。
- 尚未在 AMD 硬件上验证；欢迎反馈哪些可以正常工作。

**2. 启用**（在 llamaMan 节点上）：在 **Settings → Node & limits** 中开启 **Strata engine**。之后 Settings → Docker Images 会显示 Strata 卡片：已拉取的 Strata 镜像、构建的镜像（已下载和已构建的提交、构建按钮）及其自动更新。只要节点上有其中之一，启动表单就会提供 Strata。

**3. 启动实例。** 模型库按“系列 × 尺寸”增加对应的虚拟条目：`strata/qwen-Q2_0`、`strata/qwen-IQ2_XS`、`strata/qwen-IQ3_XXS`、`strata/qwen-IQ3_S`、`strata/swift-IQ2_XS`、`strata/swift-IQ3_XXS`、`strata/coder-IQ1_M`、`strata/unsloth-UD-Q4_K_XL` *(实验性)*、`strata/unsloth-UD-IQ4_XS`、`strata/qwen36-UD-Q4_K_XL`、`strata/qwen36-UD-Q6_K_XL`、`strata/qwen36-Q8_0`。每个条目都是独立的实例和容器，因此切换模型的逻辑与 llama.cpp 相同：启动或唤醒另一个实例，并遵循常规的[逐出](MODELS.md#model-eviction)规则（一个 Strata 实例就是一个 chat 模型）。这些条目也会出现在 `/api/tags` 和 `/v1/models` 中，请求可以使用其 id（`strata/qwen-IQ2_XS`，不区分大小写，忽略 `:tag`）或 Strata 自身对外服务的名称（`qwen3.8-flash-next-iq2_xs`）。

启动表单会隐藏仅适用于 llama.cpp 的字段（GPU 层数、MoE、线程、并发 slot、KV 类型、flash attention、投机解码、mmproj、DRY、额外参数），并显示 **Image Input**（no / GPU / CPU）、**KV Cache**（Strata 默认 int8、`int8`、`q4_0`、`k8v4`）以及 **Low-RAM Mode**（auto / on / off）。API 会拒绝为 Strata 模型设置仅适用于 llama.cpp 的字段。

**Inference Engine** 下拉菜单仅在以下情况下提供 Strata：所选文件可由 Strata 运行（其自身的模型文件或 Qwen3.6-35B-A3B 微调模型，在模型库中带有 *Strata* 标记），且节点能运行 Strata 并已有其镜像。未选择模型时可自由选择 Strata，旁边的 **Models** 按钮会打开模型目录，可直接下载。当选中了 Strata 无法运行的模型时，Strata 选项呈灰色 —— 再次点击该模型即可取消选择（启动表单回到未选模型的状态），该选项随即可用。Inkling-2-Mini 的 `.strata` 文件也会显示在模型库中，且只能由 Strata 运行：选中后会自动选择 Strata，llama.cpp 呈灰色。

**首次启动。** 对于 Flash-Next 系列，Strata 会下载约 58-111 GB 数据，准备其“pack”并在服务端口打开前拉取其 MTP 层（[Qwen3.6-35B-A3B](#qwen36-35b-a3b-and-fine-tunes) 更小，且不需要 MTP 层）；后续启动则直接进入加载流程（1-3 分钟）。实例卡片会显示从容器日志解析出的状态：*setting up → downloading (with %) → preparing pack → loading*，点击 Logs 按钮可流式查看日志。下载有两种方式：

- **让 Strata 自动下载** 到其 `/data` 卷中（默认）。
- **通过 llamaMan 预下载**（Strata 区域中的按钮，或调用 `POST /api/engines/strata/download`）：在 Downloads 标签页中生成一个普通任务（支持进度显示、暂停/继续、重试、HF token、限速），从 Strata 固定的 Hugging Face revision 将分片下载到 `MODELS_DIR/strata/<tag>/`。下载完成后，这些分片会被 bind-mount 挂载到容器中，Strata 的 setup 会直接使用它们而无需重复下载。在该下载仍在运行期间，启动请求会被拒绝。首次启动时，MTP 层（约 5 GB）和 pack 仍由 Strata 自行准备。

<a id="qwen36-35b-a3b-and-fine-tunes"></a>
## Qwen3.6-35B-A3B 与微调模型

Qwen3.6-35B-A3B 在 Strata 中有独立的引擎路径，是单个 GGUF 文件，没有 pack 或单独的 MTP 层。

| 尺寸 | 下载 | RAM |
|---|---|---|
| `UD-Q4_K_XL` | 22.9 GB | 32 GB |
| `UD-Q6_K_XL` | 32.6 GB | 44 GB |
| `Q8_0` | 37.8 GB | 52 GB |

**微调模型可以运行。** 模型库中的任何单个 GGUF，只要名称以上述尺寸之一结尾，并且名称包含 `35B-A3B` 或文件架构为 `qwen35moe`，就能在 Strata 上运行。llamaMan 会以发布名称挂载它，Strata 会对不同的构建发出警告，但不会拒绝。客户端通过 `strata/qwen36-<size>`、`qwen3.6-35b-a3b-<size>` 或队列分组名称来访问它，而不是微调模型自身的名称。

- **同时请求数。** 启动表单的 **Requests at Once** 字段（`strata_parallel`，1 到 8，默认 1）设置同时运行的请求数，Max Concurrent 随之变化。在 32K context 下，每增加一个槽位会从 experts 占用约 1.5 GB 显存；在混合模式的 12 或 16 GB 显卡上，槽位越多，每个请求越慢。更改它不需要重新 setup。
- **Context** 上限为 262144 个 token，即模型的训练长度。
- **图像暂时关闭。** 其图像编码器尚未下载或挂载。
- **单 GPU。** 在此路径上 Strata 仅使用第一个 GPU。KV Cache、Low-RAM Mode 和 Layer Split 不适用并会隐藏。
- **切换文件会重新 setup。** 相同尺寸的两个文件在卷上共享一个模型 id、一个运行配置和一个 tokenizer。启动不同的文件会运行 setup 并重建 tokenizer，且它们不能在同一节点上并行运行。
- **旧镜像。** 如果镜像的引擎没有此系列，setup 会停止，实例卡片会提示更新镜像。

## Inkling-2-Mini

Strata 使用自己的引擎（镜像中 `shapes/inkling2` 下的 `strata-inkling`）运行 Thinking Machines 的 Inkling-2-Mini（26.4B-A3.4B）。每个尺寸是一个文件，与 Qwen3.6-35B-A3B 一样以其发布名称挂载。llamaMan 列出镜像的 `setup.py` 所列出的尺寸（`INKLING_FAMILIES`）：

| 尺寸 | 来源 | 下载量 |
|---|---|---|
| `SQ-20`, `SQ-15`, `SQ-10` | Strata 自己的 `.strata` 构建（`strata-engine/Inkling-2-Mini-Strata`），内置 DSpark drafter | 10.5-19.3 GB |
| `UD-Q8_K_XL` ... `UD-IQ1_S` | Unsloth 的 GGUF（`unsloth/Inkling-2-Mini-GGUF`，位于 Strata 固定的提交） | 7.8-22.9 GB |

从 **Models** 目录下载一个尺寸，然后从模型库启动。`.strata` 文件在模型库中带有 *STRATA* 标记，且只能在 Strata 上运行。客户端以 `strata/inkling-2-mini-<size>` 或 `inkling-2-mini-<size>` 访问。

- **同时请求数：** 1 到 64。setup 会按该槽位数预留空间来放置 experts，因此修改它会重新运行 setup。
- **Context：** 最多 1M tokens（setup 菜单：8K-256K）。
- **图像：** 首次开启图像时，setup 会将 0.64 GB 的读取器 `Inkling-2-Mini-Vision.strata` 下载到数据卷。Unsloth 的 `mmproj` 文件是 llama.cpp 的 projector，Strata 的引擎无法读取。
- **GGUF 尺寸不启用 drafting。** llamaMan 只下载模型文件，而 setup 只有在旁边有 DSpark drafter 文件时才会进行 drafting。`.strata` 构建在文件内自带 drafter。
- KV Cache、Low-RAM Mode、Layer Split 和 Skip Rarely Used Experts 不适用，已隐藏。

## Qwen4-35B-A3B

Strata 在独立引擎（`strata-q4-lite`，Strata 0.2.26 及以上）上运行 Qwen 的 Qwen4-35B-A3B。llamaMan 列出镜像的 `setup.py` 所列的构建（`QWEN4_FAMILIES`）：

| 构建 | 适用 | 下载 | 内存 |
|---|---|---|---|
| `Compact` | 12-16 GB 显卡 | 23.5 GB | 24 GB |
| `Balanced` | 24 GB 显卡 | 34.7 GB | 35 GB |
| `Ultra` | 32 GB 及以上显卡 | 40.1 GB | 40 GB |

每个构建是一个 `.strata` 文件，setup 还会读取它旁边的文件：PLE 表（`Qwen4-35B-A3B-PLE-Q4.gguf`，11.5 GB）、MTP sidecar、Loop 文件和分词器。从 **Models** 目录下载一个构建，会以一次下载把它们全部取到 `MODELS_DIR/strata/qwen4-35b-a3b-<build>/`（上面的大小已包含它们），llamaMan 会挂载该文件夹。PLE 表不会出现在模型库中。文件夹中缺少其中任何一个的构建文件在启动时会被拒绝。客户端通过 `strata/qwen4-35b-a3b-<build>` 或 `qwen4-35b-a3b-<build>` 访问它。

- **KV Cache**（`strata_kv`）：int8（默认）、k8v4（约小 23%）或 q4_0（约小 45%）。较小的格式也会缩小 Conversation Cache 中的每个对话，但回答的精确度略低。
- **Drafting**（`strata_mtp`）：auto（由引擎根据显卡决定）、on 或 off。
- **Loop**（`strata_loop`）：默认关闭。模型对每个词处理两次：更慢，但回答更好且思考少得多。Loop 开启时 MTP 关闭。
- 修改这三项中的任何一项都会重新运行 setup。每一项还有表单默认的 **Image default**：llamaMan 不传任何参数，由镜像的 setup 决定（即这里所写的默认值）。
- **Thinking**（`thinking_override`，llamaMan 适用于所有模型的设置）提供该模型自己的级别：off / low / high / x-high。更改从下一个请求起生效，无需 setup。旧版本保存的 Thinking Effort（`strata_effort`）会保留为 Thinking 级别。
- **一次处理一个请求。** **上下文：**最多 512K token。
- **图像已关闭。**引擎目前还不能用 `.strata` 构建读取图像。
- **Unsloth 的 GGUF 构建**（`UD-Q4_K_XL` 36.2 GB、`UD-IQ4_XS` 32.0 GB、`UD-IQ3_XXS` 28.7 GB，均含两个分片）可从目录下载，或从模型库直接启动。首次启动时 setup 会为引擎准备它们，向 `MODELS_DIR/strata/qwen4-35b-a3b-<build>/` 写入约 20-27 GB（trunk 视图、pack，以及从 Qwen 仓库获取的 MTP 草稿层），之后的启动会复用。你自己的文件只会被校验，不会被修改。上下文最多 1M token；不支持 Loop（其文件不在 Unsloth 的仓库中）。
- **来自其他仓库的构建**（23 个，23.1 到 60.0 GB）：ISTA-DASLab 的 GSQ-RCO 文件（`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`）、`SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF` 和 `Abiray/Qwen4-35B-A3B-GSQ-RCO-Uncensored-abliterated-GGUF` 的 abliterated 版、ukisai 的 Swift 版（`ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF`）以及 AtomicChat 的 Uncensored 版（`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`）。下载时，构建的第一个文件从它自己的仓库、在 Strata 固定的提交上获取，词表则从 Unsloth 的仓库获取。词表以 `<file>-00002-of-00002.gguf` 的名字保存在第一个文件旁边，所以模型库里显示为一个模型；llamaMan 再以词表本来的名字把它挂载给 setup。每个构建各自保留一份词表（11.5 到 21.8 GB）。setup 像准备 Unsloth 的构建一样准备它们。
- **暂未列出：**Q8_0 PLE 表。llamaMan 日志会列出镜像中有但 llamaMan 尚不支持的系列。
- Low-RAM Mode、Layer Split 和 Skip Rarely Used Experts 不适用，已隐藏。

<a id="hy4-flash-and-ling-32-air"></a>
## Hy4-Flash 和 Ling-3.2-Air

Strata 在各自的引擎上运行腾讯的 Hy4.1-Flash 和 inclusionAI 的 Ling-3.2-Air（104B-A7.4B）。llamaMan 列出镜像 `setup.py` 列出的构建（`HY4_FAMILIES`、`LING32_FAMILIES`）：

| 模型 | 构建 | 下载 |
|---|---|---|
| Hy4.1-Flash | `GSQ-RCO-IQ2_XXS` ... `GSQ-RCO-Q3_K_S` | 172.8 到 197.1 GB |
| Hy4.1-Flash | `IQ2_CH`, `IQ2_AH`, `Q4_K_M` | 127.8 到 170.0 GB |
| Hy4.1-Flash | `IQ2_M`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS` | 93.6 到 124.3 GB |
| Ling-3.2-Air | `SQ-96` | 88.7 GB |

每个系列把构建放在同一个文件夹（`MODELS_DIR/strata/hy4-flash/` 或 `MODELS_DIR/strata/ling-3.2-air/`），llamaMan 挂载该文件夹。客户端用 `strata/hy4-flash-<build>` 和 `strata/ling-3.2-air-SQ-96` 来指定。

- **Hy4.1-Flash**（Strata 0.2.44 及以后）：每个构建一次下载，每个文件各自从自己的仓库取回：模型文件（AngelSlim 和 Xylolabs 的构建分为两部分）来自 `ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF`、`AngelSlim/Hy4.1-flash-GGUF` 或 `Xylolabs/Hy4.1-flash-GGUF`，DFly2.1 草稿模型来自 `strata-engine/Hy4.1-Flash-Strata`（GSQ-RCO 构建的来自 ISTA-DASLab 的仓库），图片读取器来自 ISTA-DASLab 的仓库。GSQ-RCO 构建在回答时还会从 SSD 读取 126.7 GB 的 Engram 文件（`Hy4.1-flash-Engram-BF16.gguf`）；GSQ-RCO 构建共用它，所以之后的构建沿用它。AngelSlim 的构建有相同的第二部分（63.4 GB），Xylolabs 的也一样（35.6 GB），但每个构建都会下载自己的一份：setup 只从文件夹读取该构建自己的文件。上下文最多 1M token。图片可用（`strata_vision`）。**Drafting**（`strata_mtp`）：auto 或 off。
- **Hy4.0 的构建**（`SQ-64`、`SQ-96`、`SQ-128`，`.strata` 文件）现在是表中的 `legacy_models`。setup 仍能运行它们，所以已经有这类构建的节点会继续在列表里看到它，连同它的 Engram 文件（`Hy4-Flash-Engram-Q8.strata`）；它们不再提供下载。上下文最多 128K token；图片关闭。
- **Ling-3.2-Air** 的模型文件在 Hugging Face 上分成两部分。下载时一次取一部分，追加到文件后删除，因此磁盘峰值约需 130 GB。MTP 附加文件和 Vision 文件一起下载。上下文最多 256K token；支持图片（`strata_vision`）。
  - **Thinking**（`strata_thinking`）：默认关闭。请求仍可要求相反的设置。
  - **Drafting**（`strata_mtp`）：auto（由引擎决定）、on 或 off。
  - **Memory Tier**（`strata_tier`）：auto、A（全部放在显存，约 88 GB 的显卡）、B（常用专家放在显存，其余在内存）或 C（一部分在内存，其余从 SSD 读取，较慢）。
  - 修改其中任意一项都会重新运行 setup。每一项还有表单默认的 **Image default**：llamaMan 不传任何参数，由镜像的 setup 决定（即这里所写的默认值）。
- **一次一个请求。** Engram、MTP 和 Vision 文件不会出现在模型库中，文件夹缺少其中任何一个的构建在启动时会被拒绝。
- KV Cache、Low-RAM Mode、Layer Split 和 Skip Rarely Used Experts 不适用，已隐藏。

<a id="muse-glimmer-15-30b"></a>
## Muse-Glimmer 1.5 30B

Strata 用自己的引擎（`strata-glimmer`，Strata 0.2.44 及以后）运行 Meta 的 Muse-Glimmer 1.5 30B，这是一个也能读图片的稠密模型。llamaMan 列出镜像的 `setup.py` 列出的每个构建（`GLIMMER_FAMILIES`），包括扩展构建。每个构建是下列某个仓库里的一个 GGUF，取自 Strata 固定的提交：

| 构建 | 仓库 |
|---|---|
| `GSQ-RCO-IQ2_XS` ... `GSQ-RCO-IQ3_S` | `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` |
| `NVFP4`, `UD-Q4_K_XL` ... `BF16`, `UD-Q5_K_L` ... | `unsloth/Muse-Glimmer-1.5-30B-GGUF` |
| `INT4-Q4_K` | `meta-models/Muse-Glimmer-1.5-30B-GGUF` |
| `GSQ-RCO-CHiPS-*`, `CHiPS-*` | Kujirachan 的 CHiPS-Abliterated 仓库 |

- **每个构建一次下载**，取回模型文件、DFlash-2 草稿模型（约 1.6 GB）和图片读取器（约 2 GB），各自来自自己的仓库（Unsloth 构建的草稿模型来自 ISTA-DASLab 的仓库）。三者合计，每个构建约 14 到 59 GB。
- 所有构建都放在 `MODELS_DIR/strata/glimmer/`，由 llamaMan 挂载；第二个构建沿用已在那里的草稿模型和图片读取器。客户端用 `strata/glimmer-<build>` 访问。
- 上下文最多 1M token。图片可用（`strata_vision`）。
- **Requests at Once**（`strata_parallel`）：1 到 64。setup 会为它们规划内存，所以改了数量会重新运行 setup。
- **Drafting**（`strata_mtp`）：auto（由引擎决定）、on 或 off。
- **Thinking** 提供 Glimmer 的级别：low、medium、high 和 xhigh（Strata 的默认）。没有 off：Strata 把它当作 low。
- KV Cache、Low-RAM Mode、Layer Split 和 Skip Rarely Used Experts 不适用，已隐藏。

<a id="nemochonk-nano-95b-a7b"></a>
## NemoChonk-Nano-95B-A7B

Strata 用自己的引擎（`strata-nemochonk`，Strata 0.2.44 及以后）运行 Mistral AI 的 NemoChonk-Nano-95B-A7B（Mistral 5 Nano），它也能读图片。llamaMan 列出镜像的 `setup.py` 列出的构建（`NEMOCHONK_FAMILIES`）：

| 构建 | 仓库 | 下载 |
|---|---|---|
| `GSQ-RCO-IQ3_S` ... `GSQ-RCO-IQ2_XXS` | `ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF` | 31.0 到 42.8 GB |
| `Ultra`, `Compact` | `strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata` | 53.6 GB、41.0 GB |
| `CHiPS-Ultra`, `CHiPS-Compact` | `Kujirachan/NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-Strata` | 53.6 GB、41.0 GB |

- **每个构建一次下载**，从模型文件自己的仓库取回模型文件，再从 `strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata` 取回图片读取器（约 1.7 GB）、DMTP5 草稿模型（约 1.1 GB）和分词器文件；分词器文件和仓库里一样放在文件夹的 `tokenizer/` 中。CHiPS 构建的仓库用官方构建的名字存放它的文件；llamaMan 用它自己的名字保存，所以它不会替换官方构建。
- 所有构建都放在 `MODELS_DIR/strata/nemochonk/`，由 llamaMan 挂载；第二个构建沿用已在那里的文件。客户端用 `strata/nemochonk-<build>` 访问。
- 官方仓库跟随 `main`；GSQ-RCO 和 CHiPS 仓库取自 Strata 固定的提交。
- 上下文最多 1M token。图片可用（`strata_vision`）。一次一个请求。
- **Drafting**（`strata_mtp`）：auto（由引擎决定）、on 或 off。
- **Thinking** 提供 low、high 和 xhigh；Strata 把 xhigh 读作 NemoChonk 的 max。
- 表中另列的社区 GGUF 不提供。
- KV Cache、Low-RAM Mode、Layer Split 和 Skip Rarely Used Experts 不适用，已隐藏。

<a id="deepseek-v41-flash-1214"></a>
## DeepSeek-V4.1-Flash-1214

Strata 用专属引擎（`strata-dsv41`，Strata 0.2.44 及以上）运行 DeepSeek-V4.1-Flash-1214，它也能读图片。llamaMan 列出镜像 `setup.py` 所列的构建（`DSV41_FAMILIES`）：

| 构建 | 仓库 | 下载 |
|---|---|---|
| `GSQ-RCO-IQ1_S`, `GSQ-RCO-IQ1_M`, `GSQ-RCO-IQ2_XXS` | `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` | 使用 IQ4_NL Engram 223.5 到 258.4 GB |
| | `deepseek-ai/DeepSeek-V4.1-Flash-1214` | 使用 MXFP8 Engram 315.9 到 350.9 GB |

- **每个构建一次下载**：从 `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` 获取它的五个分片、DSpark-3 草稿模型（约 8.5 GB）和图片读取器，再加上在 Download 按钮旁所选格式的 Engram 表：IQ4_NL（一个约 111 GB 的 GGUF，默认）或 MXFP8（`deepseek-ai/DeepSeek-V4.1-Flash-1214` 的最后两个 safetensors，约 203 GB）。setup 使用文件夹里有的那个；有其中一个即可启动。
- 所有构建都放在 `MODELS_DIR/strata/deepseek41/`，由 llamaMan 挂载；第二个构建沿用已有的文件，Engram 也一样。客户端用 `strata/deepseek41-<build>` 指定它们；Strata 以 `deepseek-v4.1-flash-<build>` 提供服务。
- 两个仓库都跟随 `main`。
- 上下文最多 1M token。支持图片（`strata_vision`）。最多同时 8 个请求（`strata_parallel`）；setup 按此规划内存，所以改了数量会重新设置。
- **Drafting**（`strata_mtp`）：auto（由引擎决定）或 off。
- **Thinking** 提供 low、medium、high 和 xhigh；Strata 把 xhigh 当作 DeepSeek 的 max。
- KV Cache、Low-RAM Mode、Layer Split 和 Skip Rarely Used Experts 不适用，已隐藏。

<a id="limits-and-behaviour"></a>
## 限制与运行机制

- **一次处理一个请求**（[Qwen3.6-35B-A3B](#qwen36-35b-a3b-and-fine-tunes)、[Inkling-2-Mini](#inkling-2-mini)、[Muse-Glimmer](#muse-glimmer-15-30b) 和 [DeepSeek-V4.1-Flash-1214](#deepseek-v41-flash-1214) 除外）。Max Concurrent 强制为 1；超出请求在 llamaMan 的 gate 中排队（达到 Max Queue Depth 后返回 429）。
- **RAM 需求。** Strata 会向 RAM 加载 32-62 GB 数据（始终设置 `--ulimit memlock=-1`）。配置 **System Memory Limit** 会强制开启 Low-RAM 模式（0.2.x 的 setup 能感知容器限制，但更早的镜像只读取宿主机 RAM）；UI 会在内存低于约 64 GB 时发出警告。自 0.2.17 起，setup 为 Unsloth UD-Q4_K_XL / UD-IQ4_XS 的 RAM 预算预留 17 GB 空闲内存，而不是 24 GB；llamaMan 会在下次启动时将 0.2.16 下配置的预算一次性迁移到新规则。
- **Skip Rarely Used Experts**（`STRATA_ROUTE_TAIL_SKIP`）自 Strata 0.2.17 起默认关闭。选择一个等级（7 即 Strata 的“On”）可加快解码，但回答会与完整模型略有不同。该值在每次启动时写入模型的 run config，因此修改它无需重新 setup。Qwen3.6-35B-A3B 不提供此选项。
- **Conversation Cache**（`--conversation-cache-mib`）和 **Conversations Kept**（`--conversation-cache-slots`）。当对话的两轮之间有其他请求到来时，Strata 会把该对话暂存到 RAM 中，让下一轮接着处理，而不必重新读取整个 prompt。这部分 RAM 由 Strata 自行决定（加载后空闲 RAM 的 40%，最多 8 GB），放不下的对话会被丢弃：一个 54K token 的 Qwen4-35B-A3B 对话约需 1.1 GB。留空则沿用 Strata 的选择（4 个对话）；Conversation Cache 设为 0 则关闭。两者都会在每次启动时写入 run config 的 `user_args`，因此修改无需重新 setup。不支持该选项的引擎会在不带它的情况下启动，启动日志会注明。
- **Coder 重新固定版本（0.2.17）。** Strata 现在为 Coder 模型固定了新的 IQ1_M 分片 1，大小与旧文件相同。llamaMan 之前下载的 Coder 仍可运行，但 setup 会报告其为“not the published file”并使用旧权重。要切换到新版本，请删除 `MODELS_DIR/strata/` 下该模型的文件夹，重新下载并重新启动。
- **设置已固化至 Strata setup 中。** Context / 图像输入 / KV / Low-RAM / GPU 绑定均按模型记录在数据卷上。llamaMan 会记住每个模型上次健康运行时使用的设置，仅在设置变更时才传入 `REINSTALL=1`（文件会被复用）。
- **空闲超时正常生效**（休眠会停止容器；下一个请求将其唤醒），但冷启动需要数分钟，唤醒请求需要等待其完成（**Strata load timeout**, Settings → Node & limits）。
- **每个节点每种 Strata 模型仅限一个实例**（同模型的实例共享卷上的 setup 产物）。
- **仅限 NVIDIA 或 AMD (ROCm)。** 在 Intel / Vulkan / CPU 节点上以及当 **Strata engine** (Settings → Node & limits) 关闭时，该选项不可用并会显示原因。在集群中，每个节点都会宣告其支持的引擎，因此仅具备能力的节点才会提供 Strata 模型。
- 裸机运行的 llamaMan 访问 Strata 的方式与 llama-server 相同（通过 `LLAMA_HOST_ADDR` 上的映射端口）。

---

# 设计说明与验证

本节说明集成的运作方式、对上游的依赖、已知局限，以及如何在真实的 NVIDIA 宿主机上进行验证。

上游参考指向 Strata commit `99f3dbd` (2026-10-03)。

## 架构集成方式

```
core/engines/
  base.py       Engine interface: image, command, env, volumes, ulimits, GPU attachment,
                readiness timeout, capabilities, launch fields, served names, availability
  llamacpp.py   LlamaCppEngine - the pre-existing launch path, unchanged (snapshot-tested)
  strata.py     StrataEngine, the family x size catalogue, load-stage parsing
  __init__.py   registry, engine resolution, launch validation
```

- 实例的引擎为 `config["engine"]`。缺少该值表示 llama.cpp，因此所有现有的实例记录、预设和容器标签保持原有含义。llama.cpp 配置绝不会被盖上该键，否则会改变容器的 `llamaman.config` 标签。`tests/fixtures/llamacpp_container_spec.json` 保存了重构前针对 9 种配置 × 5 类 GPU 厂商的 `containers.run` kwargs，`tests/test_engines.py` 会断言它们未发生变化。
- 无需数据存储迁移。预设和实例在两个后端中均为 JSON blob（`presets.json` / `state.json`，以及 MariaDB 的 `data` TEXT 列），因此 `engine` 和 `strata_*` 均为增量键。
- 每个 Strata 模型都是一个虚拟条目 `/strata/<family>-<SIZE>`（id 为 `strata/<family>-<SIZE>`），并且是各自独立的实例和容器。切换模型、逐出、休眠和唤醒的工作逻辑与 GGUF 文件完全一致。
- `_run_container` 获取引擎的 `container_spec()` 并附加引擎所要求的 GPU 设备。Strata 容器配置如下：

  | | |
  |---|---|
  | image | **Default Strata image** (Settings → Docker Images)（否则为已构建的镜像，再否则为已拉取的 Strata 镜像） |
  | command | 无（entrypoint 仅读取环境变量） |
  | env | `FAMILY`, `MODEL`, `CONTEXT`, `VISION`, `HOST=0.0.0.0`, `PORT=8080`, `LOW_RAM`, `KV`?, `GPU`/`GPUS`?, `LAYER_SPLIT`?, `STRATA_WATCHDOG_S`? / `STRATA_WATCHDOG_IO_S`?（挂起看门狗 / 慢速存储宽限期）, `ROUTE_TAIL_SKIP`（Flash-Next 系列；以 `STRATA_ROUTE_TAIL_SKIP` 写入 run config 的 `env`）, `CONV_CACHE_MIB`? / `CONV_CACHE_SLOTS`?（Conversation Cache / Conversations Kept；由 `CONV_CACHE_SCRIPT` 写入 run config 的 `user_args`）, `STRATA_ALLOWED_HOSTS`, `REINSTALL=1`?, `PARALLEL`?（仅限独立路径系列；同时请求数；Inkling-2-Mini 的 setup 还会以 `--parallel` 接收它） |
  | ulimits | `memlock=-1` |
  | GPU | NVIDIA `device_requests`，AMD 上为 `/dev/kfd` + `/dev/dri`、宿主机的 render/video GID 和 `ROCR_VISIBLE_DEVICES`（`gpu_devices` / **GPUs instances may use** (Settings → Node & limits)） |
  | mounts | 数据卷 → `/data`；日志；当 llamaMan 持有完整分片时，`MODELS_DIR/strata/<tag>[/<SIZE>]` → `/data/models/<SIZE>`（非 qwen 为 `<family>-<SIZE>`；setup.py 区分大小写的分片文件夹）(rw)；从模型库启动的单文件模型也一样，无论其名称如何 |
  | mem_limit | 来自 System Memory Limit（强制 `LOW_RAM=on`） |
  | network / ports / labels | 与 llama-server 相同（`llamaman-net`，`8080 → host port`，`llamaman.*`） |

## 待定问题解答

1. **就绪状态。** 在经过 API key 门禁前，`/health` 返回 `{"status": "ok", ..., "service": "strata"}`（`serve/server.py:2172`）。HTTP 端口仅在模型加载完成后才会打开：`serve()` 运行在 `server.py:3008`，位于引擎启动代码 `:2925` 之后。在 Strata 下载或加载期间，连接会被拒绝，因此 llamaMan 现有的健康检查（`status == "ok"`）无需特殊处理。在 lazy 模式下模型未加载时 `/v1/models` 返回空列表（`server.py:2190`），因此不是良好的就绪信号。当设置了 API key 时，`/v1/status` 需要提供该 key。
2. **设置。** 所有内容均作为环境变量传递并由 `docker-entrypoint.sh` 读取：`HOST`, `PORT`, `API_KEY`, `GPU` / `GPUS` / `LAYER_SPLIT`, `LOW_RAM`, `KV`, `CONTEXT`, `VISION`（`:14-24`）。命令行参数会被忽略，因为 entrypoint 会重新构建 `$@`（`:42`, `:65`）。GPU 绑定使用容器编号：NVIDIA 运行时（AMD 上为 `ROCR_VISIBLE_DEVICES`）会对 llamaMan 挂载的宿主机 GPU 进行重新编号，因此宿主机的 `1,3` 变为 `GPUS=0,1`。llamaMan 不设置 `API_KEY`，这与运行 llama-server（无 key）一致；自身的 proxy 和认证机制前置生效。
3. **复用磁盘上的 GGUF。** `setup.py` 具有 `--gguf-dir` 参数（`setup.py:2954`），但 entrypoint 从未透传该参数。不过，Setup 确实接受已经位于 `/data/models/<fam tag><SIZE>/<original name>`（例如 `IQ3_S`, `coder-IQ1_M`；区分大小写）的完整分片：它会对照自身的张量目录进行检查并标记为已完成（`setup.py:3389-3405`, "#173"）。因此，llamaMan 会将本地副本挂载到此处（读写模式，以便写入 `.done` 标记），且仅在这些分片完全下载完成后挂载。分片是从 Strata 固定的 Hugging Face revision 获取的（`setup.py:65-70`，镜像在 `core/engines/strata.py` 中）。MTP 层（约 5 GB）和 pack 仍会在容器内部生成。
4. **内存限制 / memlock。** 0.2.x 的 setup 取 `/proc/meminfo` 与容器 cgroup 限制中的较小值（`setup.py` `ram_gb`）。更早的镜像只从 `/proc/meminfo` 读取 RAM，这是宿主机的总内存，因此在这些镜像上受限容器必须要求 `LOW_RAM=on`（Dockerfile 注释在 `:31`，`docs/INSTALL.md:116-118`）。若未设置，setup 会选择内存驻留模式，容器极易因 OOM 被杀。每当设置内存限制时，llamaMan 都会强制开启 `LOW_RAM=on`，且 UI 会在低于 64 GB 时发出警告。`memlock=-1` 至关重要，因为引擎会对其内存池的一部分进行页锁定以用于 GPU DMA，无法锁定的专家将通过较慢的主机内存拷贝传输（`src/prefill/prefill.cpp:110`, `:207-214`）。从源码来看，缺少 memlock 限制更像是变慢而非报错，但**在没有 GPU 的情况下无法对此进行验证**。llamaMan 始终对其进行配置。

同样来自源码：在 Flash-Next 路径上，Strata 一次只处理一个请求（`server.py:1323`）。Dockerfile 设置了 `STRATA_EXECV=1`，因此服务端进程为 PID 1，`docker stop` 可以正常发送信号。中途停止下载的容器在下次启动时会从其 `.part` 文件断点续传。

## 设计决策

- **并发强制为 1**（独立路径系列为 `strata_parallel`），无论在启动时、预设合并时、实时预设编辑还是保存的预设中均是如此。Gate 会强制启用 sidecar proxy，因此排队发生在 llamaMan（`RequestGate`）中，而不是在 Strata 内部。
- **基于指纹的 `REINSTALL`。** Context、vision、KV、Low-RAM 和 GPU 绑定会记录在卷上 Strata 的按模型配置中。`DATA_DIR/strata_setups.json` 记录每个模型上次健康上线所使用的设置，以数据卷和 setup tag 为键，仅在设置不同时才发送 `REINSTALL=1`。未知的指纹（首次通过 llamaMan 启动，或手动搭建的数据卷）同样会执行重新安装。这只需要耗费一次复用文件的 setup 过程。独立路径系列的指纹还包含源文件的路径、大小和修改时间，其 setup 会重建 tokenizer，因此相同尺寸的另一个微调模型不会沿用上一个的 tokenizer。
- **Inkling-2-Mini 的指纹还包含 `strata_parallel`**，因为其 setup 会为每个槽位预留空间来放置 experts。
- **每个节点每种 Strata 模型仅限一个活跃实例。** 同一模型的两个实例会在相同的文件上并发运行 setup。
- **当 llamaMan 仍在下载该模型时拒绝启动**，避免容器在其卷中重复下载一次。
- **预下载的分片跳过更新检查溯源。** 固定的文件绝不能“更新”为仓库的 `main` 分支。
- **虚拟模型仅在能够运行的环境中列出**（**Strata engine**, Settings → Node & limits 加上 NVIDIA 或 ROCm GPU）：在 `/api/models`、`/api/tags`、`/v1/models` 以及名称解析中。更新扫描和集群模型快照仅针对实体文件。对等节点从 `snapshot.system.engines`（嵌套在 `system` 下，因此较旧的对等节点会忽略它）获取引擎可用性信息。
- **加载阶段** 从容器日志的最后 64 KB 中提取：setup 的 `=== Step N ===` 标头、下载的 `\r` 进度行，以及服务端的 "loading the model"。该解析为尽力而为（best-effort），解析不到时优雅退化为无阶段显示。
- **vLLM (#53)** 将作为另一个 `Engine`：拥有独立的镜像、命令、端口（`internal_port`）、健康检查机制和启动字段。届时只需对假定两个引擎均使用 8080 端口的地方（`resolve_llama_endpoint` 调用方）进行参数化改造即可。

## 无 GPU 环境下未验证项

- 真实的 Strata 启动、首次运行下载、pack 构建、加载和对话流程。上述所有内容均对照上游源码以及使用 Mock Docker 的单元测试进行了核对；尚未在实体 GPU 上运行过 Strata 容器。
- 真实首次启动时的精确日志格式。阶段解析器依据的是 `setup.py` 的 `step()` / `download()` 输出以及服务端的启动打印。
- 未配置 `memlock=-1` 时的实际表现，以及在配置了容器限制的情况下 `LOW_RAM=on` 实际占用的 RAM。
- 所用 Docker 版本上的嵌套 bind mount（在名为 `/data` 的具名卷上挂载 `/data/models/<tag>`）。Docker 本身支持嵌套挂载，但此处尚未进行实机验证。

## 已知局限

- AMD：镜像需手动选择（尚未检测 gfx 架构），setup 之前不会检查镜像是否与显卡匹配，也无法识别共享数据卷上由其他变体镜像生成的 run config。
- 视觉编码器（mmproj）始终由 Strata 自身下载至数据卷中。
- Strata 自身的 Web UI（`/`, `/settings`, `/load`, `/unload`）可以通过实例端口访问，但 llamaMan 不使用也不管理它。其空闲卸载功能未被使用；llamaMan 的休眠机制通过停止容器来替代。
- 修改 setup 中记录的设置会在下次启动时重新触发 Strata 的 setup 流程（文件会被复用）。
- 首次启动耗时可能超过 HTTP 客户端自身的超时限制（Open WebUI 等）。llamaMan 会持续等待最长达 **Strata load timeout** (Settings → Node & limits)，但客户端可能提前放弃。建议预先下载，或在对外提供服务前先通过 UI 启动一次。
- 模型目录（系列、尺寸、固定 revisions、文件名）是 Strata `setup.py` 的镜像映射。上游新增系列或尺寸需要对 `core/engines/strata.py` 进行对应修改。

## 手动验证清单（NVIDIA 宿主机）

前置条件：NVIDIA 驱动 580+，可用的 `docker run --gpus all`，建议 64 GB RAM，以及约 150 GB 空闲磁盘空间。

1. **构建：** `git clone https://github.com/Niko1221/Strata && cd Strata && docker build -t strata .`。可选择添加 `--build-arg CUDA_ARCHITECTURES=<your arch>`。或者在完成步骤 2 之后，前往 Settings → Docker Images → *Manage Strata images* → **Pull repo & build latest**。该操作仅针对当前节点的 GPU 架构代数进行构建。
2. **启用：** 在 **Settings → Node & limits** 中开启 **Strata engine**（无需重启）。
   - `GET /api/engines` 显示 strata 的 `available: true`，并列出其模型（内置列表中有 12 个模型）。
   - Settings → Docker Images → *Manage Strata images* 显示 `strata:latest` 为 **local**。
3. **门禁校验：** 在既没有 NVIDIA 也没有 ROCm GPU 的节点上（或设置了 **GPU type** `intel` / `vulkan` (Settings → Node & limits)），不会列出 Strata 模型，针对 `/strata/qwen-IQ2_XS` 调用 `POST /api/instances` 会返回 400 并提示原因。
4. **从 UI 启动：** 选择 `strata/qwen-IQ2_XS`。
   - 隐藏仅限 llama.cpp 的字段，显示 Strata 区域，且 Max Concurrent 锁定为 1。
   - 设置 32g 内存限制并确认出现低于 64 GB 警告；随后重新清除限制。
   - 启动。
5. **首次运行（容器内下载）：**
   - 实例卡片显示 *setting up → downloading NN% → preparing pack → loading*。
   - Logs 按钮流式输出 Strata 的 setup 内容。
   - 卡片状态变为 **healthy**，`docker inspect` 显示 `Ulimits: memlock -1`、环境变量以及 `/data` 卷。
6. **对话测试：**
   - 通过 Ollama proxy：`curl :42069/api/chat -d '{"model":"strata/qwen-IQ2_XS","messages":[...]}'`.
   - 通过 `:42069` 上的 `/v1/chat/completions`，以及直接通过实例端口请求。
   - 尝试使用 `model: "qwen3.8-flash-next-iq2_xs"`。
   - 同时发送两个请求：第二个请求会排队（卡片显示 1/1 active · 1 queued）。
7. **空闲休眠与唤醒：**
   - 将 Idle Timeout 设置为 1 分钟（会显示冷启动警告）。1 分钟后实例状态变为 **sleeping** 且容器被移除。
   - 下一个请求将其唤醒（耗时数分钟）并成功返回响应。
   - 日志中没有 setup 流程（无 `=== Step` 行；`docker inspect` 中无 `REINSTALL`）。
8. **设置变更：**
   - 将 context 修改为 65536 并重启。
   - `docker inspect` 显示 `REINSTALL=1`，日志显示无需下载的 setup 流程。
   - 下次重启时，`REINSTALL` 再次消失。
9. **预下载路径：**
   - 选择另一个模型（例如 `strata/qwen-Q2_0`）并点击 *Pre-download with llamaMan*。
   - Downloads 标签页显示对应固定 revision 的下载任务。
   - 下载期间尝试启动会被拒绝。
   - 下载完成后启动：`docker inspect` 显示 `MODELS_DIR/strata/q2_0/Q2_0 → /data/models/Q2_0`，日志中没有分片下载（仅有 MTP 层和 pack）。
10. **停止 / 移除：** 停止实例。容器被删除，点击 Remove 清除卡片。
11. **在有 Strata 实例运行的情况下重启 llamaMan：**
    - 实例被重新附加（状态恢复），或在状态丢失时被认领：从 `state.json` 中删除它并重启。
    - 卡片显示 Strata 徽章和 `strata/qwen-IQ2_XS`。
    - 请求依然正常工作。
12. **裸机模式：**
    - 使用 `python app.py` 运行 llamaMan（`LLAMAMAN_IN_DOCKER=false`）并重复步骤 4-6。
    - llamaMan 通过 `LLAMA_HOST_ADDR` 上的映射端口访问服务。
13. **集群：**
    - 添加无法运行 Strata 的对等节点（没有 NVIDIA 或 ROCm GPU）。仅当选择具备能力的节点作为 Target node 时才会显示 Strata 模型。
    - 从另一个节点的 UI 在具备能力的对等节点上启动实例可正常工作。
14. **llama.cpp 不受影响：** 如往常一样启动 GGUF 模型。
    - 命令行（`docker inspect` Args）与升级前一致。
    - 升级前保存的预设加载和启动均不受影响。
