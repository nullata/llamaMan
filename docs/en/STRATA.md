# Strata engine

*(opt-in, NVIDIA or AMD)* [Strata](https://github.com/Niko1221/Strata) runs the Qwen3.8-Flash-Next mixture-of-experts family (and its Coder, Swift 1.5 and Unsloth variants), Qwen3.6-35B-A3B, Inkling-2-Mini, Qwen4-35B-A3B, Hy4-Flash and Ling-3.2-Air on consumer NVIDIA or AMD (ROCm) GPUs plus system RAM. llamaMan can launch, monitor, proxy, sleep/wake and stop Strata instances next to llama.cpp ones. llama.cpp behaviour does not change: the engine layer (`core/engines/`) keeps the llama.cpp launch byte-for-byte identical (snapshot-tested).

## Contents

- [Getting started](#getting-started) · [Qwen3.6-35B-A3B and fine-tunes](#qwen36-35b-a3b-and-fine-tunes) · [Inkling-2-Mini](#inkling-2-mini) · [Qwen4-35B-A3B](#qwen4-35b-a3b) · [Hy4-Flash and Ling-3.2-Air](#hy4-flash-and-ling-32-air) · [Muse-Glimmer 1.5 30B](#muse-glimmer-15-30b) · [NemoChonk-Nano-95B-A7B](#nemochonk-nano-95b-a7b) · [DeepSeek-V4.1-Flash-1214](#deepseek-v41-flash-1214) · [Limits and behaviour](#limits-and-behaviour) · [Design notes and verification](#design-notes-and-verification)

## Getting started

**1. Get an image.** On AMD, see [AMD (ROCm)](#amd-rocm) below. On NVIDIA (the host needs driver **580+**, i.e. CUDA 13, and the NVIDIA Container Toolkit), after enabling Strata (step 2), either pull one you trust by name in **Settings → Docker Images** (the Strata card's add row), or use **Pull repo & build latest** in that card, which downloads the repository into `STRATA_SRC_DIR` and builds the *Built image name* through the Docker socket for the node's GPU generations (read from the driver; all supported ones if that fails), or build it by hand:

```bash
git clone https://github.com/Niko1221/Strata && cd Strata
docker build -t strata .                                        # all supported GPU generations
docker build -t strata --build-arg CUDA_ARCHITECTURES=89 .      # RTX 40 only (faster build)
```

### AMD (ROCm)

Upstream publishes one ROCm image per GPU family. Pull the one for your card in **Settings → Docker Images** (the Strata card), and set it as **Default Strata image**:

| Card | Image |
|---|---|
| RX 9000 series, Radeon AI PRO R9700 (RDNA 4) | `ghcr.io/niko1221/strata:latest-rocm-gfx120x` |
| RX 7000 series (RDNA 3) | `ghcr.io/niko1221/strata:latest-rocm-gfx110x` |
| Ryzen AI Max "Strix Halo" (Radeon 8060S) | `ghcr.io/niko1221/strata:latest-rocm-gfx1151` |

- The node must run in ROCm mode: detected from an AMD card, or GPU type **AMD (ROCm)** in **Settings -> Node & limits**. With GPU type **Vulkan** Strata is refused, because Vulkan mode doesn't pass `/dev/kfd`. Set the GPU type to ROCm too when an Intel iGPU sits next to the AMD card.
- *Pull repo & build latest* is hidden on AMD nodes: the repository's Dockerfile builds the CUDA engine only.
- One image holds one GPU family, so a node with cards from two families (e.g. RX 7900 XTX + RX 9070) needs **GPU Devices** pinned to one family.
- RX 6000 (RDNA 2) and the 780M have no published image and aren't supported.
- Not yet verified on AMD hardware; please report what works.

**2. Enable it** on the llamaMan node: turn on **Strata engine** in **Settings → Node & limits**. Settings → Docker Images then shows the Strata card: the pulled Strata images, the built one (downloaded and built commits, the build button) and their auto-update. The launch form offers Strata once one of them is on the node.

**3. Launch.** The model library gains one virtual entry per family × size: `strata/qwen-Q2_0`, `strata/qwen-IQ2_XS`, `strata/qwen-IQ3_XXS`, `strata/qwen-IQ3_S`, `strata/swift-IQ2_XS`, `strata/swift-IQ3_XXS`, `strata/coder-IQ1_M`, `strata/unsloth-UD-Q4_K_XL` *(experimental)*, `strata/unsloth-UD-IQ4_XS`, `strata/qwen36-UD-Q4_K_XL`, `strata/qwen36-UD-Q6_K_XL`, `strata/qwen36-Q8_0`. Each is its own instance and container, so switching models works like llama.cpp: launch or wake another instance, with the usual [eviction](MODELS.md#model-eviction) rules (a Strata instance is one chat model). The entries also appear in `/api/tags` and `/v1/models`, and requests may use the id (`strata/qwen-IQ2_XS`, any case, `:tag` ignored) or Strata's own served name (`qwen3.8-flash-next-iq2_xs`).

The launch form hides the llama.cpp-only fields (GPU layers, MoE, threads, parallel, KV types, flash attention, spec decoding, mmproj, DRY, extra args) and shows **Image Input** (no / GPU / CPU), **KV Cache** (Strata default int8, `int8`, `q4_0`, `k8v4`) and **Low-RAM Mode** (auto / on / off). The API rejects llama.cpp-only fields set for a Strata model.

The **Inference Engine** dropdown offers Strata for a file Strata can run (one of its model files or a Qwen3.6-35B-A3B fine-tune, badged *Strata* in the library). An Inkling-2-Mini `.strata` file is listed in the library too, and Strata is its only engine: selecting one picks Strata and greys out llama.cpp on a node that can run it and has its image. With no model selected it is offered freely, and the **Models** button beside it opens the catalogue ready to download. Strata is greyed out while a model it cannot run is selected - click that model again to deselect it (the launch form returns to its no-model state) and the option frees up.

**First start.** On the Flash-Next families, Strata downloads ~58-111 GB, prepares its "pack" and fetches its MTP layer before the server opens its port ([Qwen3.6-35B-A3B](#qwen36-35b-a3b-and-fine-tunes) is smaller and skips the MTP layer); later starts go straight to loading (1-3 minutes). The instance card shows *setting up → downloading (with %) → preparing pack → loading* parsed from the container log, and the Logs button streams the log. Two ways to download:

- **Let Strata download** into its `/data` volume (default).
- **Pre-download with llamaMan** (button in the Strata section, or `POST /api/engines/strata/download`): an ordinary entry in the Downloads tab (progress, pause/resume, retry, HF tokens, speed limits) that fetches the shards from the Hugging Face revision Strata pins into `MODELS_DIR/strata/<tag>/`. Once complete they are bind-mounted into the container and Strata's setup uses them instead of downloading. A launch is refused while that download is still running. The MTP layer (~5 GB) and the pack are still prepared by Strata on the first start.

## Qwen3.6-35B-A3B and fine-tunes

Qwen3.6-35B-A3B has its own engine path in Strata and is a single GGUF file, with no pack or separate MTP layer.

| Size | Download | RAM |
|---|---|---|
| `UD-Q4_K_XL` | 22.9 GB | 32 GB |
| `UD-Q6_K_XL` | 32.6 GB | 44 GB |
| `Q8_0` | 37.8 GB | 52 GB |

**Fine-tunes work.** Any single GGUF in the model library can run on Strata if its name ends in one of those sizes and either its name contains `35B-A3B` or the file's architecture is `qwen35moe`. llamaMan mounts it under the published name, and Strata warns about a different build but doesn't refuse it. Its expert weights must be Q4_K, Q5_K, Q6_K or Q8_0, the types the published sizes use and the only ones Strata's expert kernels take: llamaMan refuses the launch of a file with others, such as a build whose MTP layer's experts are Q3_K. Clients address it as `strata/qwen36-<size>`, as `qwen3.6-35b-a3b-<size>`, or through a queue group name, not by the fine-tune's own name.

- **Requests at once.** The launch form's **Requests at Once** field (`strata_parallel`, 1 to 8, default 1) sets how many requests run together, and Max Concurrent follows it. Each extra slot takes about 1.5 GB of VRAM at 32K context away from the experts, and on 12 or 16 GB cards in hybrid mode more slots make every request slower. Changing it needs no new setup.
- **Context** is limited to 262144 tokens, the model's trained length.
- **Images are off for now.** Its image encoder isn't downloaded or mounted yet.
- **One GPU.** Strata uses only the first GPU on this path. KV Cache, Low-RAM Mode and Layer Split don't apply and are hidden.
- **Switching files sets up again.** Two files of the same size share one model id, one run config and one tokenizer on the volume. Launching a different file runs setup and rebuilds the tokenizer, and they can't run side by side on one node.
- **Older images.** If the image's engine doesn't have this family, setup stops and the instance card says to update the image.

## Inkling-2-Mini

Strata runs Thinking Machines' Inkling-2-Mini (26.4B-A3.4B) on an engine of its own (`strata-inkling`, in the image's `shapes/inkling2`). Each size is one file, mounted under its published name like Qwen3.6-35B-A3B. llamaMan lists the sizes the image's `setup.py` lists (`INKLING_FAMILIES`):

| Sizes | From | Download |
|---|---|---|
| `SQ-20`, `SQ-15`, `SQ-10` | Strata's own `.strata` builds (`strata-engine/Inkling-2-Mini-Strata`), with the DSpark drafter built in | 10.5-19.3 GB |
| `UD-Q8_K_XL` ... `UD-IQ1_S` | Unsloth's GGUFs (`unsloth/Inkling-2-Mini-GGUF`, at the commit Strata pins) | 7.8-22.9 GB |

Download a size from the **Models** catalogue, then launch it from the model library. The `.strata` files show there with a *STRATA* badge and run on Strata only. Clients address it as `strata/inkling-2-mini-<size>` or `inkling-2-mini-<size>`.

- **Requests at once:** 1 to 64. Setup sizes the expert placement for that many slots, so changing it runs setup again.
- **Context:** up to 1M tokens (setup's menu: 8K-256K).
- **Images:** setup downloads the 0.64 GB `Inkling-2-Mini-Vision.strata` reader into the data volume the first time images are on. Unsloth's `mmproj` files are llama.cpp projectors, which Strata's engine can't read.
- **Drafting on the GGUF sizes is off.** llamaMan downloads only the model file, and setup drafts only when a DSpark drafter file is next to it. The `.strata` builds carry their drafter inside the file.
- KV Cache, Low-RAM Mode, Layer Split and Skip Rarely Used Experts don't apply and are hidden.

## Qwen4-35B-A3B

Strata runs Qwen's Qwen4-35B-A3B on an engine of its own (`strata-q4-lite`, Strata 0.2.26 and later). llamaMan lists the builds the image's `setup.py` lists (`QWEN4_FAMILIES`):

| Build | For | Download | RAM |
|---|---|---|---|
| `Compact` | a 12-16 GB card | 23.5 GB | 24 GB |
| `Balanced` | a 24 GB card | 34.7 GB | 35 GB |
| `Ultra` | a 32 GB card or more | 40.1 GB | 40 GB |

Each build is one `.strata` file, and setup also reads the files beside it: the PLE table (`Qwen4-35B-A3B-PLE-Q4.gguf`, 11.5 GB), the MTP sidecar, the Loop file and the tokenizer. Downloading a build from the **Models** catalogue fetches all of them into `MODELS_DIR/strata/qwen4-35b-a3b-<build>/` as one download (the download sizes above include them), and llamaMan mounts that folder. The PLE table isn't listed in the model library. A build file whose folder misses one of them is refused at launch. Clients address it as `strata/qwen4-35b-a3b-<build>` or `qwen4-35b-a3b-<build>`.

- **KV Cache** (`strata_kv`): int8 (default), k8v4 (about 23% smaller) or q4_0 (about 45% smaller). A smaller format also shrinks each conversation in the Conversation Cache, for slightly less exact answers.
- **Drafting** (`strata_mtp`): auto (the engine decides by the card), on or off.
- **Loop** (`strata_loop`): off by default. The model runs over each word twice: slower, but better answers with much less thinking. MTP is off while Loop is on.
- Changing any of the three runs setup again. Each also has **Image default**, the form's default: llamaMan passes no flag and the image's setup picks (the defaults named here).
- **Thinking** (`thinking_override`, llamaMan's setting for every model) offers this model's levels: off / low / high / x-high. A change applies from the next request, without a setup. A Thinking Effort (`strata_effort`) saved by an older version is kept as the Thinking level.
- **One request at a time.** **Context:** up to 512K tokens.
- **Images are off.** The engine doesn't read pictures with the `.strata` builds yet.
- **Unsloth's GGUF builds** (`UD-Q4_K_XL` 36.2 GB, `UD-IQ4_XS` 32.0 GB, `UD-IQ3_XXS` 28.7 GB, both shards of each) download from the catalogue or run from the library. On first launch setup prepares them for the engine, writing about 20-27 GB (a trunk view, a pack and the MTP drafter, which it fetches from Qwen's repo) into `MODELS_DIR/strata/qwen4-35b-a3b-<build>/`, so later launches reuse them. Your own files are only checked, never changed. Context up to 1M tokens; no Loop (its file isn't in Unsloth's repo).
- **Builds from other repos** (23, from 23.1 to 60.0 GB): ISTA-DASLab's GSQ-RCO files (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`), the abliterated ones of `SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF` and `Abiray/Qwen4-35B-A3B-GSQ-RCO-Uncensored-abliterated-GGUF`, ukisai's Swift ones (`ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF`) and AtomicChat's Uncensored ones (`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`). A download fetches the build's first file from its repo, at the commit Strata pins, and its word table from Unsloth's repo. The table is saved beside the first file as `<file>-00002-of-00002.gguf`, so the library shows one model, and llamaMan mounts it under the table's own name for setup. Each build keeps its own copy of the table (11.5 to 21.8 GB). Setup prepares them as it does Unsloth's.
- **Not listed yet:** the Q8_0 PLE table. The llamaMan log names the families an image lists that llamaMan doesn't support.
- Low-RAM Mode, Layer Split and Skip Rarely Used Experts don't apply and are hidden.

## Hy4-Flash and Ling-3.2-Air

Strata runs Tencent's Hy4.1-Flash and inclusionAI's Ling-3.2-Air (104B-A7.4B) on engines of their own. llamaMan lists the builds the image's `setup.py` lists (`HY4_FAMILIES`, `LING32_FAMILIES`):

| Model | Build | Download |
|---|---|---|
| Hy4.1-Flash | `GSQ-RCO-IQ2_XXS` ... `GSQ-RCO-Q3_K_S` | 172.8 to 197.1 GB |
| Hy4.1-Flash | `IQ2_CH`, `IQ2_AH`, `Q4_K_M` | 127.8 to 170.0 GB |
| Hy4.1-Flash | `IQ2_M`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS` | 93.6 to 124.3 GB |
| Ling-3.2-Air | `SQ-96` | 88.7 GB |

Each family keeps its builds in one folder, `MODELS_DIR/strata/hy4-flash/` or `MODELS_DIR/strata/ling-3.2-air/`, and llamaMan mounts that folder. Clients address them as `strata/hy4-flash-<build>` and `strata/ling-3.2-air-SQ-96`.

- **Hy4.1-Flash** (Strata 0.2.44 and later): one download per build fetches each of its files from its own repo: the model file (in two parts for AngelSlim's and Xylolabs' builds) from `ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF`, `AngelSlim/Hy4.1-flash-GGUF` or `Xylolabs/Hy4.1-flash-GGUF`, the DFly2.1 drafter from `strata-engine/Hy4.1-Flash-Strata` (a GSQ-RCO build's from ISTA-DASLab's repo) and the picture reader from ISTA-DASLab's repo. A GSQ-RCO build also reads the 126.7 GB Engram file (`Hy4.1-flash-Engram-BF16.gguf`) from the SSD while it answers; the GSQ-RCO builds share it, so a later one keeps it. AngelSlim's builds have the same second part (63.4 GB), and so do Xylolabs' (35.6 GB), but each build downloads its own copy: setup reads only the build's own files from the folder. Context up to 1M tokens. Images work (`strata_vision`). **Drafting** (`strata_mtp`): auto or off.
- **Hy4.0's builds** (`SQ-64`, `SQ-96`, `SQ-128`, `.strata` files) are the table's `legacy_models` now. Setup still runs them, so a node that has one keeps it listed, with its Engram file (`Hy4-Flash-Engram-Q8.strata`); they aren't offered for download any more. Context up to 128K tokens; images off.
- **Ling-3.2-Air**'s model file is held on Hugging Face in two parts. The download fetches one part at a time, adds it to the file and deletes it, so the disk needs about 130 GB at the peak. The MTP sidecar and the Vision file come with it. Context up to 256K tokens; images work (`strata_vision`).
  - **Thinking** (`strata_thinking`): off by default. A request can still ask the other way.
  - **Drafting** (`strata_mtp`): auto (the engine decides), on or off.
  - **Memory Tier** (`strata_tier`): auto, A (all in video memory, a card of about 88 GB), B (the hot experts in video memory, the rest in RAM) or C (some in RAM, the rest read from the SSD, slow).
  - Changing any of the three runs setup again. Each also has **Image default**, the form's default: llamaMan passes no flag and the image's setup picks (the defaults named here).
- **One request at a time.** The Engram, MTP and Vision files aren't listed in the model library, and a build whose folder misses one is refused at launch.
- KV Cache, Low-RAM Mode, Layer Split and Skip Rarely Used Experts don't apply and are hidden.

## Muse-Glimmer 1.5 30B

Strata runs Meta's Muse-Glimmer 1.5 30B, a dense model that also reads pictures, on an engine of its own (`strata-glimmer`, Strata 0.2.44 and later). llamaMan lists every build the image's `setup.py` lists (`GLIMMER_FAMILIES`), the extended ones included. Each build is one GGUF from one of these repos, at the commit Strata pins:

| Builds | Repo |
|---|---|
| `GSQ-RCO-IQ2_XS` ... `GSQ-RCO-IQ3_S` | `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` |
| `NVFP4`, `UD-Q4_K_XL` ... `BF16`, `UD-Q5_K_L` ... | `unsloth/Muse-Glimmer-1.5-30B-GGUF` |
| `INT4-Q4_K` | `meta-models/Muse-Glimmer-1.5-30B-GGUF` |
| `GSQ-RCO-CHiPS-*`, `CHiPS-*` | Kujirachan's CHiPS-Abliterated repos |

- **One download per build** fetches the model file, the DFlash-2 drafter (about 1.6 GB) and the picture reader (about 2 GB), each from its own repo (an Unsloth build's drafter comes from ISTA-DASLab's repo). A build is about 14 to 59 GB with all three.
- Every build lives in `MODELS_DIR/strata/glimmer/`, which llamaMan mounts; a second build keeps the drafter and the picture reader already there. Clients address them as `strata/glimmer-<build>`.
- Context up to 1M tokens. Images work (`strata_vision`).
- **Requests at Once** (`strata_parallel`): 1 to 64. Setup plans the memory for them, so a new count runs setup again.
- **Drafting** (`strata_mtp`): auto (the engine decides), on or off.
- **Thinking** offers Glimmer's levels: low, medium, high and xhigh (Strata's default). There is no off: Strata takes it as low.
- KV Cache, Low-RAM Mode, Layer Split and Skip Rarely Used Experts don't apply and are hidden.

## NemoChonk-Nano-95B-A7B

Strata runs Mistral AI's NemoChonk-Nano-95B-A7B (Mistral 5 Nano), which also reads pictures, on an engine of its own (`strata-nemochonk`, Strata 0.2.44 and later). llamaMan lists the builds the image's `setup.py` lists (`NEMOCHONK_FAMILIES`):

| Builds | Repo | Download |
|---|---|---|
| `GSQ-RCO-IQ3_S` ... `GSQ-RCO-IQ2_XXS` | `ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF` | 31.0 to 42.8 GB |
| `Ultra`, `Compact` | `strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata` | 53.6 GB, 41.0 GB |
| `CHiPS-Ultra`, `CHiPS-Compact` | `Kujirachan/NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-Strata` | 53.6 GB, 41.0 GB |

- **One download per build** fetches the model file from its repo, and from `strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata` the picture reader (about 1.7 GB), the DMTP5 drafter (about 1.1 GB) and the tokenizer files, which go in `tokenizer/` in the folder, as in the repo. A CHiPS build's repo holds its file under the official build's name; llamaMan saves it under its own name, so it never replaces the official build.
- Every build lives in `MODELS_DIR/strata/nemochonk/`, which llamaMan mounts; a second build keeps the files already there. Clients address them as `strata/nemochonk-<build>`.
- The official repo is followed at `main`; the GSQ-RCO and CHiPS repos are at the commits Strata pins.
- Context up to 1M tokens. Images work (`strata_vision`). One request at a time.
- **Drafting** (`strata_mtp`): auto (the engine decides), on or off.
- **Thinking** offers low, high and xhigh; Strata reads xhigh as NemoChonk's max.
- The community GGUFs the table also lists aren't offered.
- KV Cache, Low-RAM Mode, Layer Split and Skip Rarely Used Experts don't apply and are hidden.

## DeepSeek-V4.1-Flash-1214

Strata runs DeepSeek-V4.1-Flash-1214, which also reads pictures, on an engine of its own (`strata-dsv41`, Strata 0.2.44 and later). llamaMan lists the builds the image's `setup.py` lists (`DSV41_FAMILIES`):

| Builds | Repo | Download |
|---|---|---|
| `GSQ-RCO-IQ1_S`, `GSQ-RCO-IQ1_M`, `GSQ-RCO-IQ2_XXS` | `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` | 223.5 to 258.4 GB with the IQ4_NL Engram |
| | `deepseek-ai/DeepSeek-V4.1-Flash-1214` | 315.9 to 350.9 GB with the MXFP8 Engram |

- **One download per build** fetches its five shards, the DSpark-3 drafter (about 8.5 GB) and the picture reader from `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`, plus the Engram table in the format picked next to the Download button: IQ4_NL (one GGUF of about 111 GB, the default) or MXFP8 (the last two safetensors of `deepseek-ai/DeepSeek-V4.1-Flash-1214`, about 203 GB). Setup uses whichever is in the folder; one of them is enough to launch.
- Every build lives in `MODELS_DIR/strata/deepseek41/`, which llamaMan mounts; a second build keeps the files already there, the Engram too. Clients address them as `strata/deepseek41-<build>`; Strata serves them as `deepseek-v4.1-flash-<build>`.
- Both repos are followed at `main`.
- Context up to 1M tokens. Images work (`strata_vision`). Up to 8 requests at once (`strata_parallel`); setup plans its memory for them, so a new count sets up again.
- **Drafting** (`strata_mtp`): auto (the engine decides) or off.
- **Thinking** offers low, medium, high and xhigh; Strata reads xhigh as DeepSeek's max.
- KV Cache, Low-RAM Mode, Layer Split and Skip Rarely Used Experts don't apply and are hidden.

## Limits and behaviour

- **One request at a time** (except [Qwen3.6-35B-A3B](#qwen36-35b-a3b-and-fine-tunes), [Inkling-2-Mini](#inkling-2-mini), [Muse-Glimmer](#muse-glimmer-15-30b) and [DeepSeek-V4.1-Flash-1214](#deepseek-v41-flash-1214)). Max Concurrent is forced to 1; further requests queue in llamaMan's gate (Max Queue Depth, then 429).
- **RAM.** Strata loads 32-62 GB into RAM (`--ulimit memlock=-1` is always set). A **System Memory Limit** forces Low-RAM mode on (0.2.x setup sees the container's limit, but older images read only the host's RAM); the UI warns below ~64 GB. From 0.2.17, setup leaves 17 GB free instead of 24 for the Unsloth UD-Q4_K_XL / UD-IQ4_XS RAM budget, and llamaMan moves budgets set up under 0.2.16 to the new rule once at the next start.
- **Skip Rarely Used Experts** (`STRATA_ROUTE_TAIL_SKIP`) is Off by default from Strata 0.2.17. Picking a rank (7 is Strata's "On") decodes faster but the answers differ slightly from the full model. It's written into the model's run config at every start, so changing it needs no setup. Not offered for Qwen3.6-35B-A3B.
- **Conversation Cache** (`--conversation-cache-mib`) and **Conversations Kept** (`--conversation-cache-slots`). When another request comes in between the turns of a conversation, Strata sets the conversation aside in RAM so its next turn continues instead of reading the whole prompt again. Strata sizes that RAM itself (40% of what is free after loading, at most 8 GB), and a conversation that doesn't fit is dropped: a 54K-token Qwen4-35B-A3B conversation needs about 1.1 GB. Empty keeps Strata's choice (4 conversations); a Conversation Cache of 0 turns it off. Both are written into the run config's `user_args` at every start, so changing them needs no setup. An engine that doesn't have the option is started without it, and the start log says so.
- **Coder re-pin (0.2.17).** Strata now pins a new IQ1_M shard 1 for the Coder model, the same size as the old one. A Coder download llamaMan made earlier keeps working, but setup reports it as "not the published file" and serves the old weights. To move to the new build, delete that model's folder under `MODELS_DIR/strata/`, download it again and relaunch.
- **Settings are baked into Strata's setup.** Context / image input / KV / Low-RAM / GPU pinning are recorded per model on the data volume. llamaMan remembers the settings each model last came up healthy with and passes `REINSTALL=1` only when they change (the files are reused).
- **Deleting a model removes its Strata data.** Setup prepares a pack on the data volume (`Strata-data/packs/<tag>/`, tens of GB for a Flash-Next model) plus a run config (`install/strata-<tag>.json`). When you delete the model's files in the library, llamaMan removes these too, unless another copy of the model is still in the library or an instance is using it. Files a model family shares (the vision encoder, the MTP and DFlash2 drafters) are removed only when no remaining setup uses them. The work runs in a short-lived container of the Strata image, because the volume isn't mounted in llamaMan. **Settings → Docker Images → Strata data → Find unused Strata data** lists what is left from models deleted earlier, with sizes, and removes it. A setup whose model Strata downloaded itself (onto the volume) is never counted as unused.
- **Idle timeout** works (sleep stops the container; the next request wakes it), but a cold start takes minutes and the waking request waits for it (**Strata load timeout** in Settings).
- **One instance per Strata model per node** (instances of one model share its setup on the volume).
- **NVIDIA or AMD (ROCm) only.** The option is unavailable, with the reason, on Intel / Vulkan / CPU nodes and when **Strata engine** is off (**Settings -> Node & limits**). In a cluster each node advertises its engines, so only capable nodes offer Strata models.
- Bare-metal llamaMan reaches Strata the same way as llama-server (published port on `LLAMA_HOST_ADDR`).

---

# Design notes and verification

This page covers how the integration works, what it relies on upstream, its limits, and how to verify it on a real NVIDIA
host.

Upstream references point at Strata commit `99f3dbd` (2026-10-03).

## How it fits

```
core/engines/
  base.py       Engine interface: image, command, env, volumes, ulimits, GPU attachment,
                readiness timeout, capabilities, launch fields, served names, availability
  llamacpp.py   LlamaCppEngine - the pre-existing launch path, unchanged (snapshot-tested)
  strata.py     StrataEngine, the family x size catalogue, load-stage parsing
  __init__.py   registry, engine resolution, launch validation
```

- An instance's engine is `config["engine"]`. A missing value means llama.cpp, so every existing instance row,
  preset and container label keeps meaning what it did. llama.cpp configs are never stamped with the key, because it
  would change the container's `llamaman.config` label. `tests/fixtures/llamacpp_container_spec.json` holds the
  pre-refactor `containers.run` kwargs for 9 configs × 5 GPU vendors, and `tests/test_engines.py` asserts that they
  are unchanged.
- No storage migration is needed. Presets and instances are JSON blobs in both backends (`presets.json` /
  `state.json`, and the MariaDB `data` TEXT columns), so `engine` and `strata_*` are additive keys.
- Each Strata model is a virtual entry, `/strata/<family>-<SIZE>` (id `strata/<family>-<SIZE>`), and is its own
  instance and container. Switching models, eviction, sleep and wake work as they do for GGUF files.
- `_run_container` takes the engine's `container_spec()` and adds the GPU devices the engine asks for. A Strata
  container gets:

  | | |
  |---|---|
  | image | **Default Strata image** (else the built, then a pulled Strata image) |
  | entrypoint | `sh -c` with `core/engines/strata_scripts/entry.sh`, under Docker's init; not the image's own (see 2.) |
  | command | none (the script reads env vars only) |
  | env | `FAMILY`, `MODEL`, `CONTEXT`, `VISION`, `HOST=0.0.0.0`, `PORT=8080`, `LOW_RAM`, `KV`?, `GPU`/`GPUS`?, `LAYER_SPLIT`?, `GGUF_DIR=/models`?, `STRATA_WATCHDOG_S`? / `STRATA_WATCHDOG_IO_S`? (Hang Watchdog / Slow-Storage Allowance), `ROUTE_TAIL_SKIP` (Flash-Next families; written into the run config's `env` as `STRATA_ROUTE_TAIL_SKIP`), `CONV_CACHE_MIB`? / `CONV_CACHE_SLOTS`? (Conversation Cache / Conversations Kept; written into the run config's `user_args` by `CONV_CACHE_SCRIPT`), `STRATA_ALLOWED_HOSTS`, `SERVE_PORT=8081`, `RELAY_SCRIPT`, `CONV_CACHE_SCRIPT`, `REINSTALL=1`?, `PARALLEL`? (own-path families only; requests at once. Inkling-2-Mini's setup also gets it as `--parallel`) |
  | ulimits | `memlock=-1` |
  | GPU | NVIDIA `device_requests`, or on AMD `/dev/kfd` + `/dev/dri`, the host render/video GIDs and `ROCR_VISIBLE_DEVICES` (`gpu_devices` / **GPUs instances may use** in Settings) |
  | mounts | data volume → `/data`; logs; `MODELS_DIR/strata/<tag>[/<SIZE>]` → `/models` (rw, for setup's `.done` marks), when llamaMan holds complete shards; renamed copies are mounted file by file under the published names, and so is a single-file model launched from the library, whatever its name |
  | mem_limit | from System Memory Limit (forces `LOW_RAM=on`) |
  | network / ports / labels | as for llama-server (`llamaman-net`, `8080 → host port`, `llamaman.*`) |

## Answers to the open questions

1. **Readiness.** `/health` answers `{"status": "ok", ..., "service": "strata"}` before the API-key gate
   (`serve/server.py:2172`). The HTTP port only opens after the model has loaded: `serve()` runs at
   `server.py:3008`, after the engine starts at `:2925`. While Strata is downloading or loading, connections are
   refused, so llamaMan's existing health check (`status == "ok"`) needs no special case. `/v1/models` returns an empty
   list while the model is unloaded in lazy mode (`server.py:2190`), so it is not a good readiness signal.
   `/v1/status` needs the API key when one is set.
2. **Settings.** llamaMan passes the 0.1.x env contract (`HOST`, `PORT`, `GPU` / `GPUS` / `LAYER_SPLIT`,
   `LOW_RAM`, `KV`, `CONTEXT`, `VISION`, `REINSTALL`, `GGUF_DIR`) to its own entrypoint script. From 0.2.x the image's
   `docker/entrypoint.sh` runs `strata launch` instead: it ignores those variables, requires an API key for anything
   but loopback (`strata_cli/cli.py` `_launch_plan`), generates one if none is given, downloads whatever it can't
   find, and ends the container from a status loop. The installer and server are still in the image, so the script
   runs `/opt/strata/terminal/setup.py --setup --yes --no-start ...` in Control mode (`STRATA_CONTROL_INSTALL=1`,
   `STRATA_INSTALL_DIR=/data/install`: the engine is the image's component) when the run config
   `/data/install/strata-<tag>.json` is missing or `REINSTALL=1`, then execs `serve/server.py --engine strata
   --config <that file>` with `STRATA_NO_ACQUIRE=1`. The server refuses a non-loopback bind without an API key
   (`serve/server.py` `main()`: "a non-loopback bind requires an inference API key"), and llamaMan sends backends no
   key, so it binds `127.0.0.1:8081` and a small TCP relay (`RELAY_SCRIPT`) carries `0.0.0.0:8080` to it. Its Host
   check still applies through `STRATA_ALLOWED_HOSTS`. `LAYER_SPLIT` is written into the config's `layer_split` at every
   start. On a 0.1.x image (no `/opt/strata/terminal`) it runs that image's `docker-entrypoint.sh`, which reads the
   same variables. GPU pinning uses container numbering: the NVIDIA runtime (or `ROCR_VISIBLE_DEVICES` on AMD)
   renumbers the host GPUs llamaMan attaches, so host `1,3` becomes `GPUS=0,1`. llamaMan doesn't set `API_KEY`, which
   matches how it runs llama-server (no key); its own proxy and auth sit in front.
3. **Reusing GGUFs on disk.** llamaMan mounts its completed download of the shards at `/models` and sets
   `GGUF_DIR=/models`, which the script passes as `setup.py --gguf-dir` (0.1.x's entrypoint forwards `GGUF_DIR` too).
   With `--gguf-dir` setup never downloads the model; it checks each shard against its own tensor directory. 0.2.x no
   longer reads the 0.1.x `/data/models/<tag>` folder, which is why a 0.2.x image started through its own entrypoint
   downloads the model again.
   Shards are fetched from the Hugging Face revisions Strata pins (`setup.py:65-70`, mirrored in
   `core/engines/strata.py`). The MTP layer (~5 GB) and the pack are still prepared inside the container.
4. **Memory limit / memlock.** 0.2.x setup takes the smaller of `/proc/meminfo` and the container's cgroup limit
   (`setup.py` `ram_gb`). Older images read only `/proc/meminfo`, which is the host's total, so there a capped container
   must ask for `LOW_RAM=on` (Dockerfile comment at `:31`, `docs/INSTALL.md:116-118`). Without it, setup picks the
   in-RAM mode and the container is likely to be OOM-killed. llamaMan forces `LOW_RAM=on` whenever a memory limit is
   set, and the UI warns below 64 GB. `memlock=-1` matters because the engine page-locks part of its arena for GPU DMA,
   and experts it cannot pin go through slower host copies (`src/prefill/prefill.cpp:110`, `:207-214`). From the
   source, a missing memlock limit looks like a slowdown rather than a failure, but **I couldn't verify that without a
   GPU**. llamaMan always sets it.

Also from the source: on the Flash-Next path, Strata serves one request at a time (`server.py:1323`). The container runs with Docker's init,
and the script execs the server, so `docker stop` reaches it. A container stopped mid-download resumes from its `.part` files
on the next start.

## Design decisions

- **Concurrency is forced to 1** (to `strata_parallel` on an own-path family) at launch, on preset merge, on live preset edits and in saved presets. The gate
  forces the sidecar proxy, so queueing happens in llamaMan (`RequestGate`), not inside Strata.
- **`REINSTALL` by fingerprint.** Context, vision, KV, Low-RAM and GPU pinning are recorded in Strata's per-model
  config on the volume. `DATA_DIR/strata_setups.json` remembers the settings each model last became healthy with,
  keyed by data volume and setup tag, and `REINSTALL=1` is sent only when they differ. An unknown fingerprint (first
  launch through llamaMan, or a volume set up by hand) also reinstalls. That costs one setup pass that reuses the files.
  An own-path family's fingerprint also holds the source file's path, size and modification time, and its setup
  rebuilds the tokenizer, so a different fine-tune of the same size isn't served with the last one's.
  Inkling-2-Mini's fingerprint also holds `strata_parallel`, because its setup places the experts with room for
  every slot.
- **One live instance per Strata model per node.** Two instances of one model would run setup over the same files.
- **A launch is refused while llamaMan is still downloading that model**, so the container doesn't download it a
  second time into its volume.
- **Pre-downloaded shards skip update-check provenance.** A pinned file must not be "updated" to the repo's `main`.
- **Virtual models are listed only where they can run** (**Strata engine** on plus an NVIDIA or ROCm GPU): in `/api/models`,
  `/api/tags`, `/v1/models` and name resolution. Update scans and the cluster model snapshot stay files-only. Peers
  learn engine availability from `snapshot.system.engines` (nested under `system`, so older peers ignore it).
- **Load stage** comes from the last 64 KB of the container log: setup's `=== Step N ===` headers, the download's
  `\r` progress line, and the server's "loading the model". It's best-effort and degrades to no stage line.
- **vLLM (#53)** would be another `Engine`: its own image, command, port (`internal_port`), health semantics and
  launch fields. The places that assume both engines use port 8080 (`resolve_llama_endpoint` callers) are the ones
  to parameterise then.

## Not verified without a GPU

- An actual Strata launch, first-run download, pack build, load and chat. Everything above was checked against the
  upstream source and with unit tests that mock Docker; no Strata container has run.
- The exact log format on a real first start. The stage parser follows `setup.py`'s `step()` / `download()` output
  and the server's startup prints.
- Behaviour without `memlock=-1`, and the RAM actually used under `LOW_RAM=on` with a container limit.
- The entrypoint script against a real 0.2.x image (setup in Control mode, then `serve/server.py`). It was checked
  against the upstream source and `sh -n`, and the catalogue dump against the real 0.2.x `setup.py` tables.

## Known limitations

- AMD: the image is chosen by hand (no gfx arch detection yet), nothing checks that it matches the card before setup, and a run config made by another image flavor on a shared data volume isn't detected.
- The vision encoder (mmproj) is always downloaded by Strata itself, into the volume.
- Strata's own web UI (`/`, `/settings`, `/load`, `/unload`) is reachable through the instance port, but llamaMan
  doesn't use or manage it. Its idle-unload feature is unused; llamaMan's sleep stops the container instead.
- Changing a setting that is recorded in the setup re-runs Strata's setup pass on the next start (the files are reused).
- A first start can take longer than an HTTP client's own timeout (Open WebUI and others). llamaMan keeps waiting up
  to the Strata load timeout, but the client may give up first. Pre-download, or launch once from the UI before serving.
- The catalogue (families, sizes, pinned revisions, file names) is a mirror of Strata's `setup.py`. A new upstream
  family or size needs a matching edit in `core/engines/strata.py`.

## Manual verification checklist (NVIDIA host)

Prerequisites: an NVIDIA driver 580+, a working `docker run --gpus all`, 64 GB RAM recommended, and about 150 GB
free disk.

1. **Build:** `git clone https://github.com/Niko1221/Strata && cd Strata && docker build -t strata .`. Optionally
   add `--build-arg CUDA_ARCHITECTURES=<your arch>`. Or, after step 2, Settings → Docker Images → *Manage Strata
   images* → **Pull repo & build latest** It builds for this node's GPU generations only.
2. **Enable:** turn on **Strata engine** in **Settings -> Node & limits** (no restart needed).
   - `GET /api/engines` shows strata `available: true`, with its models (12 in the built-in list).
   - Settings → Docker Images → *Manage Strata images* shows `strata:latest` as **local**.
3. **Gating:** on a node with neither an NVIDIA nor a ROCm GPU (or with GPU type Intel / Vulkan), Strata models
   aren't listed, and `POST /api/instances` for `/strata/qwen-IQ2_XS` returns 400 with the reason.
4. **Launch from the UI:** select `strata/qwen-IQ2_XS`.
   - The llama.cpp-only fields are hidden, the Strata section is shown, and Max Concurrent is locked at 1.
   - Set a 32g memory limit and check the below-64 GB warning appears; clear it again.
   - Launch.
5. **First run (container download):**
   - The instance card shows *setting up → downloading NN% → preparing pack → loading*.
   - The Logs button streams Strata's setup output.
   - The card turns **healthy**, and `docker inspect` shows `Ulimits: memlock -1`, the env vars and the `/data`
     volume.
6. **Chat:**
   - Through the Ollama proxy: `curl :42069/api/chat -d '{"model":"strata/qwen-IQ2_XS","messages":[...]}'`.
   - Through `/v1/chat/completions` on `:42069`, and directly on the instance port.
   - Also try `model: "qwen3.8-flash-next-iq2_xs"`.
   - Send two requests at once: the second queues (the card shows 1/1 active · 1 queued).
7. **Idle sleep and wake:**
   - Set Idle Timeout to 1 min (the cold-start warning shows). After a minute the instance is **sleeping** and its
     container is gone.
   - The next request wakes it (minutes) and is answered.
   - No setup pass in the log (no `=== Step` lines; `REINSTALL` absent from `docker inspect`).
8. **Settings change:**
   - Change the context to 65536 and restart.
   - `docker inspect` shows `REINSTALL=1`, and the log shows a setup pass without a download.
   - On the next restart, `REINSTALL` is absent again.
9. **Pre-download path:**
   - Pick another model (e.g. `strata/qwen-Q2_0`) and click *Pre-download with llamaMan*.
   - The Downloads tab shows the pinned-revision download.
   - Launching during the download is refused.
   - After it completes, launch: `docker inspect` shows `MODELS_DIR/strata/q2_0/Q2_0 → /models` and
     `GGUF_DIR=/models`, and the log shows no shard download (only the MTP layer and pack).
10. **Stop / remove:** stop the instance. The container is removed, and Remove clears the card.
11. **Restart llamaMan with a Strata instance running:**
    - It is re-attached (state restore), or adopted if the state was lost: delete it from `state.json` and restart.
    - The card shows the Strata badge and `strata/qwen-IQ2_XS`.
    - Requests still work.
12. **Bare-metal mode:**
    - Run llamaMan with `python app.py` (`LLAMAMAN_IN_DOCKER=false`) and repeat 4-6.
    - llamaMan reaches the published port on `LLAMA_HOST_ADDR`.
13. **Cluster:**
    - Add a peer that can't run Strata (no NVIDIA or ROCm GPU). Strata models appear for the capable node only when
      it's the Target node.
    - Launching on the capable peer from the other node's UI works.
14. **llama.cpp unaffected:** launch a GGUF model as before.
    - The command line (`docker inspect` Args) matches one from before the upgrade.
    - Presets saved before the upgrade load and launch unchanged.
