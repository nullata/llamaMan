# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""whisper.cpp's whisper-server: speech-to-text (#227).

One model (a single ggml-*.bin file) per container, like llama-server. It
runs on any node: the image built for the node's GPU, or the CPU image on a
node without one and for an instance launched CPU only. The CUDA image can't
start without a GPU attached (libcuda.so.1 comes from the NVIDIA runtime),
so CPU-only always means the CPU image and no GPU.

The images' entrypoints differ (`bash -c` on most, none on Vulkan), but
whisper-server is on the PATH in all of them, so it is the entrypoint here
and the flags are passed as a list.

The server takes uploads on one path. It is set to OpenAI's
/v1/audio/transcriptions, so clients can use an instance's own port; a
translation is the same request with translate=true. The model loads before
the server listens, and /health answers 200 once it is up. It handles one
request at a time (one lock); others wait. Never call its /load: a failed
load leaves /health broken, and a file that isn't a model kills the server.
"""

import os
import struct

from core.engines.base import Engine

IMAGE_REPO = "ghcr.io/ggml-org/whisper.cpp"
CPU_IMAGE = f"{IMAGE_REPO}:main"
# No ROCm image is published: AMD runs the Vulkan one.
GPU_IMAGES = {
    "cuda": f"{IMAGE_REPO}:main-cuda",
    "rocm": f"{IMAGE_REPO}:main-vulkan",
    "vulkan": f"{IMAGE_REPO}:main-vulkan",
    "intel": f"{IMAGE_REPO}:main-intel",
}
INFERENCE_PATH = "/v1/audio/transcriptions"
# whisper-server writes each upload and ffmpeg's WAV here, and keeps an upload
# ffmpeg can't read: in memory (tmpfs), so recordings stay off the disk and go
# when the container does.
TMP_DIR = "/tmp"


def _own_image(name: str) -> bool:
    return name in (CPU_IMAGE, *GPU_IMAGES.values())


# The spoken languages whisper.cpp knows (g_lang in its src/whisper.cpp). The
# server exits at startup on any other -l value.
LANGUAGES = frozenset((
    "en zh de es ru ko fr ja pt tr pl ca nl ar sv it id hi fi vi he uk el ms cs ro da hu ta "
    "no th ur hr bg lt la mi ml cy sk te fa lv bn sr az sl kn et mk br eu is hy ne mn bs kk "
    "sq sw gl mr pa si km sn yo so af oc ka be tg sd gu am yi lo uz fo ht ps tk nn mt sa lb "
    "my bo tl mg as tt haw ln ha ba jw su yue"
).split())


# Recommended models: whisper.cpp's own ggml files, multilingual, each also
# quantized (sizes as published).
RECOMMENDED_REPO = "ggerganov/whisper.cpp"
RECOMMENDED = (
    ("tiny", 77691713), ("tiny-q5_1", 32152673), ("tiny-q8_0", 43537433),
    ("base", 147951465), ("base-q5_1", 59707625), ("base-q8_0", 81768585),
    ("small", 487601967), ("small-q5_1", 190085487), ("small-q8_0", 264464607),
    ("medium", 1533763059), ("medium-q5_0", 539212467), ("medium-q8_0", 823369779),
    ("large-v3-turbo", 1624555275), ("large-v3-turbo-q5_0", 574041195),
    ("large-v3-turbo-q8_0", 874188075),
)

# A whisper model file starts with the "ggml" magic and whisper's settings:
# n_vocab, n_audio_ctx, n_audio_state, n_audio_head, n_audio_layer,
# n_text_ctx, n_text_state, n_text_head, n_text_layer, n_mels, ftype.
# Every whisper model has an audio context of 1500 and a text context of 448;
# large-v3 and turbo have 128 mel bands, the others 80. Other .bin files
# (PyTorch weights, pre-GGUF llama.cpp models with the same magic) don't.
_GGML_MAGIC = 0x67676D6C
_HEADER = struct.Struct("<I11i")


def is_whisper_model(path: str) -> bool:
    """Whether the file at `path` is a whisper.cpp model, by its header."""
    if not path or not path.lower().endswith(".bin"):
        return False
    try:
        with open(path, "rb") as f:
            head = f.read(_HEADER.size)
    except OSError:
        return False
    if len(head) < _HEADER.size:
        return False
    magic, _vocab, audio_ctx, _a, _b, _c, text_ctx, _d, _e, _f, n_mels, _ftype = _HEADER.unpack(head)
    return magic == _GGML_MAGIC and audio_ctx == 1500 and text_ctx == 448 and n_mels in (80, 128)


def node_cores() -> int:
    """CPU cores llamaman may use on this node."""
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def _vendor() -> str | None:
    from core.gpu import get_vendor
    return get_vendor()


def _recommended_state(m: dict) -> dict:
    """{downloaded, download} for a recommended model on this node: its file
    in the folder a download of it uses (api/engines._download_recommended),
    and its newest download. A file whose download hasn't finished is not a
    model yet."""
    from api.downloads import ACTIVE_DOWNLOAD_STATUSES, default_dest_path
    from core.state import downloads, downloads_lock
    with downloads_lock:
        mine = [dict(d) for d in downloads.values() if d.get("engine_model") == m["id"]]
    newest = max(mine, key=lambda d: d.get("started_at") or 0) if mine else None
    unfinished = bool(newest) and newest.get("status") in ACTIVE_DOWNLOAD_STATUSES
    path = os.path.join(default_dest_path(m["repo_id"], m["filename"]), m["filename"])
    return {"downloaded": not unfinished and os.path.isfile(path),
            "download": {"id": newest.get("id"), "status": newest.get("status")} if newest else None}


def _flag(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "on", "yes")
    return value is True or value == 1


class WhisperEngine(Engine):
    name = "whisper"
    label = "whisper.cpp"
    server_label = "whisper-server"
    internal_port = 8080
    capabilities = {
        "max_concurrency": 1,
        "supports_gpu_layers": False,
        "supports_spec_decoding": False,
        "supports_embeddings": False,
        "virtual_models": False,
    }
    option_keys = ("whisper_cpu_only", "whisper_threads", "whisper_language")
    launch_fields = frozenset({
        "memory_limit", "gpu_devices", "image",
        "idle_timeout_min", "max_concurrent", "max_queue_depth",
        "share_queue", "share_queue_group", "share_queue_fallback",
        "auto_restart_on_crash", "exclude_from_max_models",
        *option_keys,
    })

    # ---------------------------------------------------------------- options
    def parse_options(self, body: dict, model_path: str) -> tuple[dict, str | None]:
        raw = body.get("whisper_threads")
        if raw in (None, ""):
            threads = 0
        else:
            try:
                if isinstance(raw, bool) or float(raw) != int(float(raw)):
                    raise ValueError
                threads = int(float(raw))
            except (TypeError, ValueError):
                threads = -1
        if threads < 0:
            return {}, "whisper_threads must be a whole number, or 0 for half this node's cores"
        language = str(body.get("whisper_language") or "auto").strip().lower()
        if language != "auto" and language not in LANGUAGES:
            return {}, ("whisper_language must be 'auto' or a language code whisper knows "
                        "(en, de, fr, ...)")
        return {"whisper_cpu_only": _flag(body.get("whisper_cpu_only")),
                "whisper_threads": threads,
                "whisper_language": language}, None

    def _on_cpu(self, config: dict, vendor: str | None) -> bool:
        return _flag((config or {}).get("whisper_cpu_only")) or not vendor

    def _threads(self, config: dict) -> int:
        try:
            threads = int((config or {}).get("whisper_threads") or 0)
        except (TypeError, ValueError):
            threads = 0
        return threads if threads > 0 else max(1, node_cores() // 2)

    # ------------------------------------------------------------------ image
    def default_image(self) -> str:
        return GPU_IMAGES.get(_vendor() or "", CPU_IMAGE)

    def image(self, config: dict) -> str:
        # whisper.cpp's own images follow the node and CPU only, even when a
        # config names one (it records what it ran, and CPU only may have
        # changed since); another image is kept as chosen.
        chosen = ((config or {}).get("image") or "").strip()
        if chosen and not _own_image(chosen):
            return chosen
        return CPU_IMAGE if self._on_cpu(config, _vendor()) else self.default_image()

    def node_images(self) -> list[str]:
        return list(dict.fromkeys([self.default_image(), CPU_IMAGE]))

    # -------------------------------------------------------------- container
    def command(self, model_path: str, config: dict) -> list[str]:
        args = [
            "--host", "0.0.0.0",
            "--port", str(self.internal_port),
            "-m", model_path,
            "--inference-path", INFERENCE_PATH,
            # Any audio format: ffmpeg in the image turns it into WAV.
            "--convert", "--tmp-dir", TMP_DIR,
            "-l", str((config or {}).get("whisper_language") or "auto"),
            "-t", str(self._threads(config)),
        ]
        if self._on_cpu(config, _vendor()):
            args.append("--no-gpu")
        return args

    def volumes(self, model_path: str, config: dict) -> dict:
        from config import HOST_MODELS_DIR, MODELS_DIR
        return {HOST_MODELS_DIR: {"bind": MODELS_DIR, "mode": "ro"}}

    def container_spec(self, **kw) -> dict:
        kwargs = super().container_spec(**kw)
        kwargs["entrypoint"] = ["whisper-server"]
        kwargs["tmpfs"] = {TMP_DIR: ""}
        return kwargs

    def gpu_attachment(self, config: dict, vendor: str | None) -> str:
        return "none" if self._on_cpu(config, vendor) else "vendor"

    # ----------------------------------------------------------------- models
    # Its model files are listed in the library as "ggml" (when the header
    # says they are whisper models).
    model_files = {"*.bin": "ggml"}

    def file_model_id(self, path: str) -> str | None:
        return path if is_whisper_model(path) else None

    def file_kind(self, path: str) -> str | None:
        return "speech-to-text" if is_whisper_model(path) else None

    def recommended_models(self) -> list[dict]:
        return [{"id": f"ggml-{name}.bin", "label": name.replace("-q", " q"),
                 "repo_id": RECOMMENDED_REPO, "filename": f"ggml-{name}.bin", "size_bytes": size}
                for name, size in RECOMMENDED]

    def static_description(self) -> dict:
        return {**super().static_description(), "recommended": self.recommended_models(),
                "languages": sorted(LANGUAGES), "cpu_image": CPU_IMAGE}

    def describe(self, vendor: str | None) -> dict:
        # On a node, each recommended model says whether it is downloaded or
        # being downloaded (the launch form's models list).
        d = super().describe(vendor)
        d["recommended"] = [{**m, **_recommended_state(m)} for m in d["recommended"]]
        return d

    def model_memory(self, model_path: str, config: dict) -> int | None:
        if not model_path or not os.path.isfile(model_path):
            return None
        if self._on_cpu(config, _vendor()):
            return 0
        return os.path.getsize(model_path)

    def audio_upstream(self, task: str, fields: dict) -> tuple[str, dict]:
        # One upload path for both: a translation is a transcription with
        # translate=true, and a transcription never translates.
        fields = {k: v for k, v in fields.items() if k != "translate"}
        if task == "translations":
            fields["translate"] = "true"
        return INFERENCE_PATH, fields

    def web_ui_path(self, config: dict) -> str | None:
        # whisper-server's upload page, which posts to the inference path.
        return "/"

    def model_hint(self) -> str:
        return "whisper.cpp runs only whisper speech-to-text models (ggml-*.bin)"
