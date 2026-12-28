# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""The Engine interface: everything that differs between inference backends
when llamaman spawns, reaches and talks to a sibling container.

An engine is stateless - one module-level instance per backend, looked up by
name through core.engines.get_engine(). It answers questions from an instance
config; it never touches Docker itself. `container_spec()` returns the
containers.run(**kwargs) dict minus GPU attachment, and api/instances.py
resolves `gpu_attachment()` into devices with its host-side helpers (vendor
detection, render GIDs), so a spec can be built and compared in tests without
a Docker daemon.
"""

import json
import os

# llama.cpp-only launch fields and the values that mean "not used". An engine
# with an explicit launch_fields set rejects any of these that is set to
# something else (reject_unsupported_fields), so an API caller can't believe
# it configured e.g. GPU layers on an engine that ignores them. Dependent
# fields (spec_type, mmproj_path, dry_multiplier, ...) are not listed: they
# only take effect when their switch is on, and the switch is listed.
LLAMACPP_ONLY_FIELDS = {
    "n_gpu_layers": (-1, "-1"),
    "n_cpu_moe_layers": (0, "0"),
    "threads": (0, "0"),
    "threads_batch": (0, "0"),
    "parallel": (0, "0"),
    "batch_size": (0, "0"),
    "ubatch_size": (0, "0"),
    "extra_args": (),
    "spec_enabled": (),
    "mmproj_enabled": (),
    "split_mode": ("layer",),
    "tensor_split": (),
    "flash_attn": ("auto",),
    "reasoning_format": ("auto",),
    "load_mode": ("auto",),
    "kv_unified": ("auto",),
    "loop_count": (),
    "cache_type_k": ("f16",),
    "cache_type_v": ("f16",),
    "dry_enabled": (),
    "embedding_model": (),
    # Default on; Strata always serves its own page, so either value is fine.
    "webui_enabled": (True,),
}


def _is_unset(value, defaults) -> bool:
    if value is None or value is False:
        return True
    if isinstance(value, str):
        value = value.strip().lower()
        if value == "":
            return True
    return value in defaults


class Engine:
    # Registry key, stored as config["engine"] / preset["engine"].
    name = ""
    # Human-readable name for the UI.
    label = ""
    # What the UI calls the server in the container ("llama-server"); empty
    # means the label.
    server_label = ""
    # Port the server listens on inside its container. Also the port published
    # on the host (bare-metal) and the one reached by container name (Docker).
    internal_port = 8080
    # ctx_size used when nothing (request, preset) says otherwise.
    default_ctx_size = 4096

    # What the engine can do. Read by the API (validation), the UI (which
    # fields to show) and the cluster snapshot (which nodes can launch it).
    #   max_concurrency        0 = no engine-imposed cap; N = requests the
    #                          server can run at once (the gate is forced to N)
    #   supports_gpu_layers    --n-gpu-layers style partial offload
    #   supports_spec_decoding draft-model speculative decoding
    #   supports_embeddings    can be launched as an embedding model
    #   virtual_models         models are a fixed catalogue, not files on disk
    #   single_instance_per_model  one live instance per model per node
    capabilities = {
        "max_concurrency": 0,
        "supports_gpu_layers": False,
        "supports_spec_decoding": False,
        "supports_embeddings": False,
        "virtual_models": False,
    }

    # Launch-form fields this engine reads. None means "every field" (the
    # llama.cpp form as it has always been). An engine that lists fields gets
    # every other llama.cpp-specific field rejected by the API when set to a
    # non-default value - see core.engines.reject_unsupported_fields.
    launch_fields: frozenset | None = None

    # Engine-specific launch fields, stored in the instance config and the
    # preset under these keys (validated by parse_options).
    option_keys: tuple = ()

    def owns_model_path(self, model_path: str | None) -> bool:
        """True when model_path is one of this engine's virtual models, so a
        request naming it runs on this engine without an explicit engine."""
        return False

    def parse_options(self, body: dict, model_path: str) -> tuple[dict, str | None]:
        """Validate the option_keys fields of an API body: (options, error)."""
        return {}, None

    def thinking_levels(self, model_path: str | None) -> tuple | None:
        """The Thinking levels of a model that has its own, besides off; None
        for the usual low, medium and high (core/thinking.py)."""
        return None

    def reads_field(self, key: str) -> bool:
        """Whether a launch / preset body's `key` means anything to this
        engine (an engine without a field list reads them all)."""
        return self.launch_fields is None or key in self.launch_fields

    def reject_unsupported_fields(self, body: dict) -> str | None:
        """An error naming the llama.cpp-only fields a body sets that this
        engine would ignore, or None."""
        if self.launch_fields is None:
            return None
        bad = sorted(k for k, defaults in LLAMACPP_ONLY_FIELDS.items()
                     if k not in self.launch_fields and not _is_unset(body.get(k), defaults))
        if not bad:
            return None
        return f"{self.label} does not support: {', '.join(bad)}"

    def max_concurrency_for(self, config: dict, model_path: str | None = None) -> int:
        """Requests this engine runs at once for this model and config. 0 = no cap."""
        return int(self.capabilities.get("max_concurrency") or 0)

    def enforce_capabilities(self, config: dict, model_path: str | None = None) -> dict:
        """Clamp a config (instance or preset) to what the engine can do, in
        place. Returns it for chaining."""
        cap = self.max_concurrency_for(config, model_path)
        if cap > 0:
            try:
                mc = int(config.get("max_concurrent") or 0)
            except (TypeError, ValueError):
                mc = 0
            if mc <= 0 or mc > cap:
                config["max_concurrent"] = cap
        if not self.capabilities.get("supports_embeddings") and config.get("embedding_model"):
            config["embedding_model"] = False
        if not self.capabilities.get("supports_spec_decoding") and config.get("spec_enabled"):
            config["spec_enabled"] = False
        return config

    # ------------------------------------------------------------------ image
    def default_image(self) -> str:
        raise NotImplementedError

    def image(self, config: dict) -> str:
        return (config.get("image") or "").strip() or self.default_image()

    def node_images(self) -> list[str]:
        """The images this node's launches of the engine can use, the default
        first (Docker Images offers them before any is pulled)."""
        return [self.default_image()]

    def image_support(self) -> tuple[bool, str]:
        """(does the Docker Images tab list and pull this engine's images on
        this node, the reason when it doesn't)."""
        return True, ""

    def on_image_changed(self) -> None:
        """An image was pulled or deleted on this node: the engine may now
        have another image to launch by default."""

    def image_missing_message(self, image_name: str) -> str:
        return (f"Docker image '{image_name}' not found. Pull it in the Docker Images tab, "
                f"or run: docker pull {image_name}")

    # --------------------------------------------------------------- container
    def command(self, model_path: str, config: dict) -> list[str]:
        """Arguments passed to the image's entrypoint."""
        return []

    def environment(self, model_path: str, config: dict) -> dict:
        return {}

    def volumes(self, model_path: str, config: dict) -> dict:
        return {}

    def ulimits(self, config: dict) -> list:
        return []

    def gpu_attachment(self, config: dict, vendor: str | None) -> str:
        """How api/instances should attach GPUs:
        'none'   - no devices (CPU only)
        'vendor' - whatever the detected vendor needs (CUDA device_requests,
                   ROCm /dev/kfd+/dev/dri, Intel/Vulkan /dev/dri)
        'nvidia' - CUDA device_requests regardless of the detected vendor
        """
        return "vendor"

    def container_spec(self, *, inst_id: str, container_name: str,
                       model_path: str, server_port: int, config: dict) -> dict:
        """containers.run(**kwargs) for this instance, without GPU devices."""
        from core.self_container import llama_network

        kwargs = dict(
            image=self.image(config),
            # None, not [], for an entrypoint that takes no arguments.
            command=self.command(model_path, config) or None,
            name=container_name,
            network=llama_network(),
            volumes=self.volumes(model_path, config),
            ports={self.internal_port: server_port},
            detach=True,
            labels={
                "llamaman.instance_id": inst_id,
                "llamaman.model_path": model_path,
                "llamaman.port": str(server_port),
                "llamaman.config": json.dumps(config),
            },
        )
        memory_limit = config.get("memory_limit")
        if memory_limit:
            kwargs["mem_limit"] = memory_limit
        env = self.environment(model_path, config)
        if env:
            kwargs["environment"] = env
        ulimits = self.ulimits(config)
        if ulimits:
            kwargs["ulimits"] = ulimits
        return kwargs

    # --------------------------------------------------------------- readiness
    def load_timeout(self) -> int:
        """Seconds to wait for a freshly started container to become ready."""
        from core.runtime_settings import model_load_timeout
        return model_load_timeout()

    def on_ready(self, inst: dict) -> None:
        """Called when an instance of this engine first reports healthy."""

    def load_stage(self, inst: dict) -> dict | None:
        """While starting: {"stage", "detail", "percent"} for the instance
        card, or None when the engine can't tell."""
        return None

    # ------------------------------------------------------------------ models
    def display_name(self, model_path: str) -> str:
        """The instance card's model name."""
        from pathlib import Path
        return Path(model_path).name

    def virtual_models(self) -> list[dict]:
        """Model-library entries (api/models.discover_models shape plus
        engine-specific keys) for an engine whose models aren't files."""
        return []

    def model_metadata(self, model_path: str) -> dict:
        """GGUF-header-shaped metadata for a virtual model, so the Ollama
        /api/show, /api/tags and /api/ps builders need no special case."""
        return {}

    def canonical_model_path(self, name: str) -> str | None:
        """A virtual model's path from its id or path, or None."""
        return None

    def file_model_id(self, path: str) -> str | None:
        """The model id of a local file this engine can run (e.g. a
        downloaded Strata shard), or None."""
        return None

    # Model files besides GGUFs this engine may claim, {glob: library type}
    # (whisper.cpp: {"*.bin": "ggml"}). The library lists such a file only
    # when file_model_id claims it.
    model_files: dict = {}

    def file_kind(self, path: str) -> str | None:
        """What a model file this engine claims holds, one of
        core.engines.FOLDER_KINDS, or None for text."""
        return None

    def recommended_models(self) -> list[dict]:
        """Single model files the engine suggests, each {"id", "label",
        "repo_id", "filename", "size_bytes"}; /api/engines/<engine>/download
        fetches one by id. Engines with virtual models list theirs there."""
        return []

    def is_companion_file(self, path: str) -> bool:
        """A file that comes with one of this engine's models but is not a
        model of its own (kept out of the library)."""
        return False

    # File-name patterns ("*.onnx") that mark a folder as maybe one of this
    # engine's models when it has no config.json (the library lists every
    # folder holding one). folder_kind decides whether it is.
    folder_markers: tuple = ()

    def folder_kind(self, path: str) -> str | None:
        """What the model folder at `path` holds when this engine can run it,
        one of core.engines.FOLDER_KINDS ("text", "speech-to-text",
        "text-to-speech"), or None when it can't."""
        return None

    def is_companion_folder(self, path: str) -> bool:
        """A folder this engine keeps for its models (one its setup writes
        into) that holds no model folder of its own, whatever is in it."""
        return False

    def repo_download_files(self, names: list[str]) -> list[str] | None:
        """Which of a repo's files (paths in the repo) a whole-repo download
        for this engine fetches; None fetches every file. One filter for every
        engine would drop files some need: speech models ship model.bin and
        ONNX, not safetensors (#206)."""
        return None

    def model_memory(self, model_path: str, config: dict) -> int | None:
        """Bytes of GPU memory the model's weights need when it's launched with
        this config, or None when unknown. A sleeping model is woken early
        only if this fits the free VRAM (#206). The default: a model file's
        size, or its share when only some layers go on the GPU; a model
        folder's weight files."""
        from api.models import estimate_model_vram, folder_weight_bytes, get_cached_gguf_metadata
        if not model_path:
            return None
        if os.path.isdir(model_path):
            return folder_weight_bytes(model_path)
        if not os.path.isfile(model_path):
            return None
        meta = get_cached_gguf_metadata(model_path) or {}
        arch = meta.get("general.architecture")
        return estimate_model_vram(os.path.getsize(model_path), int((config or {}).get("n_gpu_layers", -1)),
                                   int(meta.get(f"{arch}.block_count") or 0) or None)

    def download_plan(self, model_path: str) -> dict | None:
        """How llamaman's downloader can pre-fetch this model's files:
        {"repo_id", "filename", "revision", "dest_path"}, or None."""
        return None

    def launch_blocker(self, model_path: str) -> str | None:
        """A reason this model can't be launched right now, or None."""
        return None

    # The server checks the Host / Origin a browser sends against a list
    # (Strata without an API key): UI launches record the host the browser
    # used (config["web_hosts"]) so the engine can allow it.
    records_web_hosts = False

    def web_ui_path(self, config: dict) -> str | None:
        """The path of the engine's own browser page on an instance's port,
        or None when it has none worth linking."""
        return None

    def image_input_enabled(self, body: dict) -> bool | None:
        """Whether a launch/preset body turns this engine's own image input
        on, for engines that don't use llama.cpp's mmproj; None = mmproj."""
        return None

    def served_model_names(self, model_path: str) -> list[str]:
        """Lowercase names a request's `model` field may carry for this
        instance, beyond the llamaman-wide filename rules."""
        return []

    def audio_upstream(self, task: str, fields: dict) -> tuple[str, dict]:
        """Where an audio request ("transcriptions" or "translations") goes on
        this engine's server, and the form fields it sends besides the file."""
        return f"/v1/audio/{task}", dict(fields)

    def upstream_model_name(self, model_path: str) -> str | None:
        """The `model` a request forwarded to this engine's server must carry,
        or None when the server takes any name (llama-server)."""
        return None

    # ------------------------------------------------------------ availability
    def availability(self, vendor: str | None) -> tuple[bool, str]:
        """(can this node launch it, reason when it can't)."""
        return True, ""

    def model_hint(self) -> str:
        """What the launch form says when the selected model isn't one this
        engine runs."""
        return f"{self.label} can't run this model"

    def static_description(self) -> dict:
        """What the UI needs to show this engine that doesn't depend on the
        node: the page gets it for every engine when it loads, so labels and
        badges never name an engine (#206)."""
        from core.engines import DEFAULT_ENGINE
        return {
            "name": self.name,
            "label": self.label,
            "default": self.name == DEFAULT_ENGINE,
            "server_label": self.server_label or self.label,
            "capabilities": dict(self.capabilities),
            "launch_fields": sorted(self.launch_fields) if self.launch_fields is not None else None,
            "option_keys": list(self.option_keys),
            "model_hint": self.model_hint(),
        }

    def describe(self, vendor: str | None) -> dict:
        """JSON-able summary for the API, the UI and the cluster snapshot:
        the static description plus this node's availability and image."""
        ok, reason = self.availability(vendor)
        try:
            image = self.default_image()
        except NotImplementedError:
            image = ""
        return {**self.static_description(), "available": ok, "reason": reason, "image": image}
