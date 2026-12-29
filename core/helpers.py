# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

import json
import os
import re
import shlex
import signal
import socket
import subprocess
import time


_MODEL_FILE_EXTENSIONS = (".gguf", ".strata", ".bin")


def model_name_from_path(path: str) -> str:
    """Derive a lowercase model name from a path: a model file's name
    without .gguf / .strata / .bin (whisper.cpp), or a folder model's whole
    name.

    An engine's virtual model (e.g. /strata/qwen-IQ2_XS) is named by its
    model id instead ("strata/qwen-iq2_xs"): its "stem" alone would read like
    a GGUF filename and could shadow or be shadowed by one."""
    from core.engines import ENGINES, engine_for_path
    owner = engine_for_path(path)
    if owner:
        return ENGINES[owner].display_name(path).lower()
    # Only a model file's own extension is dropped: a folder model keeps its
    # dots (Qwen2.5-7B-Instruct, not qwen2), #206. String work only, no stat:
    # this runs over the whole library (#185).
    base = os.path.basename(path.rstrip("/")).lower()
    for ext in _MODEL_FILE_EXTENSIONS:
        if base.endswith(ext) and len(base) > len(ext):
            return base[:-len(ext)]
    return base


def model_names_from_path(path: str) -> tuple[str, ...]:
    """The lowercase names a model answers to exactly: its name
    (model_name_from_path) and, for a model file, its file name with the
    extension - as people type it, and as a node on 2.6.1.8 lists another
    node's whisper.cpp model (ggml-base.bin). An engine's virtual model
    answers to its model id only."""
    from core.engines import engine_for_path
    name = model_name_from_path(path)
    if engine_for_path(path):
        return (name,)
    base = os.path.basename(path.rstrip("/")).lower()
    return (name,) if base == name else (name, base)


_SPLIT_PART_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def is_later_split_part(path: str | None) -> bool:
    """True for part 2 or later of a split GGUF (…-00002-of-00003.gguf). Only
    part 1 is launched; llama.cpp and Strata load the rest with it."""
    m = _SPLIT_PART_RE.search(os.path.basename(path or ""))
    return bool(m) and int(m.group(1)) > 1


def preset_path_for(model_path: str, config: dict | None) -> str:
    """The path an instance's settings are saved under. A Strata instance runs
    under its model id (e.g. /strata/qwen-IQ3_S) but its preset belongs to the
    GGUF it was launched from (config.engine_source_path), the file the launch
    form and Model settings edit (#163)."""
    return ((config or {}).get("engine_source_path") or "").strip() or model_path


def normalize_flash_attn(value) -> str:
    """Coerce any accepted flash_attn input to llama.cpp's tri-state string.

    llama.cpp switched --flash-attn from a bare boolean flag to a valued flag
    ('on'|'off'|'auto', default 'auto'). We accept:
      - the new strings ('on'/'off'/'auto'), case- and whitespace-tolerant
      - legacy bools from configs/presets saved before the tri-state rollout,
        mapped True -> 'on' and False -> 'off' so behavior is preserved (the
        old code emitted a bare --flash-attn only when True, which under the
        old semantics meant "force on"; False meant "force off")
      - anything else (None, empty, garbage) -> 'auto', which mirrors the
        server's own default when the flag is omitted.
    """
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, str):
        s = value.strip().lower()
        if s in ("on", "off", "auto"):
            return s
    return "auto"


_REASONING_FORMAT_VALUES = ("auto", "none", "deepseek", "deepseek-legacy")


def normalize_reasoning_format(value) -> str:
    """Coerce any --reasoning-format input to the exact string llama-server
    accepts (none|auto|deepseek|deepseek-legacy).

    Anything unknown / missing / non-string falls back to 'auto' - that's
    llama.cpp's own default when the flag is absent, so a corrupt or legacy
    preset value cannot make the server refuse to start. Case- and
    whitespace-tolerant, same contract as normalize_flash_attn.
    """
    if isinstance(value, str):
        s = value.strip().lower()
        if s in _REASONING_FORMAT_VALUES:
            return s
    return "auto"


_KV_UNIFIED_FLAGS = ("-kvu", "--kv-unified", "-no-kvu", "--no-kv-unified")


def normalize_kv_unified(value) -> str:
    """Coerce a kv_unified input to 'auto' | 'on' | 'off'.

    'auto' omits the flag, so llama.cpp decides (it turns unified on when the
    slot count is auto, i.e. no --parallel). Anything unknown folds to 'auto'."""
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, str):
        s = value.strip().lower()
        if s in ("auto", "on", "off"):
            return s
    return "auto"


_LOAD_MODE_VALUES = ("auto", "none", "mmap", "mlock", "mmap+mlock", "dio")


def normalize_load_mode(value) -> str:
    """Coerce any --load-mode input to the exact string llama-server accepts
    (auto|none|mmap|mlock|mmap+mlock|dio).

    Anything unknown / missing / non-string falls back to 'auto' - that's
    llama.cpp's own default when the flag is absent, so a corrupt or legacy
    preset value cannot make the server refuse to start (its arg parser
    throws on invalid values). Case- and whitespace-tolerant, same contract
    as normalize_reasoning_format.
    """
    if isinstance(value, str):
        s = value.strip().lower()
        if s in _LOAD_MODE_VALUES:
            return s
    return "auto"


def excluded_from_max_models(config: dict | None) -> bool:
    """Whether an instance (or preset, or launch body) stays out of
    LLAMAMAN_MAX_MODELS: not counted, never evicted. Its own toggle; configs
    saved before the toggle existed follow embedding_model, which was the
    only way to exclude a model then."""
    config = config or {}
    if "exclude_from_max_models" in config:
        return bool(config["exclude_from_max_models"])
    return bool(config.get("embedding_model"))


def request_local_worker(url, *, method="POST", json=None, data=None,
                         headers=None, stream=False):
    """Send an HTTP request to a local llama-server with bounded connect
    retries. Returns the requests.Response on success; raises the last
    connection error after 3 failed attempts.

    Read timeouts are NOT retried. A ReadTimeout means llama-server accepted
    the request and is generating - it keeps grinding on the original even
    after we close the socket, so a retry just enqueues a second copy of the
    same prompt while the first burns compute uselessly in the background.
    ConnectionError / ConnectionRefused are the only failures that mean
    "server isn't accepting yet, try again" - which is the brief window
    right after a model starts up.
    """
    import requests as _requests
    from core.runtime_settings import request_timeout
    last_err = None
    for _ in range(3):
        try:
            return _requests.request(
                method=method, url=url,
                json=json, data=data, headers=headers,
                stream=stream, timeout=request_timeout(),
            )
        except (_requests.ConnectionError, ConnectionRefusedError) as e:
            last_err = e
            time.sleep(2)
    raise last_err


def _streams_to_eof(resp) -> bool:
    """True for a response body that has neither chunked framing nor a
    length - it just streams until the server closes the connection
    (Strata's HTTP/1.0 SSE). requests' iter_content(chunk_size=None) reads
    such a body to EOF before yielding anything, i.e. it buffers the whole
    stream. llama-server answers chunked, so it never takes this path."""
    if "chunked" in (resp.headers.get("Transfer-Encoding") or "").lower():
        return False
    if resp.headers.get("Content-Length"):
        return False
    # Only a real urllib3 body (not a test double or a custom adapter).
    from urllib3.response import HTTPResponse
    return isinstance(resp.raw, HTTPResponse)


def iter_response_chunks(resp):
    """resp.iter_content(chunk_size=None), except that a body streamed to EOF
    is yielded as it arrives instead of all at once (see _streams_to_eof)."""
    if not _streams_to_eof(resp):
        yield from resp.iter_content(chunk_size=None)
        return
    while True:
        data = resp.raw.read1(65536, decode_content=True)
        if not data or not isinstance(data, (bytes, bytearray)):
            return
        yield data


def iter_response_lines(resp):
    """resp.iter_lines(decode_unicode=True), except that a body streamed to
    EOF is split into lines as it arrives (iter_lines reads 512-byte blocks,
    which holds back short SSE events until 512 bytes have accumulated)."""
    if not _streams_to_eof(resp):
        yield from resp.iter_lines(decode_unicode=True)
        return
    import codecs
    decoder = codecs.getincrementaldecoder(resp.encoding or "utf-8")(errors="replace")
    pending = ""
    for data in iter_response_chunks(resp):
        pending += decoder.decode(data)
        *lines, pending = pending.split("\n")
        for line in lines:
            yield line.rstrip("\r")
    pending += decoder.decode(b"", final=True)
    if pending:
        yield pending.rstrip("\r")


def format_size(size_bytes: int) -> str:
    if size_bytes >= 1024**3:
        return f"{size_bytes / (1024**3):.1f} GB"
    return f"{size_bytes / (1024**2):.0f} MB"


def public_dict(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def resolve_llama_endpoint(container_name: str, published_port: int) -> tuple[str, int]:
    """Return the (host, port) llamaman uses to reach a spawned llama-server.

    Containerized llamaman shares the Docker network with the sibling
    container and reaches it by name on the fixed in-container port. Bare-metal
    llamaman reaches it via the host where the container's port is published.
    """
    from config import IN_DOCKER, LLAMA_CONTAINER_PORT, LLAMA_HOST_ADDR
    if IN_DOCKER:
        return container_name, LLAMA_CONTAINER_PORT
    return LLAMA_HOST_ADDR, published_port


def cleanup_download_files(dest_path: str, names: set[str]) -> None:
    """Delete a download's own files (`names`, relative to `dest_path`), then
    any folders that leaves empty, up to and including dest_path. Never the
    whole folder: other downloads may have files in it. Guarded to stay inside
    MODELS_DIR."""
    from config import MODELS_DIR
    real_models = os.path.realpath(MODELS_DIR)
    real_dest = os.path.realpath(dest_path)
    if not real_dest.startswith(real_models + os.sep):
        return  # never delete outside (or all of) the models dir

    folders = {real_dest}
    for name in names:
        path = os.path.realpath(os.path.join(real_dest, name))
        if not path.startswith(real_dest + os.sep):
            continue
        try:
            os.remove(path)
        except OSError:
            pass
        parent = os.path.dirname(path)
        while parent.startswith(real_dest + os.sep):
            folders.add(parent)
            parent = os.path.dirname(parent)

    for folder in sorted(folders, key=len, reverse=True):
        try:
            os.rmdir(folder)  # only succeeds when empty
        except OSError:
            pass


def build_llama_cmd(model_path: str, port: int, config: dict) -> list[str]:
    """Build the argument list passed to the llama-server container.

    The container already has llama-server as its entrypoint, so we only
    supply the flags (no binary path prefix).
    """
    cmd = [
        "--model", model_path,
        "--host", "0.0.0.0",
        "--port", str(port),
        "--n-gpu-layers", str(config.get("n_gpu_layers", -1)),
        "--ctx-size", str(config.get("ctx_size", 4096)),
    ]
    # MoE expert offload to CPU. Sentinel int (0 off, -1 all-on-CPU, N>0 = first
    # N layers). -1 emits --cpu-moe (blanket regex override for every layer's
    # expert-FFN tensors); N>0 emits --n-cpu-moe N (per-layer overrides for the
    # first N layers only). Inert on dense models: llama.cpp silently ignores
    # tensor_buft_overrides whose regex matches no tensor.
    n_cpu_moe = int(config.get("n_cpu_moe_layers", 0) or 0)
    if n_cpu_moe == -1:
        cmd += ["--cpu-moe"]
    elif n_cpu_moe > 0:
        cmd += ["--n-cpu-moe", str(n_cpu_moe)]
    if config.get("threads"):
        cmd += ["--threads", str(int(config["threads"]))]
    # --threads-batch controls the CPU threads used during batch/prompt
    # processing. Defaults to the value of --threads when absent, so we only
    # emit when the user set it explicitly - leaving blank falls back to
    # llama-server's own default (== threads) rather than us second-guessing.
    if config.get("threads_batch"):
        cmd += ["--threads-batch", str(int(config["threads_batch"]))]
    if config.get("parallel"):
        cmd += ["--parallel", str(int(config["parallel"]))]
    # One KV buffer shared by all slots (on) or one per slot (off). 'auto'
    # leaves it to llama.cpp. A kv-unified flag in extra_args wins.
    kv_unified = normalize_kv_unified(config.get("kv_unified"))
    if kv_unified != "auto" and not set(_KV_UNIFIED_FLAGS) & set(str(config.get("extra_args") or "").split()):
        cmd += ["--kv-unified" if kv_unified == "on" else "--no-kv-unified"]
    # Logical / physical batch sizes. Blank = llama-server's defaults (2048 /
    # 512). A decision model needs a question and its options in one batch,
    # and a non-causal (BERT-style) one its whole input in one micro-batch.
    if config.get("batch_size"):
        cmd += ["--batch-size", str(int(config["batch_size"]))]
    if config.get("ubatch_size"):
        cmd += ["--ubatch-size", str(int(config["ubatch_size"]))]
    if config.get("embedding_model"):
        cmd += ["--embeddings"]
    # Only an explicit False: configs from before the toggle keep the web UI,
    # and a --no-webui typed into extra_args is not doubled.
    if config.get("webui_enabled") is False and "--no-webui" not in str(config.get("extra_args") or "").split():
        cmd += ["--no-webui"]
    # Multi-GPU placement. All three llama.cpp modes are exposed and emitted
    # literally: none (single GPU only, ignores --tensor-split), layer (splits
    # whole layers - llama.cpp's own default when no flag is passed), row
    # (splits tensor rows, needs fast interconnect like NVLink). tensor_split
    # is passed through as-is because llama.cpp normalizes it internally, so
    # "24,16" == "3,2" == "0.6,0.4". An empty split_mode (from a preset saved
    # before this feature existed) is treated as "layer" so behavior matches
    # llama.cpp's pre-flag default.
    split_mode = (config.get("split_mode") or "").strip().lower() or "layer"
    if split_mode in ("none", "layer", "row"):
        cmd += ["--split-mode", split_mode]
    tensor_split = (config.get("tensor_split") or "").strip()
    if tensor_split:
        cmd += ["--tensor-split", tensor_split]
    # Flash Attention + KV cache quantization. As of the tri-state llama.cpp
    # rollout --flash-attn takes a value ('on'|'off'|'auto', default 'auto'),
    # so a bare --flash-attn now swallows the next arg instead of enabling
    # anything. Emit the value explicitly for 'on'/'off' and omit the flag
    # entirely for 'auto' (which is llama.cpp's own default when the flag is
    # absent) - that keeps the command line quiet for the common case.
    #
    # Cache types map to --cache-type-k / --cache-type-v. Only emit cache-type
    # flags when the user picked a non-default value (llama.cpp's own default
    # is f16 for both), and only from a whitelist of the types llama-server
    # actually accepts - a corrupt/hand-crafted value would otherwise make the
    # server refuse to start with an opaque error. NB: llama-server itself
    # enforces "quantized V cache requires --flash-attn" and will throw on
    # startup if that combination is passed; the UI grey-out prevents it, but
    # we deliberately don't second-guess here so API callers see the real
    # error message rather than a silently-dropped flag.
    flash_attn = normalize_flash_attn(config.get("flash_attn"))
    if flash_attn in ("on", "off"):
        cmd += ["--flash-attn", flash_attn]
    # Reasoning format. Maps to llama-server --reasoning-format
    # (none|auto|deepseek|deepseek-legacy, default auto). 'auto' matches
    # llama.cpp's own default when the flag is absent, so omit it for the
    # common case to keep the command line quiet. Only emit values from the
    # whitelist llama-server actually accepts - a hand-crafted / corrupt
    # value would make the server refuse to start with an opaque error.
    _ALLOWED_REASONING_FORMATS = {"none", "deepseek", "deepseek-legacy"}
    reasoning_format = (config.get("reasoning_format") or "").strip().lower()
    if reasoning_format in _ALLOWED_REASONING_FORMATS:
        cmd += ["--reasoning-format", reasoning_format]
    # DRY (Don't Repeat Yourself) sampler. Only emit when the user's toggle is
    # on AND multiplier > 0 - llama.cpp treats multiplier=0 as disabled, so
    # emitting the flags with a zero multiplier would be noisy no-ops.
    # Companion flags (--dry-base / --dry-allowed-length / --dry-penalty-last-n)
    # only ride along when the main flag is emitted; skipping them individually
    # falls back to llama.cpp's own defaults so we don't hard-code numbers that
    # may drift across versions. See core/dry_sampling.py for the value contract.
    from core.dry_sampling import dry_enabled
    if dry_enabled(config):
        try:
            cmd += ["--dry-multiplier", f"{float(config['dry_multiplier']):g}"]
        except (TypeError, ValueError, KeyError):
            pass
        base = config.get("dry_base")
        if base not in (None, ""):
            try:
                cmd += ["--dry-base", f"{float(base):g}"]
            except (TypeError, ValueError):
                pass
        allowed_length = config.get("dry_allowed_length")
        if allowed_length not in (None, ""):
            try:
                cmd += ["--dry-allowed-length", str(int(allowed_length))]
            except (TypeError, ValueError):
                pass
        penalty_last_n = config.get("dry_penalty_last_n")
        if penalty_last_n not in (None, ""):
            try:
                v = int(penalty_last_n)
                # Guard against negative slipping through from a corrupt
                # preset - llama.cpp's CLI throws on those, so the container
                # would die at startup with an opaque error otherwise.
                if v >= 0:
                    cmd += ["--dry-penalty-last-n", str(v)]
            except (TypeError, ValueError):
                pass
    _ALLOWED_CACHE_TYPES = {"f32", "f16", "bf16", "q8_0", "q4_0", "q4_1",
                            "iq4_nl", "q5_0", "q5_1"}
    cache_type_k = (config.get("cache_type_k") or "").strip().lower()
    if cache_type_k and cache_type_k != "f16" and cache_type_k in _ALLOWED_CACHE_TYPES:
        cmd += ["--cache-type-k", cache_type_k]
    cache_type_v = (config.get("cache_type_v") or "").strip().lower()
    if cache_type_v and cache_type_v != "f16" and cache_type_v in _ALLOWED_CACHE_TYPES:
        cmd += ["--cache-type-v", cache_type_v]
    # Model loading mode. Maps to llama-server --load-mode
    # (auto|none|mmap|mlock|mmap+mlock|dio, default auto) — the successor to
    # the now-deprecated --mlock / --mmap / --no-mmap / --direct-io flags.
    # 'auto' matches llama.cpp's own default when the flag is absent, so omit
    # it for the common case to keep the command line quiet. Only emit values
    # from the whitelist llama-server accepts - its arg parser throws on
    # invalid values, so a corrupt preset would otherwise kill the container
    # at startup with an opaque error. NB: normalize_load_mode is applied at
    # the API boundary too; re-normalizing here defends against configs that
    # predate the field or were hand-crafted into storage.
    load_mode = normalize_load_mode(config.get("load_mode"))
    if load_mode != "auto":
        cmd += ["--load-mode", load_mode]
    # When this instance opts into a queue-group alias, also tell llama-server
    # to advertise itself under that name (--alias). Two effects: clients
    # hitting THIS instance's port directly see the group name in /v1/models
    # and chat responses; and the alias plumbing stays honest end-to-end
    # rather than being a cluster-router-only fiction.
    alias = (config.get("share_queue_group") or "").strip()
    if alias:
        cmd += ["--alias", alias]
    if config.get("spec_enabled"):
        from core.spec_decoding import DEFAULT_SPEC_TYPE
        spec_type = (config.get("spec_type") or DEFAULT_SPEC_TYPE).strip() or DEFAULT_SPEC_TYPE
        draft_model = (config.get("spec_draft_model") or "").strip()
        # All spec types draft from -md when one is set. draft-mtp is the only
        # one where it's optional (falls back to the main model's MTP heads
        # when absent); draft-simple / draft-dflash / draft-dspark / draft-eagle3
        # all need a drafter checkpoint of the appropriate format.
        if draft_model:
            cmd += ["--model-draft", draft_model]
        cmd += ["--spec-type", spec_type]
        try:
            n_max = int(config.get("spec_draft_n_max") or 0)
        except (TypeError, ValueError):
            n_max = 0
        if n_max > 0:
            cmd += ["--spec-draft-n-max", str(n_max)]
        # Advanced spec-decoding knobs. Emit only when a value is set so an
        # empty field falls through to llama-server's own defaults (which
        # drift across versions - hard-coding them here would silently
        # override future improvements). parse_spec_config validates ranges
        # at the boundary, so we trust the config values here.
        n_min = config.get("spec_draft_n_min")
        if n_min not in (None, ""):
            try:
                cmd += ["--spec-draft-n-min", str(int(n_min))]
            except (TypeError, ValueError):
                pass
        p_split = config.get("spec_draft_p_split")
        if p_split not in (None, ""):
            try:
                cmd += ["--spec-draft-p-split", str(float(p_split))]
            except (TypeError, ValueError):
                pass
        p_min = config.get("spec_draft_p_min")
        if p_min not in (None, ""):
            try:
                cmd += ["--spec-draft-p-min", str(float(p_min))]
            except (TypeError, ValueError):
                pass
    if config.get("mmproj_enabled"):
        mmproj_path = (config.get("mmproj_path") or "").strip()
        if mmproj_path:
            cmd += ["--mmproj", mmproj_path]
            # Projector GPU offload. llama.cpp's default is enabled
            # (--mmproj-offload / --no-mmproj-offload boolean pair, no
            # values), so emit NOTHING when true - byte-identical CLI for
            # every existing config - and only pass --no-mmproj-offload when
            # the operator explicitly turned it off (tight-VRAM setups; the
            # vision encoder otherwise pins its weights to the GPU).
            # Deliberately inside the mmproj_enabled gate: with no projector
            # loaded the flag is a harmless no-op upstream, but a dead flag
            # in the CLI the operator reads is confusing noise.
            # If --mmproj-device is ever surfaced, it wins over this bool:
            # device set => emit --mmproj-device and skip this line.
            if config.get("mmproj_offload", True) is False:
                cmd += ["--no-mmproj-offload"]
    from core.loop_count import loop_count_flags
    cmd += loop_count_flags(model_path, config)
    # A split GGUF whose last part is a shared PLE table kept elsewhere
    # (core/ple_pairing.py): load the table from its own repo's download.
    from core.ple_pairing import ple_for_launch
    ple = ple_for_launch(model_path, config)
    if ple:
        cmd += ["--ple", ple]
    if config.get("extra_args"):
        cmd += shlex.split(config["extra_args"])
    return cmd


def kill_instance_process(inst: dict):
    """Stop a subprocess-based instance (used for downloads, not llama-server containers)."""
    proc = inst.get("_process")
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    elif proc is None and inst.get("pid", 0) > 0:
        _kill_pid(inst["pid"])
    fh = inst.get("_log_fh")
    if fh:
        try:
            fh.close()
        except Exception:
            pass
    inst["_process"] = None
    inst["_log_fh"] = None


def _kill_pid(pid: int) -> None:
    """Best-effort kill of a process by PID. SIGTERM first, SIGKILL after 10s."""
    try:
        os.kill(pid, signal.SIGTERM)
        for _ in range(20):
            time.sleep(0.5)
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except Exception:
        pass


def read_log_file(log_path: str, tail: int = 100) -> list[str]:
    try:
        with open(log_path, "r", errors="replace") as f:
            lines = f.readlines()
        return lines[-tail:]
    except FileNotFoundError:
        return []


def stream_log_file(log_file):
    """Generator that tails a log file and yields SSE events."""
    try:
        with open(log_file, "r", errors="replace") as f:
            content = f.read()
            if content:
                yield f"data: {json.dumps({'lines': content.splitlines(keepends=True)})}\n\n"
            while True:
                line = f.readline()
                if line:
                    yield f"data: {json.dumps({'lines': [line]})}\n\n"
                else:
                    time.sleep(0.5)
                    yield ": keepalive\n\n"
    except GeneratorExit:
        return
    except Exception:
        return


def start_container_log_relay(container_id: str, log_file: str,
                              follow_from_now: bool = False):
    """Spawn a daemon thread that copies container.logs into log_file.

    Mirrors api.instances._start_log_relay (which runs at launch time and
    holds the container object) for the reattach / adopt paths, where all
    we have is a container id and the file may or may not already exist.

    follow_from_now=True passes since=int(time.time()) to container.logs so
    we don't replay the container's historical output - it's either already
    in the file (reattach after a llamaman restart) or would flood a fresh
    file (adopted orphan we never launched ourselves). A marker line is
    written first so operators can see where the resumed relay picks up.

    Returns the started thread, or None if the container can't be fetched.
    """
    import threading
    from datetime import datetime, timezone

    try:
        client = get_docker_client()
        container = client.containers.get(container_id)
    except Exception:
        return None

    since = int(time.time()) if follow_from_now else None
    marker = None
    if follow_from_now:
        marker = f"--- llamaman resumed log at {datetime.now(timezone.utc).isoformat()} ---\n"

    def _relay():
        try:
            with open(log_file, "a") as fh:
                if marker:
                    fh.write(marker)
                    fh.flush()
                kwargs = {"stream": True, "follow": True}
                if since is not None:
                    kwargs["since"] = since
                for chunk in container.logs(**kwargs):
                    try:
                        fh.write(chunk.decode("utf-8", errors="replace"))
                        fh.flush()
                    except Exception:
                        break
        except Exception:
            pass

    t = threading.Thread(target=_relay, daemon=True)
    t.start()
    return t


# ---------------------------------------------------------------------------
# Docker helpers
# ---------------------------------------------------------------------------

_docker_client = None
_docker_client_lock = __import__("threading").Lock()


def get_docker_client():
    """Return a singleton docker.DockerClient connected via the local socket."""
    global _docker_client
    if _docker_client is not None:
        return _docker_client
    with _docker_client_lock:
        if _docker_client is None:
            import docker
            _docker_client = docker.from_env()
    return _docker_client


def stop_container(container_id: str, timeout: int = 10) -> None:
    """Stop and remove a container by ID. Best-effort; ignores not-found errors.

    Phase-timed (LLAMAMAN_PERF_LOG=1): `get` / `stop` / `remove` are three
    separate Docker SDK round-trips on the caller's thread; `stop` waits out
    the SIGTERM grace period, so it dominates whenever the daemon or the
    process inside is slow to die.
    """
    import docker

    from core.perf import phase
    with phase("docker.stop_container", cid=container_id[:12]):
        try:
            with phase("docker.get", cid=container_id[:12]):
                c = get_docker_client().containers.get(container_id)
        except docker.errors.NotFound:
            return
        except Exception:
            return
        try:
            with phase("docker.stop", cid=container_id[:12], grace=timeout):
                c.stop(timeout=timeout)
        except Exception:
            pass
        try:
            with phase("docker.remove", cid=container_id[:12]):
                c.remove(force=True)
        except docker.errors.NotFound:
            pass
        except Exception:
            pass


def is_container_running(container_id: str) -> bool:
    """Return True if the container exists and has status 'running'."""
    import docker
    try:
        c = get_docker_client().containers.get(container_id)
        c.reload()
        return c.status == "running"
    except docker.errors.NotFound:
        return False
    except Exception:
        return False


def list_llama_containers(all: bool = False) -> list:
    """Return llamaman-labeled containers. Running only unless all=True."""
    from config import LLAMA_CONTAINER_PREFIX
    try:
        return get_docker_client().containers.list(
            all=all,
            filters={"name": LLAMA_CONTAINER_PREFIX, "label": "llamaman.instance_id"},
        )
    except Exception:
        return []


def ensure_docker_network() -> None:
    """Create the llamaman Docker network if it doesn't already exist."""
    import docker
    from core.self_container import llama_network
    network = llama_network()
    client = get_docker_client()
    try:
        client.networks.get(network)
    except docker.errors.NotFound:
        client.networks.create(network, driver="bridge")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Port utilities
# ---------------------------------------------------------------------------

def is_port_available(port: int, host: str = "0.0.0.0") -> bool:
    """Return True if the TCP port can be bound locally."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def find_available_port(
    exclude: set[int] | None = None,
    range_start: int | None = None,
    range_end: int | None = None,
) -> int | None:
    from core.state import instances, instances_lock
    from proxy import idle_proxies, idle_proxies_lock
    from config import PORT_RANGE_START, PORT_RANGE_END

    exclude = exclude or set()
    range_start = PORT_RANGE_START if range_start is None else range_start
    range_end = PORT_RANGE_END if range_end is None else range_end
    with instances_lock:
        used = set()
        for i in instances.values():
            if i["status"] not in ("stopped",):
                used.add(i["port"])
                if i.get("_internal_port"):
                    used.add(i["_internal_port"])
    with idle_proxies_lock:
        for p in idle_proxies.values():
            used.add(p["internal_port"])
    used |= exclude
    for p in range(range_start, range_end + 1):
        if p not in used and is_port_available(p):
            return p
    return None
