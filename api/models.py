# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

import json
import os
import re
import shutil
import struct
import threading
import time
from collections import OrderedDict
from pathlib import Path

from flask import Blueprint, jsonify, request

from api.settings import get_hf_token_secret
from config import MODELS_DIR
from core.helpers import format_size
from core.loop_count import loop_info
from core.mmproj_pairing import attach_mmproj_pairs, forget_pairings
from core.model_sources import get_model_sources, remove_model_sources_for_path, resolve_model_source_repo_id
from core.state import downloads, downloads_lock, instances, instances_lock
from storage import get_storage
from core import runtime_settings as rs

bp = Blueprint("models", __name__)

_QUANT_PATTERN = re.compile(
    r'(?i)(bf16|f16|f32|q[0-9]_[0-9]|q[0-9]+_k(?:_[sml])?|iq[0-9]+_[a-z]+|q[0-9]+)',
)


def detect_quant(name: str) -> str:
    m = _QUANT_PATTERN.search(name)
    return m.group(1).upper() if m else ""


_STRATA_BUILD_RE = re.compile(r"(?i)\bSQ-\d+$")


def _strata_build(stem: str) -> str:
    """A .strata build's size ("Inkling-2-Mini-SQ-20" -> "SQ-20"), else ""."""
    m = _STRATA_BUILD_RE.search(stem)
    return m.group(0).upper() if m else ""


def _strata_size(path: str) -> str:
    """The size Strata runs a .strata file as ("Qwen4-35B-A3B-Compact" -> "Compact")."""
    from core.engines.strata import model_for_file
    parsed = model_for_file(path)
    return parsed[1] if parsed else ""


def _dir_size(path: Path) -> int:
    total = 0
    try:
        for f in path.rglob("*"):
            if f.is_file():
                total += f.stat().st_size
    except OSError:
        pass
    return total


PLE_TENSOR = "per_layer_token_embd.weight"


# ---------------------------------------------------------------------------
# Per-file header caches (#181 side note)
#
# _ple_cache, _gguf_cache and _tensor_types_cache each map a path to
# (mtime, size, payload). A changed stamp has always re-read the file, so they
# never served wrong data - but nothing ever removed a key, so every path the
# process had ever seen (deleted models, archive moves, each cross-device
# move's unique .llamaman-partial-<id> folder) stayed for the life of the
# worker. Three things bound them now:
#
#   * a lookup whose file is gone drops that key;
#   * invalidate_library_cache() - the app just changed MODELS_DIR - sweeps
#     out every key whose file no longer exists;
#   * a per-cache entry cap, least recently used first, as the backstop for
#     out-of-band churn that reaches neither of the above.
#
# The caps are a backstop, not a working-set limit: /api/tags and /v1/models
# read the metadata of EVERY library GGUF and a cold parse is ~0.7s on a big
# tokenizer, so a cap below the library size would turn each listing into a
# full re-parse. They sit far above any real library and are sized by what an
# entry weighs: ~5-25 KB of metadata (mostly the chat template), ~90 B per
# tensor for a tensor directory (a launch-time check, a handful of files),
# ~300 B for a PLE verdict.
#
# One lock for all three. _ple_cache used to have none, which was only safe
# while a store was a single dict assignment; discover_models can run
# concurrently (cached_library scans outside its lock) and eviction reorders
# and iterates.
# ---------------------------------------------------------------------------

GGUF_CACHE_MAX = 2048
TENSOR_TYPES_CACHE_MAX = 256
PLE_CACHE_MAX = 8192

_gguf_cache_lock = threading.Lock()
_ple_cache: OrderedDict[str, tuple[float, int, bool]] = OrderedDict()
_gguf_cache: OrderedDict[str, tuple[float, int, dict]] = OrderedDict()
_tensor_types_cache: OrderedDict[str, tuple[float, int, dict]] = OrderedDict()
_side_cache_gen = 0

# "The file is gone", as opposed to "can't tell right now" (EACCES, a stale
# NFS handle): only the first evicts, so a storage hiccup doesn't cost a
# re-parse of the whole library once it clears.
_GONE = (FileNotFoundError, NotADirectoryError)


def _side_cache_lookup(cache: OrderedDict, path: str):
    """Stat `path` and look it up in one of the per-file caches.

    Returns (st, gen, entry): `st` is None when the file can't be stat'ed,
    `entry` is the cached (mtime, size, payload) tuple when its stamp still
    matches, else None. `gen` goes back to _side_cache_store.
    """
    with _gguf_cache_lock:
        gen = _side_cache_gen
    try:
        st = os.stat(path)
    except OSError as e:
        if isinstance(e, _GONE):
            with _gguf_cache_lock:
                cache.pop(path, None)
        return None, gen, None
    with _gguf_cache_lock:
        hit = cache.get(path)
        if hit and hit[0] == st.st_mtime and hit[1] == st.st_size:
            cache.move_to_end(path)
            return st, gen, hit
    return st, gen, None


def _side_cache_store(cache: OrderedDict, cap: int, path: str, gen: int, entry: tuple) -> None:
    """Store a freshly read entry, evicting the least recently used past `cap`.

    Skipped when a sweep ran since the matching lookup (`gen` moved): the file
    was stat'ed before the app's change, so it may be exactly what was just
    deleted, and storing it would put back a key the sweep removed. The cost
    is one extra read of that file on its next lookup.
    """
    with _gguf_cache_lock:
        if gen != _side_cache_gen:
            return
        cache[path] = entry
        cache.move_to_end(path)
        while len(cache) > max(cap, 1):
            cache.popitem(last=False)


def _prune_side_caches() -> None:
    """Drop every per-file cache entry whose file no longer exists.

    The stats run outside the lock - one per cached path, on a disk that may
    be slow - so a request reading metadata never waits on them. An entry is
    removed only if it is still the one that was checked; a lookup that
    re-read the path in the meantime keeps its newer entry.
    """
    global _side_cache_gen
    caches = (_ple_cache, _gguf_cache, _tensor_types_cache)
    with _gguf_cache_lock:
        _side_cache_gen += 1
        seen = [list(c.items()) for c in caches]
    gone: dict[str, bool] = {}
    for items in seen:
        for path, _ in items:
            if path not in gone:
                try:
                    os.stat(path)
                    gone[path] = False
                except _GONE:
                    gone[path] = True
                except (OSError, ValueError):
                    gone[path] = False
    with _gguf_cache_lock:
        for cache, items in zip(caches, seen):
            for path, entry in items:
                if gone[path] and cache.get(path) is entry:
                    del cache[path]


# ---------------------------------------------------------------------------
# Library scan cache (#181)
#
# api/llamaman's _library() feeds every inference request's model lookup
# (_find_model_by_name, local_has_model, /api/tags, /v1/models, /api/show,
# /api/ps). discover_models walks the whole MODELS_DIR several times (config.json
# / *.gguf / *.strata / engines' model files) plus a full stat walk per HF folder - a syscall storm
# per chat request on a big library. The result is cached briefly and
# invalidated explicitly whenever the app itself changes MODELS_DIR.
#
# Lives here, next to discover_models, so core/ (monitoring, archive) can
# invalidate without importing api.llamaman.
# ---------------------------------------------------------------------------

LIBRARY_CACHE_TTL = 3.0

# One tuple: (monotonic_at, key, gen, models). Single reference swap so a
# reader can never pair a fresh timestamp with a stale list.
_library_cache: tuple | None = None
_library_cache_lock = threading.Lock()
_library_cache_gen = 0


def invalidate_library_cache() -> None:
    """Drop the cached library scan. Called by the app right after it changes
    MODELS_DIR itself (delete, download exit, archive move) so its own writes
    are visible immediately; out-of-band changes (rsync, external rm, NFS
    between nodes) age out with the TTL.

    Also the moment the per-file header caches shed the files that change
    removed (see _prune_side_caches)."""
    global _library_cache, _library_cache_gen
    with _library_cache_lock:
        _library_cache_gen += 1
        _library_cache = None
    _prune_side_caches()


def models_changed() -> None:
    """The app itself just changed MODELS_DIR (a delete, a finished download):
    drop the request path's library cache, and republish the model list other
    nodes read from this node's cluster snapshot now - it is rebuilt at most
    every 30 s, so peers kept listing a deleted model, or missed a new one,
    for up to that long (#195). Archive moves do the same in
    core.archive._publish_models. Never raises: the change already happened."""
    invalidate_library_cache()
    try:
        from api.cluster import refresh_local_models_snapshot
        refresh_local_models_snapshot()
    except Exception as e:
        from config import logger
        logger.warning("Could not republish the model list to the cluster: %s", e)


def library_cache_reset_count() -> int:
    """Invalidations so far - for tests asserting the generation guard."""
    with _library_cache_lock:
        return _library_cache_gen


def cached_library(models_dir: str, scan, ttl: float | None = None) -> list[dict]:
    """`scan(models_dir)` with a short-TTL cache. `ttl` defaults to
    LIBRARY_CACHE_TTL, read at call time so tests can retune the constant.

    The cache is keyed on `models_dir` AND the scan function itself
    (compared by identity), so a caller that patches its own discover_models
    - tests, and api.llamaman's module global - misses automatically instead
    of getting another caller's list. Entries are copied on the way out:
    discover_models has always returned fresh dicts, and nothing today mutates
    them, but a shared cached dict would let one request's edit leak into
    others for the rest of the TTL.

    The scan runs outside the lock (it is the slow part; two concurrent
    misses may both scan, which is harmless). A generation counter closes the
    lost-invalidation race: if invalidate_library_cache() lands while this
    scan is running, the result predates the change and is not stored.
    """
    global _library_cache
    if ttl is None:
        ttl = LIBRARY_CACHE_TTL
    with _library_cache_lock:
        hit = _library_cache
        gen = _library_cache_gen
    if (hit is not None and hit[1][0] == models_dir and hit[1][1] is scan
            and time.monotonic() - hit[0] < ttl):
        return [dict(m) for m in hit[3]]

    models = scan(models_dir)

    with _library_cache_lock:
        if _library_cache_gen == gen:
            _library_cache = (time.monotonic(), (models_dir, scan), gen, models)
    return [dict(m) for m in models]


def is_ple_table(path: str) -> bool:
    """A per-layer-embedding (n-gram) table: a GGUF holding only
    per_layer_token_embd.weight - llama.cpp's own test for a file --ple loads
    (ISTA-DASLab's Qwen4-35B-A3B: ngram/*.gguf). Decided by the file's
    content, so a repo's folder layout or naming doesn't matter. Reads the
    header only; a model's header stops at its tensor count."""
    if not str(path).lower().endswith(".gguf"):
        return False
    st, gen, hit = _side_cache_lookup(_ple_cache, path)
    if st is None:
        return False
    if hit:
        return hit[2]
    found = False
    try:
        with open(path, "rb") as f:
            if f.read(4) == b"GGUF":
                f.read(4)                                   # version
                n_tensors, n_kv = struct.unpack("<QQ", f.read(16))
                if n_tensors == 1:
                    for _ in range(n_kv):
                        _read_gguf_string(f)
                        _skip_gguf_value(f, struct.unpack("<I", f.read(4))[0])
                    found = _read_gguf_string(f) == PLE_TENSOR
    except Exception:
        found = False
    _side_cache_store(_ple_cache, PLE_CACHE_MAX, path, gen, (st.st_mtime, st.st_size, found))
    return found


def model_folders(models_dir: str) -> dict[Path, dict[str, str]]:
    """The model folders under models_dir, each with the engines that claim it
    ({engine name: what it holds}, Engine.folder_kind; empty when none does),
    in scan order (#206).

    A folder is looked at when it holds a config.json or a file matching an
    engine's folder_markers. It is a model folder when an engine claims it,
    or when it holds a config.json and no GGUF or .strata file (a config.json
    beside those is the GGUF repo's). Never a model folder: the models folder
    itself, a folder inside another one looked at (text_encoder/, onnx/,
    tokenizer/: part of that model), a folder an engine keeps for itself
    (Engine.is_companion_folder), and one that isn't all there yet."""
    from core.engines import FOLDER_MARKER, folder_engines, folder_markers, is_companion_folder
    base = Path(models_dir)
    if not base.exists():
        return {}
    seen: dict[Path, None] = {}
    for pattern in folder_markers():
        for marker in base.rglob(pattern):
            if marker.is_file() and marker.parent != base:
                seen.setdefault(marker.parent, None)
    busy = _unfinished_download_dirs()
    out: dict[Path, dict[str, str]] = {}
    for d in seen:
        if any(p in seen for p in d.parents) or is_companion_folder(str(d)):
            continue
        if any(d == b or b in d.parents for b in busy) or not _folder_complete(d):
            continue
        claims = folder_engines(str(d))
        if claims or ((d / FOLDER_MARKER).is_file() and not _holds_model_files(d)):
            out[d] = claims
    return out


def _holds_model_files(folder: Path) -> bool:
    """Whether a folder holds GGUF or .strata files of its own."""
    try:
        with os.scandir(folder) as it:
            return any(e.name.lower().endswith((".gguf", ".strata")) and e.is_file() for e in it)
    except OSError:
        return False


def _unfinished_download_dirs() -> list[Path]:
    """The folders of whole-repo downloads that haven't completed (running,
    paused, failed). The downloader writes under the final file names, so
    their files look like a finished model until then."""
    with downloads_lock:
        return [Path(d["dest_path"]) for d in downloads.values()
                if not d.get("filename") and d.get("dest_path")
                and d.get("status") != "completed"]


def _folder_complete(folder: Path) -> bool:
    """False for a folder that is plainly half there: Hugging Face's own
    downloader has .incomplete files for it, or a weight index (an
    *.index.json with a weight_map) names a file that is missing or can't be
    read."""
    hub = folder / ".cache" / "huggingface" / "download"
    if hub.is_dir() and next(hub.rglob("*.incomplete"), None) is not None:
        return False
    for index in folder.glob("*.index.json"):
        try:
            with open(index) as f:
                data = json.load(f)
        except (OSError, ValueError):
            return False
        weight_map = data.get("weight_map") if isinstance(data, dict) else None
        if isinstance(weight_map, dict) and any(
                not (folder / str(name)).is_file() for name in set(weight_map.values())):
            return False
    return True


_OTHER_WEIGHT_SUFFIXES = (".bin", ".pt", ".pth", ".onnx")


def folder_weight_bytes(folder) -> int | None:
    """The size of the weights a model folder holds (#206): the files its
    weight indexes name, only the .safetensors ones when an older repo
    indexes both formats; else its top-level .safetensors; else its other
    top-level weight files (pytorch .bin, a speech model's model.bin, ONNX).
    Indexes matter because Mistral's repos also ship consolidated.safetensors,
    a second copy. Subfolders such as original/ don't count. None when it
    has no weights."""
    folder = Path(folder)
    named = set()
    for index in folder.glob("*.index.json"):
        try:
            with open(index) as f:
                data = json.load(f)
        except (OSError, ValueError):
            continue
        weight_map = data.get("weight_map") if isinstance(data, dict) else None
        if isinstance(weight_map, dict):
            named.update(str(n) for n in weight_map.values())
    if named:
        files = [folder / n for n in (
            {n for n in named if n.endswith(".safetensors")} or named)]
    else:
        top = [p for p in folder.iterdir() if p.is_file()]
        files = ([p for p in top if p.suffix == ".safetensors"]
                 or [p for p in top if p.suffix in _OTHER_WEIGHT_SUFFIXES])
    sizes = [p.stat().st_size for p in files if p.is_file()]
    return sum(sizes) if sizes else None


def discover_models(models_dir: str) -> list[dict]:
    found = []
    base = Path(models_dir)
    if not base.exists():
        return found

    # Model folders, each tagged with the engines that claim it and what it
    # holds (#206). One only a single engine claims is that engine's, like a
    # .strata file.
    for model_dir, claims in model_folders(models_dir).items():
        size = _dir_size(model_dir)
        entry = {
            "name": model_dir.name,
            "path": str(model_dir),
            "type": "hf",
            "quant": "",
            "size_bytes": size,
            "size_display": format_size(size),
        }
        if claims:
            entry["kind"] = next(iter(claims.values()))
            entry["engine_models"] = {name: str(model_dir) for name in claims}
            if len(claims) == 1:
                entry["engine_only"] = next(iter(claims))
        found.append(entry)

    from core.engines import is_companion_file
    for gguf_file in base.rglob("*.gguf"):
        if is_companion_file(str(gguf_file)):
            continue
        size = gguf_file.stat().st_size
        if size == 0:
            # Not a model: e.g. the mount point Docker leaves for a shard
            # mounted into Strata's prepared folder, under the shard's name.
            continue
        entry = {
            "name": gguf_file.stem,
            "path": str(gguf_file),
            "type": "gguf",
            "quant": detect_quant(gguf_file.stem),
            "size_bytes": size,
            "size_display": format_size(size),
        }
        if is_ple_table(str(gguf_file)):
            entry["is_ple"] = True
        found.append(entry)

    # Model files only another engine reads (Strata's .strata builds of
    # Inkling-2-Mini): listed only when an engine claims the file, so its
    # other files (the Vision shard) and unknown .strata files stay out.
    from core.engines import file_only_engine
    for strata_file in base.rglob("*.strata"):
        engine = file_only_engine(str(strata_file))
        if not engine:
            continue
        size = strata_file.stat().st_size
        found.append({
            "name": strata_file.stem,
            "path": str(strata_file),
            "type": "strata",
            "quant": (detect_quant(strata_file.stem) or _strata_build(strata_file.stem)
                      or _strata_size(str(strata_file))),
            "size_bytes": size,
            "size_display": format_size(size),
            "engine_only": engine,
        })

    # Other engines' model files (whisper.cpp's ggml .bin files): listed only
    # when the one engine that reads them claims the file, so other files with
    # the same suffix stay out.
    from core.engines import ENGINES, model_file_types
    for pattern, file_type in model_file_types().items():
        for model_file in base.rglob(pattern):
            engine = file_only_engine(str(model_file))
            if not engine or not model_file.is_file():
                continue
            size = model_file.stat().st_size
            entry = {
                "name": model_file.stem,
                "path": str(model_file),
                "type": file_type,
                "quant": detect_quant(model_file.stem),
                "size_bytes": size,
                "size_display": format_size(size),
                "engine_only": engine,
            }
            kind = ENGINES[engine].file_kind(str(model_file))
            if kind:
                entry["kind"] = kind
            found.append(entry)

    seen = set()
    unique = []
    for m in found:
        # Skip a move in progress (core/archive.py copies into a partial
        # folder before renaming it into place).
        if "/.llamaman-partial-" in m["path"]:
            continue
        if m["path"] not in seen:
            seen.add(m["path"])
            unique.append(m)
    # Which other engines can run each file (e.g. a downloaded Strata shard).
    # Folders were tagged above.
    from core.engines import file_engine_models
    for m in unique:
        if m["type"] == "hf":
            continue
        engines = file_engine_models(m["path"])
        if engines:
            m["engine_models"] = engines
    return unique


def list_models(models_dir: str) -> list[dict]:
    """The model library: the model files on disk. An engine's recommended
    models (Strata's catalogue) are not listed until downloaded; a
    downloaded one is an ordinary file whose entry names the engines that
    can run it (engine_models)."""
    return discover_models(models_dir)


def attach_model_sources(models: list[dict], sources: dict[str, str]) -> list[dict]:
    enriched = []
    for model in models:
        enriched_model = dict(model)
        repo_id = resolve_model_source_repo_id(enriched_model["path"], sources)
        if repo_id:
            enriched_model["repo_id"] = repo_id
        enriched.append(enriched_model)
    return enriched


# ---------------------------------------------------------------------------
# GGUF metadata
# ---------------------------------------------------------------------------

def _read_gguf_string(f):
    length = struct.unpack("<Q", f.read(8))[0]
    return f.read(length).decode("utf-8", errors="replace")


def _read_gguf_value(f, vtype: int):
    if vtype == 0: return struct.unpack("<B", f.read(1))[0]
    if vtype == 1: return struct.unpack("<b", f.read(1))[0]
    if vtype == 2: return struct.unpack("<H", f.read(2))[0]
    if vtype == 3: return struct.unpack("<h", f.read(2))[0]
    if vtype == 4: return struct.unpack("<I", f.read(4))[0]
    if vtype == 5: return struct.unpack("<i", f.read(4))[0]
    if vtype == 6: return struct.unpack("<f", f.read(4))[0]
    if vtype == 7: return bool(struct.unpack("<B", f.read(1))[0])
    if vtype == 8: return _read_gguf_string(f)
    if vtype == 9:
        elem_type = struct.unpack("<I", f.read(4))[0]
        count = struct.unpack("<Q", f.read(8))[0]
        return [_read_gguf_value(f, elem_type) for _ in range(count)]
    if vtype == 10: return struct.unpack("<Q", f.read(8))[0]
    if vtype == 11: return struct.unpack("<q", f.read(8))[0]
    if vtype == 12: return struct.unpack("<d", f.read(8))[0]
    raise ValueError(f"Unknown GGUF type: {vtype}")


_GGUF_FIXED_WIDTHS = {0: 1, 1: 1, 7: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 10: 8, 11: 8, 12: 8}


def _skip_gguf_value(f, vtype: int) -> None:
    """Advance past a GGUF value without materializing it. Used to step over
    huge tokenizer arrays (tokens/merges/scores) so trailing scalar keys
    (bos/eos token ids, chat_template) remain reachable."""
    width = _GGUF_FIXED_WIDTHS.get(vtype)
    if width is not None:
        f.read(width)
        return
    if vtype == 8:  # string
        length = struct.unpack("<Q", f.read(8))[0]
        f.read(length)
        return
    if vtype == 9:  # array
        elem_type = struct.unpack("<I", f.read(4))[0]
        count = struct.unpack("<Q", f.read(8))[0]
        elem_width = _GGUF_FIXED_WIDTHS.get(elem_type)
        if elem_width is not None:
            f.read(elem_width * count)
        else:
            for _ in range(count):
                _skip_gguf_value(f, elem_type)
        return
    raise ValueError(f"Unknown GGUF type: {vtype}")


def get_gguf_full_metadata(filepath: str) -> dict:
    """Read all scalar/string GGUF metadata key-value pairs into a flat dict.

    Tokenizer array values (tokens/merges/scores/token_type) are skipped
    without being parsed into Python lists - they can be 100k+ entries and
    are not useful for our /api/ps and /api/show responses. Other tokenizer
    scalars (bos_token_id, eos_token_id, chat_template, ...) are kept.
    """
    out: dict = {}
    try:
        with open(filepath, "rb") as f:
            if f.read(4) != b"GGUF":
                return out
            struct.unpack("<I", f.read(4))   # version
            struct.unpack("<Q", f.read(8))   # tensor_count
            kv_count = struct.unpack("<Q", f.read(8))[0]
            for _ in range(kv_count):
                key = _read_gguf_string(f)
                vtype = struct.unpack("<I", f.read(4))[0]
                if vtype == 9 and key.startswith("tokenizer."):
                    try:
                        _skip_gguf_value(f, vtype)
                    except Exception:
                        break
                    continue
                try:
                    out[key] = _read_gguf_value(f, vtype)
                except Exception:
                    break
    except Exception:
        pass
    return out


def get_cached_gguf_metadata(filepath: str) -> dict:
    """Cached wrapper for get_gguf_full_metadata. Cache entries auto-invalidate
    when the file's mtime or size changes, and are dropped once the file is
    gone (see "Per-file header caches" above)."""
    st, gen, cached = _side_cache_lookup(_gguf_cache, filepath)
    if st is None:
        return {}
    if cached:
        return cached[2]
    meta = get_gguf_full_metadata(filepath)
    _side_cache_store(_gguf_cache, GGUF_CACHE_MAX, filepath, gen, (st.st_mtime, st.st_size, meta))
    return meta


# ggml_type ids -> names (ggml.h), for the types a tensor directory reports.
GGML_TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1",
    10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K",
    16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S",
    22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64",
    29: "IQ1_M", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4",
}

def get_gguf_tensor_types(filepath: str) -> dict:
    """{tensor name: its type name} from a GGUF's tensor directory (an unknown
    type id stays an int). {} when the header can't be read. Cached per file like
    get_cached_gguf_metadata."""
    st, gen, cached = _side_cache_lookup(_tensor_types_cache, filepath)
    if st is None:
        return {}
    if cached:
        return cached[2]
    out: dict = {}
    try:
        with open(filepath, "rb") as f:
            if f.read(4) != b"GGUF":
                return {}
            struct.unpack("<I", f.read(4))   # version
            tensor_count = struct.unpack("<Q", f.read(8))[0]
            kv_count = struct.unpack("<Q", f.read(8))[0]
            for _ in range(kv_count):
                _read_gguf_string(f)
                _skip_gguf_value(f, struct.unpack("<I", f.read(4))[0])
            for _ in range(tensor_count):
                name = _read_gguf_string(f)
                n_dims = struct.unpack("<I", f.read(4))[0]
                f.read(8 * n_dims)
                ttype = struct.unpack("<I", f.read(4))[0]
                f.read(8)                    # offset
                out[name] = GGML_TYPE_NAMES.get(ttype, ttype)
    except Exception:
        return {}
    _side_cache_store(_tensor_types_cache, TENSOR_TYPES_CACHE_MAX, filepath, gen,
                      (st.st_mtime, st.st_size, out))
    return out


def get_gguf_metadata(filepath: str) -> dict:
    """Architecture metadata used by the layer-fit calculator. Backed by the
    cached full reader so /api/model-layers and /api/ps share one parse."""
    full = get_cached_gguf_metadata(filepath)
    arch = full.get("general.architecture", "") or ""

    def _intish(value):
        try:
            return int(value) if value is not None else None
        except (TypeError, ValueError):
            return None

    return {
        "architecture": arch,
        "block_count": _intish(full.get(f"{arch}.block_count") if arch else None),
        "embedding_length": _intish(full.get(f"{arch}.embedding_length") if arch else None),
        "feed_forward_length": _intish(full.get(f"{arch}.feed_forward_length") if arch else None),
        "head_count": _intish(full.get(f"{arch}.attention.head_count") if arch else None),
        "head_count_kv": _intish(full.get(f"{arch}.attention.head_count_kv") if arch else None),
        "vocab_size": _intish(full.get(f"{arch}.vocab_size") if arch else None),
        "context_length": _intish(full.get(f"{arch}.context_length") if arch else None),
        **decision_info(full),
        **loop_info(full),
    }


# Encoder (bidirectional) architectures: their whole input goes through one
# micro-batch. The converter also writes <arch>.attention.causal = false.
_NON_CAUSAL_ARCHS = frozenset({"bert", "modern-bert", "nomic-bert", "nomic-bert-moe",
                               "jina-bert-v2", "jina-bert-v3", "neo-bert", "eurobert"})


def decision_info(full: dict) -> dict:
    """A decision model (served on /v1/systemone) carries <arch>.decision.type
    in its GGUF: openjev, lev, kev, laya, clef, ... Empty for any other model."""
    arch = (full.get("general.architecture") or "") if isinstance(full, dict) else ""
    dtype = full.get(f"{arch}.decision.type") if arch else None
    if not isinstance(dtype, str) or not dtype:
        return {"decision_type": ""}
    causal = full.get(f"{arch}.attention.causal")
    non_causal = causal is False or (causal is None and arch in _NON_CAUSAL_ARCHS)
    return {"decision_type": dtype, "non_causal": non_causal}


def model_decision_type(model_path: str) -> str:
    """decision_type of a local GGUF ("" for anything else). Cached by mtime."""
    if not model_path or not model_path.lower().endswith(".gguf"):
        return ""
    try:
        return decision_info(get_cached_gguf_metadata(model_path)).get("decision_type", "")
    except Exception:
        return ""


def format_param_count(n: int) -> str:
    """Render a parameter count the way Ollama's `parameter_size` displays it."""
    try:
        n = int(n)
    except (TypeError, ValueError):
        return ""
    if n <= 0:
        return ""
    if n >= 1_000_000_000_000:
        return f"{n / 1e12:.1f}T"
    if n >= 1_000_000_000:
        return f"{n / 1e9:.1f}B"
    if n >= 1_000_000:
        return f"{n / 1e6:.0f}M"
    return f"{n}"


def estimate_model_vram(size_bytes: int, n_gpu_layers: int, block_count: int | None) -> int:
    """Approximate the VRAM footprint of a model based on how many layers were
    requested on GPU. -1 (default) means "all"; 0 means CPU-only. For partial
    offload we scale by block_count when known. Excludes KV cache - this is
    weight-only, the same convention Ollama's size_vram uses."""
    if n_gpu_layers == 0:
        return 0
    if n_gpu_layers == -1 or not block_count or n_gpu_layers >= block_count:
        return int(size_bytes)
    return int(size_bytes * n_gpu_layers / block_count)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@bp.route("/api/models")
def api_models():
    # The UI library also lists archived models (flagged; never launchable
    # and never in the Ollama/OpenAI listings, which use list_models).
    from api.archive import archived_models
    models = list_models(MODELS_DIR) + archived_models()
    models = attach_model_sources(models, get_model_sources(get_storage().get_settings()))
    models = attach_mmproj_pairs(models, get_storage().get_all_presets() or {})
    from core.ple_pairing import attach_ple_pairs
    return jsonify(attach_ple_pairs(models))


def _resolve_model_arg(model_path: str) -> tuple[str, str | None, int]:
    """Validate a caller-supplied model path: absolute, inside MODELS_DIR, and
    present on disk. Same containment rule the delete endpoint enforces."""
    if not model_path:
        return "", "path is required", 400
    try:
        resolved = os.path.realpath(model_path)
        models_real = os.path.realpath(MODELS_DIR)
        if not resolved.startswith(models_real + os.sep) and resolved != models_real:
            return "", "path is outside models directory", 403
    except Exception:
        return "", "invalid path", 400
    if not os.path.isfile(resolved):
        return "", "model file does not exist", 404
    return resolved, None, 200


def _repo_id_for(model_path: str) -> str:
    return resolve_model_source_repo_id(
        model_path, get_model_sources(get_storage().get_settings()))


@bp.route("/api/models/update-check", methods=["POST"])
def api_models_update_check():
    """Report whether a model's source repo has republished the file."""
    body = request.get_json(force=True)
    resolved, err, code = _resolve_model_arg(body.get("path", "").strip())
    if err:
        return jsonify({"error": err}), code

    token = body.get("hf_token", "").strip()
    token_id = body.get("hf_token_id", "").strip()
    if token_id:
        token = get_hf_token_secret(token_id) or ""

    from core.model_updates import check_model_update
    result = check_model_update(resolved, _repo_id_for(resolved), token or None)
    result["path"] = resolved
    return jsonify(result)


@bp.route("/api/models/verify-hash", methods=["GET", "POST"])
def api_models_verify_hash():
    """Hash the local model file so it can be compared exactly to the published
    one, for models downloaded before hashes were recorded.

    POST starts the job (or rejoins one already running) and returns immediately
    - the read takes minutes on a large model, so it never blocks the request.
    GET only reports state and never starts anything, which is what polling and
    model-selection use: asking about a model must not kick off work on it.

    Jobs are keyed by model path and outlive the page, so switching models (or
    reloading) leaves a running hash alone and you can come back to its progress.
    """
    if request.method == "GET":
        raw_path = request.args.get("path", "").strip()
    else:
        raw_path = (request.get_json(force=True) or {}).get("path", "").strip()

    resolved, err, code = _resolve_model_arg(raw_path)
    if err:
        return jsonify({"error": err}), code

    from core.model_updates import local_hash_state, start_local_hash

    if request.method == "GET":
        state = local_hash_state(resolved) or {"status": "none"}
    else:
        state = start_local_hash(resolved)
    state["path"] = resolved
    return jsonify(state)


@bp.route("/api/models/update", methods=["POST"])
def api_models_update():
    """Re-pull a model whose repo republished it, replacing the local copy.

    Downloads into a staging dir nested in the model's own directory and swaps
    on success (handled by the poller), so a failed or interrupted pull never
    leaves the live model damaged.
    """
    body = request.get_json(force=True)
    resolved, err, code = _resolve_model_arg(body.get("path", "").strip())
    if err:
        return jsonify({"error": err}), code

    repo_id = _repo_id_for(resolved)
    if not repo_id:
        return jsonify({"error": "no source repository recorded for this model"}), 400

    # Replacing bytes under a loaded model would leave llama-server reading a
    # file that no longer matches what it mapped. Mirrors the delete endpoint.
    with instances_lock:
        for inst in instances.values():
            if inst["status"] in ("stopped",):
                continue
            if os.path.realpath(inst["model_path"]) == resolved:
                return jsonify({
                    "error": f"model is in use by instance on port {inst['port']} - stop it first"
                }), 409

    token = body.get("hf_token", "").strip()
    token_id = body.get("hf_token_id", "").strip()
    if token_id:
        token = get_hf_token_secret(token_id)
        if not token:
            return jsonify({"error": "Saved Hugging Face token not found"}), 400

    from core.downloader import list_repo_files, resolve_filename
    from core.model_updates import cleanup_update_temp, update_temp_dir

    try:
        repo_files = list_repo_files(repo_id, token or None)
    except Exception as e:
        return jsonify({"error": f"Could not list files in {repo_id}: {e}"}), 502
    try:
        targets = resolve_filename(os.path.basename(resolved), repo_files, rid=repo_id)
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 400

    # Clear any leftovers from an abandoned attempt so a stale partial file
    # can't be swapped in as if it were this update's result.
    temp_dir = update_temp_dir(resolved)
    cleanup_update_temp(temp_dir)

    from api.downloads import start_update_download
    dl, err = start_update_download(
        repo_id=repo_id,
        filename=targets[0]["name"],
        temp_dir=temp_dir,
        model_path=resolved,
        expected_sha=targets[0].get("sha256", ""),
        token=token or "",
        token_id=token_id,
        per_model_mbps=float(body.get("speed_limit_mbps", 0) or 0),
    )
    if err:
        cleanup_update_temp(temp_dir)
        return jsonify({"error": err}), 500

    from core.helpers import public_dict
    return jsonify(public_dict(dl)), 201


@bp.route("/api/models/delete", methods=["POST"])
def api_models_delete():
    body = request.get_json(force=True)
    model_path = body.get("path", "").strip()
    if not model_path:
        return jsonify({"error": "path is required"}), 400

    try:
        resolved = os.path.realpath(model_path)
        models_real = os.path.realpath(MODELS_DIR)
        if not resolved.startswith(models_real + os.sep) and resolved != models_real:
            return jsonify({"error": "path is outside models directory"}), 403
    except Exception:
        return jsonify({"error": "invalid path"}), 400

    if not os.path.exists(resolved):
        return jsonify({"error": "path does not exist"}), 404

    from core.archive import busy_reason
    moving = busy_reason(resolved)
    if moving:
        return jsonify({"error": moving}), 409

    with instances_lock:
        for inst in instances.values():
            if inst["status"] in ("stopped",):
                continue
            if os.path.realpath(inst["model_path"]) == resolved or \
               resolved.startswith(os.path.realpath(inst["model_path"]) + os.sep):
                return jsonify({"error": f"model is in use by instance on port {inst['port']}"}), 409

    # Same idea as the in-use check above: deleting the file out from under a
    # running hash leaves the worker reading a file that's gone. It survives
    # that (the error is caught and reported), but the user gets a confusing
    # failure for something they caused, so refuse while it's in flight.
    from core.model_updates import local_hash_state
    hash_job = local_hash_state(resolved) or {}
    if hash_job.get("status") == "hashing":
        return jsonify({
            "error": "model is being hashed right now - wait for it to finish"
        }), 409

    # Strata setups of the models it holds (read before the files go: an
    # unsplit GGUF may be told by its architecture); removed after it.
    strata_tags = set()
    if rs.strata_enabled():
        from core.strata_cleanup import model_files_under, tags_for_files
        strata_tags = tags_for_files(model_files_under(resolved))

    try:
        if os.path.isdir(resolved):
            shutil.rmtree(resolved)
        else:
            os.remove(resolved)
            parent = os.path.dirname(resolved)
            if parent != models_real and os.path.isdir(parent) and not os.listdir(parent):
                os.rmdir(parent)
    except Exception as e:
        # Some of it may be gone already: the list must show what is left.
        models_changed()
        return jsonify({"error": str(e)}), 500

    from config import logger
    remove_model_sources_for_path(resolved)
    forget_pairings(resolved)
    models_changed()
    logger.info("Deleted model: %s", resolved)
    from core.strata_cleanup import cleanup_after_delete
    started = cleanup_after_delete(strata_tags)
    return jsonify({"status": "deleted", "strata_cleanup": sorted(strata_tags) if started else []})


@bp.route("/api/model-layers")
def api_model_layers():
    model_path = request.args.get("path", "").strip()
    if not model_path:
        return jsonify({"error": "path is required"}), 400
    if not model_path.lower().endswith(".gguf"):
        return jsonify({"layers": None})
    meta = get_gguf_metadata(model_path)
    meta["layers"] = meta["block_count"]  # backward-compat alias
    meta["quant"] = detect_quant(Path(model_path).stem)
    return jsonify(meta)


@bp.route("/api/disk-space")
def api_disk_space():
    try:
        usage = shutil.disk_usage(MODELS_DIR)
        return jsonify({
            "total_gb": round(usage.total / (1024**3), 1),
            "used_gb": round(usage.used / (1024**3), 1),
            "free_gb": round(usage.free / (1024**3), 1),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500
