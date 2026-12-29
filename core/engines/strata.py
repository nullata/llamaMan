# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Strata - https://github.com/Niko1221/Strata - runs the Qwen3.8-Flash-Next
mixture-of-experts family on one or more consumer NVIDIA or AMD (ROCm) GPUs
plus system RAM.

What llamaman relies on (upstream file references are to the Strata repo):

  * The image is built locally (`docker build -t strata .`) or pulled.
  * llamaman does not use the image's entrypoint. 0.2.x's docker/entrypoint.sh
    runs `strata launch` (presets, tuning, a generated API key, its own
    downloader, a status loop that ends the container) and ignores the
    0.1.x variables; the engine and its installer are still in the image
    and take every 0.1.x choice. So ENTRY_SCRIPT is the entrypoint: it reads
    FAMILY, MODEL, CONTEXT, VISION, KV, HOST, PORT, GPU / GPUS, LOW_RAM,
    LAYER_SPLIT, REINSTALL and GGUF_DIR, runs /opt/strata/terminal/setup.py
    once per setup (Control mode: the engine is the image's component, the
    run config lands in /data/install/strata-<tag>.json) and execs
    serve/server.py on that config. On a 0.1.x image (no /opt/strata/terminal)
    it hands the same variables to that image's docker-entrypoint.sh.
  * Each family x size is set up once into the /data volume (build the
    "pack", fetch the MTP layer) and recorded as its run config. Later starts
    serve straight from it. Context / vision / KV / LOW_RAM / GPUs are baked
    into that config: changing one needs REINSTALL=1, which this engine sends
    only when the settings differ from the ones it last saw come up healthy.
  * The HTTP port opens only after the model is loaded (serve/server.py
    main(): serve() runs after the engine starts), and /health answers
    {"status": "ok", ...} before the API-key gate - the same readiness
    contract as llama-server, so the health poller needs no special case.
    Without an API key the server answers only the Host names in
    STRATA_ALLOWED_HOSTS (serve/server.py host_allowed), and it refuses to
    bind anything but loopback without one (server.py main()). So it listens
    on 127.0.0.1:SERVE_PORT and a TCP relay in the container carries
    0.0.0.0:PORT to it.
  * One request at a time (serve/server.py v1_status: concurrency.serving=1),
    except an own-path family asked for several (strata_parallel, 1-8).
  * It loads 32-62 GB into RAM and page-locks part of it for GPU DMA, so the
    container runs with memlock unlimited. 0.2.x setup takes the smaller of
    /proc/meminfo and the container's cgroup limit (setup.py ram_gb); older
    images read only /proc/meminfo (the host's RAM). llamaman still sends
    LOW_RAM=on whenever it sets a memory limit (setup.py --low-ram), which
    keeps a capped container off the in-RAM mode on any image.
  * Shards llamaman downloaded (MODELS_DIR/strata/<tag>/) are mounted at
    /models and passed as GGUF_DIR (setup.py --gguf-dir): setup then never
    downloads the model, and the server runs with STRATA_NO_ACQUIRE=1.
    0.2.x no longer reads the 0.1.x /data/models/<tag> folder at all.

Each family x size is a virtual model with the path /strata/<family>-<SIZE>
(id strata/<family>-<SIZE>) and is its own llamaman instance.

Own-path families (setup.py OWN_PATH_FAMILIES: Qwen3.6-35B-A3B) differ: one GGUF
and no pack, sizes of their own (family_sizes), and any file that fits is mounted
under the published name, which is how a fine-tune runs. Setup verifies that
file but keeps one run config and one tokenizer per size, so the source file is
part of the setup fingerprint and a setup rebuilds the tokenizer.
"""

import copy
import json
import os
import re
import threading
from core import runtime_settings as rs

from core.engines import strata_scripts
from core.engines.base import Engine
from core.thinking import KNOWN_LEVELS, LEGACY_EFFORT_KEY

# Virtual model paths. The leading slash keeps them valid preset keys
# (api/presets._normalize_model_path) - nothing is ever read at this path.
PATH_PREFIX = "/strata/"
ID_PREFIX = "strata/"

# Hugging Face revisions Strata's setup pins its downloads to (setup.py
# HF_REVISIONS). Mirrored so a pre-download through llamaman fetches the same
# bytes; if upstream re-pins, setup re-checks every shard's tensor directory
# and fails loudly on a mismatch rather than serving a wrong file.
HF_REVISIONS = {
    "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF": "ed59f92082b1e93c0e96d60a8b11aab089b52f09",
    "ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF": "b22d729eae29b5796f76fb70f91aef549b9fc52c",
    "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF": "bba88856f8c3c0c9e40e45f82d05e228b814ac43",
    "unsloth/Qwen3.8-Flash-Next-GGUF": "38bb39ee97821de2c9009abb7e93950eec396e66",
    "unsloth/Qwen3.6-35B-A3B-MTP-GGUF": "5bc3e238d916f48a861bac2f8a1990a0e9b7e98d",
    # Inkling-2-Mini (data/inkling-sources.json): Strata's own .strata builds are
    # fetched from main and checked by size + SHA-256 (inkling_family.FILES), the
    # Unsloth GGUFs from the commit that table describes.
    "strata-engine/Inkling-2-Mini-Strata": "main",
    "unsloth/Inkling-2-Mini-GGUF": "800c946d7b9c830c86290df49afbbe91db8455f5",
}

INKLING_FAMILY = "inkling-2-mini"
INKLING_STRATA_REPO = "strata-engine/Inkling-2-Mini-Strata"
INKLING_GGUF_REPO = "unsloth/Inkling-2-Mini-GGUF"

# setup.py FAMILIES. `served` is the model name Strata's own /v1/models
# reports (setup.py: model_name = f"{fam['name']}-{model.lower()}").
# `subdir`: the repo keeps each size in a folder named after it.
FAMILIES = {
    "qwen": {
        "title": "Qwen3.8-Flash-Next", "served": "qwen3.8-flash-next",
        "repo": "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF", "subdir": True,
        "file": "Qwen3.8-Flash-Next-GSQ-RCO-{q}-0000{i}-of-00002.gguf", "shards": 2,
        "vision": True, "experimental": False,
    },
    "swift": {
        "title": "Swift 1.5", "served": "swift-1.5",
        "repo": "ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF", "subdir": False,
        "file": "Swift-Qwen3.8-Flash-Next-GSQ-RCO-{q}-0000{i}-of-00002.gguf", "shards": 2,
        "vision": True, "experimental": False,
    },
    "coder": {
        "title": "Qwen3.8-Flash-Next Coder", "served": "qwen3.8-flash-next-coder",
        "repo": "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF", "subdir": True,
        "file": "Qwen3.8-Flash-Next-GSQ-RCO-{q}-0000{i}-of-00002.gguf", "shards": 2,
        "vision": True, "experimental": False,
    },
    "unsloth": {
        "title": "Qwen3.8-Flash-Next (Unsloth)", "served": "qwen3.8-flash-next-unsloth",
        "repo": "unsloth/Qwen3.8-Flash-Next-GGUF", "subdir": True,
        "file": "Qwen3.8-Flash-Next-{q}-0000{i}-of-00004.gguf", "shards": 4,
        "vision": False, "experimental": False,
    },
    # setup.py OWN_PATH_FAMILIES: an engine path of its own and a single GGUF, so
    # no pack and no MTP layer to fetch, one GPU, up to PARALLEL_MAX requests at
    # once. Sizes are the family's own (`models`): this UD-Q4_K_XL is not SIZES'.
    # Images are off for now: its mmproj would need its own download and mount.
    "qwen36": {
        "title": "Qwen3.6-35B-A3B", "served": "qwen3.6-35b-a3b",
        "repo": "unsloth/Qwen3.6-35B-A3B-MTP-GGUF", "subdir": False,
        "file": "Qwen3.6-35B-A3B-{q}.gguf", "shards": 1,
        "vision": False, "experimental": False, "own_path": True, "arch": "qwen35moe",
        "models": {
            "UD-Q4_K_XL": {"download_gb": 22.9, "ram_gb": 32},
            "UD-Q6_K_XL": {"download_gb": 32.6, "ram_gb": 44},
            "Q8_0": {"download_gb": 37.8, "ram_gb": 52},
        },
    },
    # setup.py INKLING_FAMILIES: an engine program of its own (strata-inkling, the
    # image's shapes/inkling2), one file per size, its own installer
    # (install_inkling2). Run the way an own-path family is (one file mounted
    # under its published name, --gguf-dir), with per-size files and repos:
    # Strata's .strata builds and Unsloth's GGUFs. The key has dashes: it is
    # setup.py's --family, and the run config's tag is "inkling-2-mini-<size>".
    # ram_gb is setup's footprint (VRAM + RAM), rounded up.
    INKLING_FAMILY: {
        "title": "Inkling-2-Mini", "served": INKLING_FAMILY,
        "repo": INKLING_STRATA_REPO, "subdir": False,
        "file": "", "shards": 1,                         # each size names its file
        "vision": True, "experimental": False, "own_path": True, "inkling": True,
        "arch": "inkling2_loop", "max_context": 1048576, "parallel_max": 64,
        "models": {
            **{q: {"download_gb": gb, "ram_gb": ram, "file": f"Inkling-2-Mini-{q}.strata"}
               for q, gb, ram in (("SQ-20", 19.3, 20), ("SQ-15", 14.3, 15), ("SQ-10", 10.5, 11))},
            **{q: {"download_gb": gb, "ram_gb": ram, "file": f"Inkling-2-Mini-{q}.gguf",
                   "repo": INKLING_GGUF_REPO}
               for q, gb, ram in (("UD-Q8_K_XL", 22.9, 23), ("UD-Q4_K_XL", 17.6, 18),
                                  ("UD-Q4_K_M", 16.6, 17), ("UD-IQ4_XS", 15.7, 16),
                                  ("UD-Q3_K_XL", 13.6, 14), ("UD-IQ3_XXS", 11.7, 12),
                                  ("UD-Q2_K_XL", 9.1, 10), ("UD-IQ2_XXS", 8.5, 9),
                                  ("UD-IQ1_M", 8.0, 9), ("UD-IQ1_S", 7.8, 8))},
        },
    },
}

# setup.py MODELS: which families ship each size, and what it costs. A size
# may override its family's "vision", "experimental", "file" and "shards"
# (setup.py keeps those per model for the Unsloth files): read them through
# model_attr().
SIZES = {
    "Q2_0": {"families": ("qwen",), "download_gb": 66.4, "ram_gb": 48},
    "IQ2_XS": {"families": ("qwen", "swift"), "download_gb": 68.0, "ram_gb": 48},
    "IQ3_XXS": {"families": ("qwen", "swift"), "download_gb": 75.8, "ram_gb": 60},
    "IQ3_S": {"families": ("qwen",), "download_gb": 83.6, "ram_gb": 62},
    "IQ1_M": {"families": ("coder",), "download_gb": 58.4, "ram_gb": 32},
    "UD-Q4_K_XL": {"families": ("unsloth",), "download_gb": 111.3, "ram_gb": 48,
                   "vision": True, "experimental": True},
    "UD-IQ4_XS": {"families": ("unsloth",), "download_gb": 93.7, "ram_gb": 48, "vision": True,
                  "file": "Qwen3.8-Flash-Next-{q}-0000{i}-of-00003.gguf", "shards": 3},
}

_MODEL_OVERRIDES = ("vision", "experimental", "file", "shards")
# Read through model_attr() too, but only own-path families' sizes carry them
# (Inkling-2-Mini: the GGUF sizes come from another repo than the .strata ones).
_OWN_MODEL_OVERRIDES = ("file", "repo")


# setup.py: "the model's trained length; no rope scaling on this path yet", and
# PARALLEL_MAX, the most requests a config's "parallel" asks the engine for.
OWN_PATH_MAX_CONTEXT = 262144
PARALLEL_MAX = 8


# The expert types an own-path engine's native kernels take: the ones the
# published sizes use (UD-Q4_K_XL: Q4_K/Q5_K/Q6_K, UD-Q6_K_XL: Q6_K/Q8_0, Q8_0).
# A build with others (another quantizer's MTP layer in Q3_K, say) passes setup
# and then kills the engine at load: "blk.N.experts are Q3_K/Q3_K, which the
# native expert kernels do not take".
OWN_PATH_EXPERT_TYPES = frozenset({"Q4_K", "Q5_K", "Q6_K", "Q8_0"})
_EXPERT_TENSOR_RE = re.compile(r"^blk\.(\d+)\.ffn_(?:gate|up|down)_exps\.weight$")


def unsupported_expert_types(path: str) -> dict[int, list[str]]:
    """{layer: its expert types} for each layer of the GGUF at `path` with an
    expert tensor the own-path kernels don't take. {} when every one fits or the
    header can't be read (the engine then has the last word)."""
    from api.models import get_gguf_tensor_types
    bad: dict[int, set] = {}
    for name, ttype in get_gguf_tensor_types(path).items():
        m = _EXPERT_TENSOR_RE.match(name)
        if m and ttype not in OWN_PATH_EXPERT_TYPES:
            bad.setdefault(int(m.group(1)), set()).add(str(ttype))
    return {layer: sorted(types) for layer, types in sorted(bad.items())}


def is_own_path(family: str) -> bool:
    return bool(FAMILIES.get(family, {}).get("own_path"))


def is_inkling(family: str) -> bool:
    return bool(FAMILIES.get(family, {}).get("inkling"))


def is_qwen4(family: str) -> bool:
    return bool(FAMILIES.get(family, {}).get("qwen4"))


def companion_files(family: str, size: str | None = None) -> list[str]:
    """The files besides the model file that setup reads from the same folder
    (Qwen4-35B-A3B: the PLE table, the MTP sidecar, the Loop file and the
    tokenizer), as paths in the repo and in the download folder. A size may
    have its own list (Qwen4's GGUF builds: none)."""
    own = family_sizes(family).get(size, {}).get("companions") if size and family in FAMILIES else None
    return list(own if own is not None else FAMILIES.get(family, {}).get("companions") or ())


def needs_prep_dir(family: str, size: str) -> bool:
    """Setup writes prepared files beside this build's shards (Qwen4's GGUF
    builds): they need a folder of llamaman's that outlives the container."""
    return bool(family in FAMILIES and family_sizes(family).get(size, {}).get("prep"))


def is_companion_file(path: str | None) -> bool:
    """A file that comes with a Strata model but is not a model of its own
    (Qwen4-35B-A3B's PLE table is a GGUF): kept out of the model library."""
    if not isinstance(path, str):
        return False
    name = os.path.basename(path)
    return any(os.path.basename(c) == name for fam in FAMILIES.values()
               for c in [*(fam.get("companions") or ()),
                         *(p for m in (fam.get("models") or {}).values()
                           for p in [*(m.get("prepared") or ()), *(m.get("companions") or ()),
                                     *(n for names in (m.get("engrams") or {}).values() for n in names)])])


def family_options(family: str, size: str | None = None) -> dict:
    """{launch field: {"values", "default"}}: the setup choices a family (or
    one of its sizes) takes. Each also takes "", the default: no flag, so the
    image's setup picks (like the thinking override's pass-through)."""
    own = family_sizes(family).get(size, {}).get("options") if size and family in FAMILIES else None
    opts = (own if own is not None else FAMILIES.get(family, {}).get("options")) or {}
    return {k: {"values": [""] + [v for v in spec["values"] if v], "default": ""} for k, spec in opts.items()}


def kv_choices(family: str, size: str | None = None) -> list[str]:
    """The KV Cache formats setup takes for a model: every one on Flash-Next,
    what the image's engine takes for a Qwen4-35B-A3B build (#176), none for
    the other own-path families."""
    if not is_own_path(family):
        return [k for k in KV_CHOICES if k]
    return list(family_sizes(family).get(size, {}).get("kv") or ())


def download_files(family: str, size: str | None = None) -> tuple[list[str], dict]:
    """(repo paths of the companions, {file: its parts} for files held in parts)."""
    joins = FAMILIES.get(family, {}).get("joins") or {}
    paths = [p for c in companion_files(family, size) for p in joins.get(c, [c])]
    return paths, dict(joins)


def missing_companions(folder: str, family: str, size: str | None = None) -> list[str]:
    missing = [c for c in companion_files(family, size) if not os.path.isfile(os.path.join(folder, c))]
    # DeepSeek-V4.1-Flash's Engram: setup takes whichever format is there.
    engrams = family_sizes(family).get(size, {}).get("engrams") if size and family in FAMILIES else None
    if engrams and not any(all(os.path.isfile(os.path.join(folder, n)) for n in names)
                           for names in engrams.values()):
        default = family_sizes(family)[size]["engram_default"]
        missing += [n for n in engrams[default] if not os.path.isfile(os.path.join(folder, n))]
    return missing


def served_name(family: str, size: str) -> str:
    """The name Strata serves a model under: setup's <tag><build> for a family
    of the common module shape (DeepSeek-V4.1-Flash's tag isn't its key)."""
    fam = FAMILIES[family]
    if fam.get("builds"):
        return f"{fam['tag']}{size.lower()}"
    return f"{fam['served']}-{size.lower()}"


def family_max_context(family: str, size: str | None = None) -> int:
    """The most context an own-path family (or one of its sizes) takes
    (Inkling-2-Mini: 1M)."""
    own = family_sizes(family).get(size, {}).get("max_context") if size and family in FAMILIES else None
    return int(own or FAMILIES.get(family, {}).get("max_context") or OWN_PATH_MAX_CONTEXT)


def family_parallel_max(family: str) -> int:
    """The most requests at once an own-path family's engine serves
    (Inkling-2-Mini: inkling_fit.MAX_PARALLEL, 64)."""
    return int(FAMILIES.get(family, {}).get("parallel_max") or PARALLEL_MAX)


def plans_slots(family: str) -> bool:
    """Setup plans the memory for the requests at once (Inkling-2-Mini,
    Muse-Glimmer), so the count is part of the setup."""
    fam = FAMILIES.get(family, {})
    return is_inkling(family) or bool(fam.get("builds") and family_parallel_max(family) > 1)


def family_sizes(family: str) -> dict:
    """{size: its entry} for one family. An own-path family keeps its own, whose
    names may collide with SIZES'."""
    fam = FAMILIES.get(family, {})
    if fam.get("models"):
        return fam["models"]
    return {s: m for s, m in SIZES.items() if family in m["families"]}


def model_attr(family: str, size: str, key: str):
    """A size's own value for `key` (_MODEL_OVERRIDES, or _OWN_MODEL_OVERRIDES
    for an own-path family), else its family's."""
    v = family_sizes(family).get(size, {}).get(key)
    return FAMILIES[family][key] if v is None else v

# docker-entrypoint.sh's own default, and setup.py's CONTEXTS menu.
# ---------------------------------------------------------------------------
# The catalogue from the installed Strata image
# ---------------------------------------------------------------------------
# FAMILIES / SIZES / HF_REVISIONS above are a copy of setup.py's tables at
# the pinned commit. The image llamaman runs carries its own setup.py, so the
# background poller reads the tables out of it (refresh_catalogue_from_image)
# whenever the image changes and replaces these dicts in place; everything
# here reads them through those same names. Any failure keeps the built-in
# copy (logged once per image).

_BUILTIN_CATALOGUE = (copy.deepcopy(FAMILIES), copy.deepcopy(SIZES), dict(HF_REVISIONS))
_CATALOGUE_LOCK = threading.Lock()
_catalogue_state = {"image": None, "image_id": None, "source": "built-in", "error": None}

# Run inside the image (network off): print setup.py's tables as JSON.
# setup.py's main() is guarded and it imports only the standard library. It is
# /opt/strata/terminal/setup.py from 0.2.x, /opt/strata/setup.py before (the
# entrypoint below runs from the right folder). Families llamaman cannot
# download as split GGUF shards are left out, with their sizes: ready-made
# packs ("ready", no hf/file: NVFP4) and single-file models (no {i}: Gyro).
# The exception is OWN_PATH_FAMILIES (PREVIEW_FAMILIES before): a single file too,
# but one setup takes from --gguf-dir. Their sizes come from their own sha256 table.
# INKLING_FAMILIES (Inkling-2-Mini, setup.py from late 2026) is a table of its own:
# per size the file and its bytes (inkling_family), and where setup downloads each
# kind of file from (inkling_family.sources / gguf_sources, Hugging Face URLs with
# the revision in them). QWEN4_FAMILIES (Qwen4-35B-A3B, setup.py from 0.2.26) is
# one too: its .strata builds, and the files every build needs beside it (the
# PLE table, the MTP sidecar, the Loop file, the tokenizer); its Unsloth GGUF
# builds are prepared at install by tools llamaman can't run, so they stay out.
# HY4_FAMILIES (Hy4-Flash) and LING32_FAMILIES (Ling-3.2-Air) list their files
# by name with the URLs setup fetches each from (a file over 42 GB is split into
# parts, joined after download): read as "files" families, with the files a
# build needs beside it and the setup choices each takes. Hy4-Flash's GGUF
# builds (AngelSlim's) stay out like Qwen4's.
# Any other *_FAMILIES table is named in "unread", so a new family is logged
# instead of missing without a word.
_DUMP_SCRIPT = strata_scripts.script("dump.py")


def catalogue_from_dump(dump: dict) -> tuple[dict, dict, dict]:
    """setup.py's tables (as _DUMP_SCRIPT prints them) -> (FAMILIES, SIZES,
    HF_REVISIONS) in this module's shape. ValueError when they don't fit."""
    try:
        revisions = {str(k): str(v) for k, v in dump["revisions"].items()}
        families = {}
        for key, f in dump["families"].items():
            hf = str(f["hf"] or "")
            repo = next((r for r in revisions if r in hf), None)
            if not repo:
                raise ValueError(f"family {key}: no pinned revision for {hf!r}")
            file = str(f["file"] or "")
            if "{q}" not in file or "{i}" not in file:
                raise ValueError(f"family {key}: unexpected file pattern {file!r}")
            shards = int(f["shards"])
            if shards < 1:
                raise ValueError(f"family {key}: {shards} shards")
            families[str(key)] = {
                "title": str(f["title"] or key), "served": str(f["name"] or key),
                "repo": repo, "subdir": hf.endswith("{q}/"), "file": file, "shards": shards,
                "vision": bool(f["vision"]), "experimental": bool(f["experimental"]),
            }
        sizes = {}
        for key, m in dump["models"].items():
            fams = tuple(str(x) for x in m["families"])
            unknown = [x for x in fams if x not in families]
            if not fams or unknown:
                raise ValueError(f"size {key}: unknown families {unknown or fams}")
            size = {"families": fams, "download_gb": float(m["download_gb"]),
                    "ram_gb": int(m["ram_gb"])}
            for o in ("vision", "experimental"):
                if m.get(o) is not None:
                    size[o] = bool(m[o])
            if m.get("file") is not None:
                if "{q}" not in str(m["file"]) or "{i}" not in str(m["file"]):
                    raise ValueError(f"size {key}: unexpected file pattern {m['file']!r}")
                size["file"] = str(m["file"])
            if m.get("shards") is not None:
                if int(m["shards"]) < 1:
                    raise ValueError(f"size {key}: {m['shards']} shards")
                size["shards"] = int(m["shards"])
            sizes[str(key)] = size
        for key, f in (dump.get("own_path") or {}).items():
            own = _own_path_family(key, f, revisions)
            if own:
                families[str(key)] = own
        for key, f in (dump.get("inkling") or {}).items():
            ink = _inkling_family(key, f, revisions)
            if ink:
                families[str(key)] = ink
        for key, f in (dump.get("qwen4") or {}).items():
            q4 = _qwen4_family(key, f, revisions)
            if q4:
                families[str(key)] = q4
        for key, f in (dump.get("files") or {}).items():
            ff = _files_family(key, f, revisions)
            if ff:
                families[str(key)] = ff
        for key, f in (dump.get("builds") or {}).items():
            bf = _builds_family(key, f, revisions)
            old = families.get(str(key))
            if bf and old and old.get("own_path") and not old.get("builds"):
                bf = _with_strata_builds(bf, old)      # Hy4-Flash: GGUF and .strata builds
            if bf:
                families[str(key)] = bf
    except (KeyError, TypeError, AttributeError) as e:
        raise ValueError(f"unexpected table shape ({type(e).__name__}: {e})") from e
    if not families or not sizes:
        raise ValueError("empty tables")
    return families, sizes, revisions


def _own_path_family(key: str, f: dict, revisions: dict) -> dict | None:
    """One _DUMP_SCRIPT own_path entry -> a FAMILIES entry. None when it doesn't
    fit: an extra family llamaman can't use mustn't cost it the whole list."""
    from config import logger
    hf = str(f.get("hf") or "")
    repo = next((r for r in revisions if r in hf), None)
    file = str(f.get("file") or "")
    try:
        models = {str(q): {"download_gb": round(int(m["bytes"]) / 1e9, 1), "ram_gb": int(m["ram_gb"])}
                  for q, m in f["models"].items()}
    except (KeyError, TypeError, ValueError, AttributeError):
        models = {}
    if not repo or "{q}" not in file or "{i}" in file or not models:
        logger.warning("strata: leaving out own-path family %s: unexpected entry", key)
        return None
    return {
        "title": str(f.get("title") or key), "served": str(f.get("name") or key),
        "repo": repo, "subdir": False, "file": file, "shards": 1,
        # Images stay off, as in the built-in entry: see FAMILIES.
        "vision": False, "experimental": False, "own_path": True,
        "arch": str(f.get("arch") or ""), "models": models,
    }


_HF_RESOLVE_RE = re.compile(r"^https://huggingface\.co/([^/]+/[^/]+)/resolve/([^/]+)/?$")


def _hf_source(bases) -> tuple[str, str] | None:
    """(repo, revision) of the first Hugging Face download folder in `bases`
    (inkling_family's source list). None when none is one: llamaman downloads
    from Hugging Face only."""
    for base in bases or ():
        m = _HF_RESOLVE_RE.match(str(base or "").strip())
        if m:
            return m.group(1), m.group(2)
    return None


def _inkling_family(key: str, f: dict, revisions: dict) -> dict | None:
    """One _DUMP_SCRIPT inkling entry -> a FAMILIES entry, adding the repos it
    downloads from to `revisions`. None (logged) when it doesn't fit."""
    from config import logger
    strata_src = _hf_source(f.get("sources"))
    gguf_src = _hf_source(f.get("gguf_sources"))
    models = {}
    try:
        for q, m in f["models"].items():
            file = str(m["file"])
            src = gguf_src if str(m.get("format")) == "gguf" else strata_src
            if not src or not file or "/" in file:
                continue                                  # no source llamaman can fetch from
            models[str(q)] = {"download_gb": round(int(m["bytes"]) / 1e9, 1),
                              "ram_gb": int(m["ram_gb"]), "file": file, "repo": src[0]}
    except (KeyError, TypeError, ValueError, AttributeError):
        models = {}
    if not models:
        logger.warning("strata: leaving out the %s family: unexpected entry", key)
        return None
    for src in (strata_src, gguf_src):
        if src:
            revisions.setdefault(src[0], src[1])
    repo = next(iter(models.values()))["repo"]
    for m in models.values():                             # the family's own repo: no override
        if m["repo"] == repo:
            del m["repo"]
    out = {
        "title": str(f.get("title") or key), "served": str(f.get("name") or key),
        "repo": repo, "subdir": False, "file": "", "shards": 1,
        "vision": bool(f.get("vision", True)), "experimental": False, "own_path": True, "inkling": True,
        "arch": str(f.get("arch") or ""), "models": models,
    }
    for k, default in (("max_context", OWN_PATH_MAX_CONTEXT), ("parallel_max", PARALLEL_MAX)):
        try:
            out[k] = int(f.get(k) or default)
        except (TypeError, ValueError):
            out[k] = default
    return out


def _qwen4_family(key: str, f: dict, revisions: dict) -> dict | None:
    """One _DUMP_SCRIPT qwen4 entry -> a FAMILIES entry. Each build is one
    .strata file, and setup also wants, in the same folder (--gguf-dir), the
    default PLE table, the tokenizer files under tokenizer/ and, when they are
    on, the MTP sidecar and the Loop file: those are the family's
    "companions", downloaded with every build. None (logged) when it doesn't
    fit."""
    from config import logger
    src = _hf_source(f.get("sources"))
    try:
        ple_name, ple_bytes = f["ple"][f["default_ple"]]
        companions = [(str(ple_name), int(ple_bytes))]
        for k in ("mtp", "loop"):
            if k == "loop" and not f.get("loop_ready"):
                continue
            name, size = f[k]
            companions.append((str(name), int(size)))
        tok = f["tokenizer"]
        companions += [(f"{tok['dir']}/{n}", int(b)) for n, b in tok["files"].items()]
        extra = sum(b for _, b in companions)
        models = {str(b): {"download_gb": round((int(m["bytes"]) + extra) / 1e9, 1),
                           "ram_gb": int(m["ram_gb"]), "file": str(m["file"]),
                           "max_context": int(m["max_context"]),
                           "kv": [k for k in KV_CHOICES if k and k in (m.get("kv") or ())]}
                  for b, m in f["models"].items()}
        efforts = [str(e) for e in f["efforts"]]
    except (KeyError, TypeError, ValueError, AttributeError):
        models = {}
    if not src or not models or any("/" in m["file"] for m in models.values()):
        logger.warning("strata: leaving out the %s family: unexpected entry", key)
        return None
    revisions.setdefault(src[0], src[1])
    gguf = _qwen4_gguf_builds(key, f, revisions)
    models.update(gguf)
    return {
        "title": str(f.get("title") or key), "served": str(f.get("name") or key),
        "repo": src[0], "subdir": False, "file": "", "shards": 1,
        # Pictures need the engine's --vision, which the .strata builds don't take yet.
        "vision": False, "experimental": False, "own_path": True, "qwen4": True,
        "arch": str(f.get("arch") or ""), "models": models,
        "max_context": max(m["max_context"] for m in models.values()), "parallel_max": 1,
        "companions": [n for n, _ in companions], "ple": str(f["default_ple"]).lower(),
        "efforts": efforts, "default_effort": str(f.get("default_effort") or efforts[-1]),
        "loop": bool(f.get("loop_ready")),
        "gguf_builds": list(gguf),
        "options": {"strata_mtp": {"values": list(QWEN4_MTP_CHOICES), "default": "auto"},
                    "strata_loop": {"values": ["off", "on"] if f.get("loop_ready") else ["off"], "default": "off"}},
    }


def _qwen4_gguf_builds(key: str, f: dict, revisions: dict) -> dict:
    """Unsloth's Qwen4-35B-A3B GGUF builds as model entries: two shards each
    (the second holds the PLE table), from Unsloth's repo in a folder named
    after the build. Setup prepares them at install (a trunk view, a pack and
    the MTP drafter, ~20-27 GB written beside the shards: "prep"), so they
    take none of the .strata builds' companions, and no Loop file. Builds
    that don't fit are left out (logged)."""
    from config import logger
    out = {}
    repo, rev = str(f.get("gguf_repo") or ""), str(f.get("gguf_revision") or "main")
    for b, m in (f.get("gguf") or {}).items():
        try:
            b = str(b)
            shard1, shard2 = str(m["shard1"]), str(m["shard2"])
            pattern = shard1.replace("-00001-of-00002.gguf", "-0000{i}-of-00002.gguf")
            if "{i}" not in pattern or "/" in shard1 or "/" in shard2 or "\\" in shard1 + shard2:
                raise ValueError(b)
            entry = {"download_gb": round(int(m["bytes"]) / 1e9, 1), "ram_gb": int(m["ram_gb"]),
                     "file": pattern, "shards": 2, "repo": repo, "subdir": True, "format": "gguf",
                     "max_context": int(m["max_context"]), "companions": [], "prep": True,
                     "kv": [k for k in KV_CHOICES if k and k in (m.get("kv") or ())],
                     # what setup writes beside the shards: kept out of the library
                     "prepared": [str(m["trunk"])] if m.get("trunk") else [],
                     "options": {"strata_mtp": {"values": list(QWEN4_MTP_CHOICES), "default": "auto"}}}
            srcs = m.get("sources")
            if repo and str(m["remote"]) == f"{b}/{shard1}" and (
                    not srcs or [str(x or "main") for x in srcs["shard1"][:2]] == [repo, rev]):
                out[b] = entry                  # both shards from the build's folder in Unsloth's repo
                continue
            if not srcs:
                raise ValueError(b)
            # From another repo (ISTA-DASLab's, AtomicChat's...): its first file
            # from there, its word table from the folder of the Unsloth build
            # that has it. The table is saved beside the first file as its second
            # part (the library sees one whole model) and mounted under the
            # table's own name, the one setup looks for first.
            (repo1, rev1, path1), (repo2, rev2, path2) = (
                [str(x or "") for x in srcs[role]] for role in ("shard1", "shard2"))
            if not (repo1 and repo2 and _in_folder(path1) and _in_folder(path2)):
                raise ValueError(b)
            second = pattern.format(i=2)
            entry.update({"repo": repo1, "subdir": False, "mounted_as": [shard1, shard2],
                          "sources": {shard1: [repo1, rev1 or "main", path1], second: [repo2, rev2 or "main", path2]}})
            revisions.setdefault(repo1, rev1 or "main")
            out[b] = entry
        except (KeyError, TypeError, ValueError, AttributeError):
            logger.warning("strata: leaving out %s's %s build: unexpected entry", key, b)
    if any(m["repo"] == repo for m in out.values()):
        revisions.setdefault(repo, rev)
    return out


def _files_family(key: str, f: dict, revisions: dict) -> dict | None:
    """One _DUMP_SCRIPT "files" entry (Hy4-Flash, Ling-3.2-Air) -> a FAMILIES
    entry. Every build lives in one folder per family (shared_dir), so a file
    every build reads (Hy4-Flash's 68 GB Engram) is downloaded once. A file
    the repo holds in parts is in "joins". None (logged) when it doesn't fit."""
    from config import logger
    src = _hf_source([f.get("base")])
    # Builds the image still runs but no longer offers (Hy4.0's, once it names
    # no source for them) need no repo: they are never downloaded.
    kept_only = False
    try:
        kept_only = bool(f["models"]) and all(m.get("legacy") for m in f["models"].values())
        files = {str(n): (int(v["bytes"]), [str(p) for p in v["paths"]]) for n, v in f["files"].items()}
        joins = {}
        for name, (_, paths) in files.items():
            if len(paths) > 1:
                joins[name] = paths
            elif paths != [name] and not (kept_only and not src and not paths):
                raise ValueError(name)
        companions = [str(c) for c in f["companions"]]
        extra = sum(files[c][0] for c in companions)
        ctx = int(f["max_context"])
        models = {str(b): {"download_gb": round((files[m["file"]][0] + extra) / 1e9, 1),
                           "ram_gb": int(m["ram_gb"]), "file": str(m["file"]), "max_context": ctx,
                           **({"legacy": True} if m.get("legacy") else {})}
                  for b, m in f["models"].items()}
        options = {str(k): {"values": [str(v) for v in o["values"]], "default": str(o["default"])}
                   for k, o in (f.get("options") or {}).items()}
        if any(k not in OPTION_ENV or o["default"] not in o["values"] for k, o in options.items()):
            raise ValueError("options")
    except (KeyError, TypeError, ValueError, AttributeError):
        models = {}
    if not (src or kept_only) or not models or any("/" in m["file"] for m in models.values()):
        logger.warning("strata: leaving out the %s family: unexpected entry", key)
        return None
    if src:
        revisions.setdefault(src[0], src[1])
    return {
        "title": str(f.get("title") or key), "served": str(f.get("name") or key),
        "repo": src[0] if src else "", "subdir": False, "file": "", "shards": 1,
        "vision": bool(f.get("vision")), "experimental": False, "own_path": True,
        str(f.get("kind") or "files"): True,
        "arch": str(f.get("arch") or ""), "models": models, "max_context": ctx, "parallel_max": 1,
        "companions": companions, "joins": joins, "shared_dir": True, "options": options,
    }


# The families of the common module shape (_DUMP_SCRIPT "builds") llamaman runs:
# one read by the dump but not named here is left out (logged) until it is.
BUILDS_KINDS = frozenset({"glimmer", "hy4", "nemochonk", "dsv41"})
# What each takes for setup's --mtp: Muse-Glimmer's DFlash-2 drafter; Hy4.1-Flash's
# DFly2.1 drafter, auto or off (its "on" swaps it for the MTP head); NemoChonk's
# DMTP5 drafter.
_BUILDS_OPTIONS = {"glimmer": {"strata_mtp": {"values": ["auto", "on", "off"], "default": "auto"}},
                   "hy4": {"strata_mtp": {"values": ["auto", "off"], "default": "auto"}},
                   "nemochonk": {"strata_mtp": {"values": ["auto", "on", "off"], "default": "auto"}},
                   # DeepSeek-V4.1-Flash's DSpark-3 drafter: setup reads only off.
                   "dsv41": {"strata_mtp": {"values": ["auto", "off"], "default": "auto"}}}


def _in_folder(name: str) -> bool:
    """A file name that stays inside the family's folder: a/b.json, never
    /b.json, ../b.json or a\\b.json."""
    return "\\" not in name and all(p not in ("", ".", "..") for p in name.split("/"))


def _builds_family(key: str, f: dict, revisions: dict) -> dict | None:
    """One _DUMP_SCRIPT "builds" entry (Muse-Glimmer) -> a FAMILIES entry. Every
    build lives in the family's folder (shared_dir), where setup finds its files
    by name; each file is fetched from its own repo ("sources": {name: [repo,
    revision, path]}). A build whose model file is not at its repo's root is
    left out: the downloader writes it under its path in the repo. None (logged)
    when the family doesn't fit or llamaman doesn't run it yet."""
    from config import logger
    kind = str(f.get("kind") or "")
    if kind not in BUILDS_KINDS:
        logger.warning("strata: leaving out the %s family: llamaman doesn't run it yet", key)
        return None
    try:
        ctx, models = int(f["max_context"]), {}
        for b, m in f["models"].items():
            files = {str(n): (int(v["bytes"]), str(v["repo"]), str(v["revision"]), str(v["path"]))
                     for n, v in m["files"].items()}
            # DeepSeek-V4.1-Flash's Engram table, in the format picked at download.
            engrams = {str(fmt): (int(e["bytes"]), {str(n): (str(v["repo"]), str(v["revision"]), str(v["path"]))
                                                     for n, v in e["files"].items()})
                       for fmt, e in (m.get("engrams") or {}).items()}
            held_by = {**{n: v[3] for n, v in files.items()},
                       **{n: v[2] for _, names in engrams.values() for n, v in names.items()}}
            model_file = str(m["file"])
            # The model file at its repo's root, maybe under another name there
            # (NemoChonk's CHiPS packs); any other file where the repo keeps it
            # (NemoChonk's tokenizer/ folder), which is where setup reads it.
            held = files[model_file][3] if model_file in files else ""
            if not held or "/" in model_file or "/" in held or not _in_folder(held) \
                    or any(not _in_folder(n) or ("/" in n and n != path)
                           for n, path in held_by.items() if n != model_file) \
                    or (engrams and str(m.get("engram_default")) not in engrams):
                logger.warning("strata: leaving out %s's %s build: unexpected entry", key, b)
                continue
            own_bytes = sum(v[0] for v in files.values())
            models[str(b)] = {
                "download_gb": round(own_bytes / 1e9, 1),
                "ram_gb": int(m["ram_gb"]), "file": model_file, "repo": files[model_file][1],
                "companions": [n for n in files if n != model_file],
                "sources": {**{n: list(v[1:]) for n, v in files.items()},
                            **{n: list(v) for _, names in engrams.values() for n, v in names.items()}},
                "max_context": ctx,
            }
            if engrams:
                default = str(m["engram_default"])
                models[str(b)].update({
                    "engrams": {fmt: list(names) for fmt, (_, names) in engrams.items()},
                    "engram_default": default,
                    # The whole download with each format's table.
                    "engram_gb": {fmt: round((own_bytes + n) / 1e9, 1) for fmt, (n, _) in engrams.items()},
                })
                models[str(b)]["download_gb"] = models[str(b)]["engram_gb"][default]
        for m in models.values():
            for repo, rev, _ in m["sources"].values():
                revisions.setdefault(repo, rev)
        result = {
            "title": str(f.get("title") or key), "served": str(f.get("name") or key),
            "repo": next(iter(models.values()))["repo"] if models else "", "subdir": False,
            "file": "", "shards": 1, "vision": bool(f.get("vision")), "experimental": False,
            "own_path": True, "builds": True, kind: True, "arch": str(f.get("arch") or ""),
            "tag": str(f.get("tag") or f"{key}-"), "models": models, "max_context": ctx,
            "parallel_max": max(1, int(f["parallel_max"])),
            "efforts": [str(x) for x in f.get("levels") or ()],
            "shared_dir": True, "options": copy.deepcopy(_BUILDS_OPTIONS.get(kind, {})),
        }
    except (KeyError, TypeError, ValueError, AttributeError):
        result = None
    if not result or not result["models"]:
        logger.warning("strata: leaving out the %s family: unexpected entry", key)
        return None
    return result


def _with_strata_builds(bf: dict, old: dict) -> dict:
    """A family the dump read both ways (Hy4-Flash from 0.2.44: Hy4.1's GGUF
    builds and Hy4.0's .strata ones): one family, one folder. Each .strata build
    keeps its own repo, companions (the Engram), pictures and choices; one of
    the table's legacy_models ("legacy") is listed only once downloaded."""
    for size, m in old["models"].items():
        if size not in bf["models"]:
            bf["models"][size] = {**m, "repo": old["repo"], "companions": list(old.get("companions") or ()),
                                  "vision": bool(old.get("vision")), "options": copy.deepcopy(old.get("options") or {})}
    bf["joins"] = dict(old.get("joins") or {})
    return bf


def _apply_catalogue(families: dict, sizes: dict, revisions: dict) -> None:
    global _published_index
    with _CATALOGUE_LOCK:
        FAMILIES.clear()
        FAMILIES.update(families)
        SIZES.clear()
        SIZES.update(sizes)
        HF_REVISIONS.clear()
        HF_REVISIONS.update(revisions)
        _published_index = None  # rebuilt lazily from the new tables (#185)


def _catalogue_cache_file() -> str:
    from config import DATA_DIR
    return os.path.join(DATA_DIR, "strata_catalogue.json")


def catalogue_source() -> dict:
    """Where the current tables came from, for /api/engines."""
    return dict(_catalogue_state)


# Bumped when _DUMP_SCRIPT prints more, so a cached dump of the same image is
# read again (2: per-model vision / experimental / file / shards; 3: 0.2.x
# images, packs and single-file families left out; 4: own-path families;
# 5: Inkling-2-Mini; 6: Qwen4-35B-A3B, unread tables; 9: Qwen4's K/V formats;
# 10: families of the common module shape, read as their files: Muse-Glimmer;
# 11: Hy4.1-Flash, NemoChonk, DeepSeek's Engram formats, Qwen4's GGUF sources).
_DUMP_VERSION = 11


def _cache_key(image_id: str) -> str:
    return f"{image_id}#v{_DUMP_VERSION}"


def image_candidates() -> list[str]:
    """Strata images this node may launch, preferred first: STRATA_IMAGE, the
    image built from the repository, then the ones pulled in Settings."""
    names = [rs.strata_image(), rs.strata_build_image()]
    try:
        from api.images import tracked_images
        names += tracked_images("strata")
    except Exception:
        pass
    return list(dict.fromkeys(n for n in names if n))


def resolve_image() -> str:
    """The image Strata launches use by default: the first candidate on the
    node, as of the poller's last pass (rs.strata_image() when none is)."""
    return _catalogue_state.get("image") or rs.strata_image()


def refresh_catalogue_from_image() -> None:
    """Find the Strata image to use (resolve_image) and read the tables from
    it when its id changed (cheap when it didn't: one lookup per candidate).
    Called by the background poller, and after a build or pull."""
    from config import logger
    if not rs.strata_enabled():
        return
    import docker
    from core.helpers import get_docker_client
    image_name = image_id = None
    why = "Strata image not built or pulled on this node"
    try:
        client = get_docker_client()
        for name in image_candidates():
            try:
                image_id = client.images.get(name).id
                image_name = name
                break
            except docker.errors.ImageNotFound:
                continue
    except Exception as e:
        why = f"Docker unavailable ({type(e).__name__})"
    if image_id is None:
        if _catalogue_state["source"] != "built-in" or _catalogue_state["error"] != why \
                or _catalogue_state["image"] is not None:
            _apply_catalogue(*copy.deepcopy(_BUILTIN_CATALOGUE))
            _catalogue_state.update(image=None, image_id=None, source="built-in", error=why)
        return
    if image_id == _catalogue_state["image_id"] and image_name == _catalogue_state["image"]:
        return

    try:
        with open(_catalogue_cache_file()) as f:
            cache = json.load(f)
        cache = cache if isinstance(cache, dict) else {}
    except (OSError, ValueError):
        cache = {}
    try:
        dump = cache.get(_cache_key(image_id))
        if dump is None:
            out = client.containers.run(
                image_name, remove=True, network_disabled=True, stdout=True, stderr=False,
                entrypoint=["sh", "-c", 'if [ -x /opt/strata/terminal/python/bin/python3 ]; then '
                                        'cd /opt/strata/terminal && exec python/bin/python3 -c "$LLAMAMAN_DUMP"; fi; '
                                        'cd /opt/strata && { .venv/bin/python -c "$LLAMAMAN_DUMP" 2>/dev/null '
                                        '|| python3 -c "$LLAMAMAN_DUMP"; }'],
                environment={"LLAMAMAN_DUMP": _DUMP_SCRIPT},
            )
            dump = json.loads(out.decode("utf-8", "replace").strip().splitlines()[-1])
        tables = catalogue_from_dump(dump)
        if dump.get("unread"):
            logger.warning("strata: %s lists model families llamaman doesn't support yet (%s); "
                           "they are not offered", image_name, ", ".join(dump["unread"]))
    except Exception as e:
        why = f"could not read the model list from {image_name}: {e}"
        logger.warning("strata: %s - using the built-in list", why)
        _apply_catalogue(*copy.deepcopy(_BUILTIN_CATALOGUE))
        _catalogue_state.update(image=image_name, image_id=image_id, source="built-in", error=why)
        return
    _apply_catalogue(*tables)
    _catalogue_state.update(image=image_name, image_id=image_id, source="image", error=None)
    if _cache_key(image_id) not in cache:
        cache = {_cache_key(image_id): dump}         # only the current image's
        try:
            tmp = _catalogue_cache_file() + ".tmp"
            with open(tmp, "w") as f:
                json.dump(cache, f)
            os.replace(tmp, _catalogue_cache_file())
        except OSError:
            pass
    logger.info("strata: model list read from %s (%s): %d models",
                image_name, image_id[:19], len(catalogue()))


DEFAULT_CONTEXT = 32768
# STRATA_ROUTE_TAIL_SKIP: "" or "0" = off (Strata's default from 0.2.17), 1-9 = skip
# experts every token routes at that rank or lower (7 = upstream's "On").
ROUTE_TAIL_SKIP_CHOICES = ("", *(str(i) for i in range(10)))
# The engine's conversation cache (#174): the RAM that holds conversations set
# aside while another request runs (--conversation-cache-mib, 0 = off) and how
# many it keeps (--conversation-cache-slots). Empty: Strata's own choice.
CONV_CACHE_MIB_MAX = 1048576
CONV_CACHE_SLOTS_MAX = 64

CONTEXT_CHOICES = (8192, 32768, 65536, 131072, 262144, 393216, 524288, 1048576)
# The most of it a Flash-Next family is offered (setup.py's CONTEXTS menu).
FLASH_NEXT_MAX_CONTEXT = 524288
# Qwen4-35B-A3B's draft layer (setup.py --mtp): auto lets the engine decide.
QWEN4_MTP_CHOICES = ("auto", "on", "off")
# A family's setup choices (family_options) and the ENTRY_SCRIPT variable each
# is passed in: Qwen4-35B-A3B's MTP and Loop; Ling-3.2-Air's thinking, MTP and
# memory tier. Qwen4's thinking effort is the Thinking override's (#176).
OPTION_ENV = {"strata_mtp": "MTP", "strata_loop": "LOOP",
              "strata_thinking": "THINKING", "strata_tier": "TIER"}
VISION_CHOICES = ("no", "yes", "cpu")
KV_CHOICES = ("", "int8", "q4_0", "k8v4")
LOW_RAM_CHOICES = ("auto", "on", "off")

# Below this a memory limit is very likely to starve even LOW_RAM=on (the UI
# warns; the API does not refuse - the operator may know their model).
MEMORY_WARN_GB = 64

_SETUPS_LOCK = threading.Lock()


_SHARD_RE = re.compile(r"^(?P<stem>.+)-(?P<i>\d{5})-of-(?P<n>\d{5})\.gguf$", re.IGNORECASE)
# The quantization at the end of a shard's stem (setup.py GGUF_QUANT):
# "...-GSQ-RCO-IQ3_S", "...-UD-Q4_K_XL".
_QUANT_RE = re.compile(r"(?<![A-Za-z0-9])((?:UD-)?I?Q\d+(?:_[A-Za-z0-9]+)*)$", re.IGNORECASE)


# {published shard name: (family, size)} over the current catalogue, in the
# same first-match iteration order as the scan below replaces (#185). Rebuilt
# lazily; _apply_catalogue (the only runtime writer of FAMILIES/SIZES) drops
# it under the same lock the tables are swapped under.
_published_index: dict[str, tuple[str, str]] | None = None


def _published_name_index() -> dict[str, tuple[str, str]]:
    global _published_index
    idx = _published_index
    if idx is None:
        # Built under the lock _apply_catalogue swaps the tables under: a
        # build can then neither read half-swapped tables nor store an index
        # of the old catalogue after a refresh dropped it. Building is a walk
        # over the catalogue (well under a millisecond), once per refresh.
        with _CATALOGUE_LOCK:
            idx = _published_index
            if idx is None:
                idx = {}
                for family in FAMILIES:
                    for size in family_sizes(family):
                        for fname in shard_files(family, size):
                            idx.setdefault(fname, (family, size))
                _published_index = idx
    return idx


def model_for_file(path: str | None) -> tuple[str, str] | None:
    """A shard of a model Strata runs -> (family, size); else None.

    The published file names match exactly. Any other name matches when it
    is split like the published files and ends in a quant Strata runs (a
    renamed copy or another upload of the same files): setup.py reads the
    shard count from the name and runs only its own quants
    (SUPPORTED_GGUFS), so a different split or quant is not offered. Sizes
    two families share (IQ2_XS, IQ3_XXS) are Swift's when the name says so."""
    if not isinstance(path, str):
        return None
    name = os.path.basename(path)
    hit = _published_name_index().get(name)
    if hit is not None:
        return hit
    if not name.lower().endswith(".gguf"):
        return None
    m = _SHARD_RE.match(name)
    if not m:
        return _own_path_model_for_file(path, name)
    q = _QUANT_RE.search(m.group("stem"))
    size = next((s for s in SIZES if q and s.lower() == q.group(1).lower()), None)
    if not size:
        return None
    families = SIZES[size]["families"]
    lowered = name.lower()
    family = next((f for f in families if f != "qwen" and f in lowered), None) \
        or ("qwen" if "qwen" in families else (families[0] if len(families) == 1 else None))
    if not family or int(m.group("n")) != model_attr(family, size, "shards"):
        return None
    return family, size


def _own_path_model_for_file(path: str, name: str) -> tuple[str, str] | None:
    """An unsplit GGUF -> (own-path family, size). A fine-tune counts (setup warns
    about a different build and never refuses one) if it ends in a size the family
    publishes, the only sizes setup takes, and is that model: by name, else by the
    GGUF's architecture, which is what Strata's own preflight goes by."""
    q = _QUANT_RE.search(name[:-len(".gguf")])
    if not q:
        return None
    for family, fam in FAMILIES.items():
        if not fam.get("own_path"):
            continue
        size = next((s for s in fam["models"] if s.lower() == q.group(1).lower()), None)
        if not size:
            continue
        served = fam["served"]
        hints = (served, served.partition("-")[2])
        if any(h and h in name.lower() for h in hints) or _gguf_arch(path) == fam.get("arch"):
            return family, size
    return None


def _gguf_arch(path: str) -> str | None:
    from api.models import get_cached_gguf_metadata
    try:
        return get_cached_gguf_metadata(path).get("general.architecture")
    except Exception:
        return None


def _shard_pairs(path: str, parsed: tuple[str, str]) -> list[tuple[str, str]]:
    """(the sibling shard's path, its published name) for every shard of the
    model `path` belongs to, whether or not they exist."""
    files, published = shard_files(*parsed), mount_names(*parsed)
    name = os.path.basename(path)
    if name in files:
        own = files
    elif not _SHARD_RE.match(name):
        own = [name]                 # a single file under its own name
    else:
        stem = _SHARD_RE.match(name).group("stem")
        own = ["%s-%05d-of-%05d.gguf" % (stem, i, len(files)) for i in range(1, len(files) + 1)]
    d = os.path.dirname(path)
    return [(os.path.join(d, n), pub) for n, pub in zip(own, published)]


def shard_mounts_for_file(path: str | None) -> list[tuple[str, str]] | None:
    """Every shard of the model `path` is a shard of, as (path, the
    published name setup.py looks for), when all are next to it; else None."""
    parsed = model_for_file(path)
    if not parsed:
        return None
    pairs = _shard_pairs(path, parsed)
    return pairs if all(os.path.isfile(f) for f, _ in pairs) else None


def shards_dir_for_file(path: str | None) -> str | None:
    """The folder of a downloaded shard when every shard of its model is
    there, else None."""
    mounts = shard_mounts_for_file(path)
    return os.path.dirname(mounts[0][0]) if mounts else None


def parse_model_path(model_path: str | None) -> tuple[str, str] | None:
    """'/strata/qwen-IQ2_XS' (or the id 'strata/qwen-IQ2_XS', or a downloaded
    shard file of it) -> ('qwen', 'IQ2_XS'). None when it isn't a Strata
    model in the catalogue. Sizes may have '-' ('UD-Q4_K_XL') and so may a
    family ('inkling-2-mini'), so the longest family key that prefixes it wins."""
    if not isinstance(model_path, str):
        return None
    p = model_path.strip()
    if p.startswith(PATH_PREFIX):
        rest = p[len(PATH_PREFIX):]
    elif p.lower().startswith(ID_PREFIX):
        rest = p[len(ID_PREFIX):]
    else:
        return model_for_file(p)
    lowered = rest.lower()
    family = max((f for f in FAMILIES if lowered.startswith(f.lower() + "-")), key=len, default=None)
    if family is None:
        return None
    size = rest[len(family) + 1:]
    size_key = next((s for s in family_sizes(family) if s.lower() == size.lower()), None)
    return (family, size_key) if size_key else None


def model_path_for(family: str, size: str) -> str:
    return f"{PATH_PREFIX}{family}-{size}"


def model_id_for(family: str, size: str) -> str:
    return f"{ID_PREFIX}{family}-{size}"


def setup_tag(family: str, size: str) -> str:
    """docker-entrypoint.sh's tag: qwen has an empty family prefix; a family
    of the common module shape has setup's own (ENTRY_SCRIPT's TAG)."""
    fam = FAMILIES.get(family, {})
    prefix = "" if family == "qwen" else (fam.get("tag") or f"{family}-") if fam.get("builds") else f"{family}-"
    return f"{prefix}{size.lower()}"


def shard_files(family: str, size: str) -> list[str]:
    file = model_attr(family, size, "file")
    return [file.format(q=size, i=i) for i in range(1, model_attr(family, size, "shards") + 1)]


def mount_names(family: str, size: str) -> list[str]:
    """The names setup finds the shards under in the container: their own,
    or a size's "mounted_as" (a Qwen4 GGUF build's word table, saved as the
    build's second part, is read under the table's own name)."""
    return list(family_sizes(family).get(size, {}).get("mounted_as") or shard_files(family, size))


def repo_files(family: str, size: str) -> list[str]:
    """The shards' paths inside their Hugging Face repo."""
    prefix = f"{size}/" if model_attr(family, size, "subdir") else ""
    return [prefix + f for f in shard_files(family, size)]


def catalogue() -> list[dict]:
    """Every family x size Strata can set up, as virtual model entries."""
    out = []
    for family, fam in FAMILIES.items():
        for size, meta in family_sizes(family).items():
            if meta.get("legacy") and local_shard_dir(family, size) is None:
                continue
            out.append({
                "id": model_id_for(family, size),
                "path": model_path_for(family, size),
                "family": family,
                "size": size,
                "title": f"{fam['title']} {size}",
                "served_name": served_name(family, size),
                "tag": setup_tag(family, size),
                "download_gb": meta["download_gb"],
                "ram_gb": meta["ram_gb"],
                "vision": model_attr(family, size, "vision"),
                "experimental": model_attr(family, size, "experimental"),
                "own_path": is_own_path(family),
            })
    return out


def shards_base_dir(family: str, size: str) -> str:
    """Where llamaman keeps this model's shards: MODELS_DIR/strata/<tag>, or
    MODELS_DIR/strata/<family> for a family whose builds share files."""
    from config import MODELS_DIR
    if FAMILIES.get(family, {}).get("shared_dir"):
        return os.path.join(MODELS_DIR, "strata", family)
    return os.path.join(MODELS_DIR, "strata", setup_tag(family, size))


def model_download(family: str, size: str) -> dict | None:
    """The newest llamaman download record for this model's shards."""
    from core.state import downloads, downloads_lock
    model_id = model_id_for(family, size)
    with downloads_lock:
        mine = [dict(d) for d in downloads.values() if d.get("engine_model") == model_id]
    if not mine:
        return None
    return max(mine, key=lambda d: d.get("started_at") or 0)


def local_shard_dir(family: str, size: str) -> str | None:
    """The directory (as llamaman sees it) holding every shard of this model
    under MODELS_DIR/strata/<tag>/, or None. Looks in that folder and one
    level below it, because llamaman's downloader keeps a repo's size folder
    (e.g. .../iq2_xs/IQ2_XS/<shards>).

    A llamaman download of the shards that hasn't completed means the files
    may be partial (the downloader writes under the final names), so they
    are not offered to Strata until it finishes."""
    base = shards_base_dir(family, size)
    dl = model_download(family, size)
    if dl and dl.get("status") != "completed":
        return None
    names = shard_files(family, size)
    candidates = [base]
    try:
        candidates += sorted(os.path.join(base, d) for d in os.listdir(base)
                             if os.path.isdir(os.path.join(base, d)))
    except OSError:
        return None
    for d in candidates:
        if all(os.path.isfile(os.path.join(d, n)) for n in names) and not missing_companions(d, family, size):
            return d
    return None


def _host_path_for_models_subdir(path: str) -> str:
    """Translate a path under MODELS_DIR into the same path under
    HOST_MODELS_DIR (the Docker daemon's view)."""
    from config import HOST_MODELS_DIR, MODELS_DIR
    rel = os.path.relpath(path, MODELS_DIR)
    return os.path.join(HOST_MODELS_DIR, rel)


# ---------------------------------------------------------------------------
# Load-stage detection from the container log
# ---------------------------------------------------------------------------

_STEP_RE = re.compile(r"=== Step (\d+): (.+?) ===")
_PROGRESS_RE = re.compile(r"([\w.\-]+\.gguf|[\w .\-]+): +([\d.]+) / ([\d.]+) GB \((\d+)%\)")
_STAGE_BY_STEP = {1: "setting up", 2: "setting up", 3: "setting up", 4: "setting up",
                  5: "downloading", 6: "preparing pack", 7: "loading"}
# setup.py install_own_path, on an image whose engine doesn't have the family yet.
_ENGINE_TOO_OLD_RE = re.compile(r"this engine \(.*?\) does not run (.+?) yet")


def load_stage_from_log(text: str) -> dict | None:
    """Best-effort 'where is the first start' from the tail of the container
    log: setup's '=== Step N: ... ===' headers (setup.py step()), download()'s
    carriage-return progress line, and the server's 'loading the model'.

    Returns {"stage": ..., "detail": ..., "percent": int|None} or None when
    nothing recognizable has been printed yet."""
    if not text:
        return None
    if "Setup stopped" in text[-4000:]:
        old = _ENGINE_TOO_OLD_RE.search(text[-4000:])
        detail = f"this Strata image can't run {old.group(1)} yet: update it" if old else "see the log"
        return {"stage": "setup failed", "detail": detail, "percent": None}
    stage, detail, percent = None, "", None
    step_pos = -1
    for m in _STEP_RE.finditer(text):
        step_pos = m.end()
        stage = _STAGE_BY_STEP.get(int(m.group(1)), "setting up")
        detail = m.group(2)
        if "start script" in detail:     # an own-path family's last step: nothing is loading yet
            stage = "setting up"
    load_pos = max(text.rfind("loading the model"), text.rfind("loading the vision encoder"))
    if load_pos > step_pos:
        stage, detail = "loading", "loading the model into RAM and VRAM"
    if stage == "downloading":
        # download() redraws one line with '\r'; the newest segment wins.
        tail = text[step_pos:].replace("\r", "\n").splitlines()
        for line in reversed(tail):
            m = _PROGRESS_RE.search(line)
            if m:
                percent = int(m.group(4))
                detail = f"{m.group(1).strip()}: {m.group(2)} / {m.group(3)} GB"
                break
    if stage is None:
        if "Setting up " in text:
            stage, detail = "setting up", ""
        else:
            return None
    return {"stage": stage, "detail": detail, "percent": percent}


def read_log_tail(path: str, max_bytes: int = 64 * 1024) -> str:
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            return f.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


# ---------------------------------------------------------------------------
# The container's entrypoint
# ---------------------------------------------------------------------------

# Where the shards are mounted (GGUF_DIR).
GGUF_MOUNT = "/models"

# sh -c, under Docker's init (container_spec). The variables are
# StrataEngine.environment()'s; the flags are setup.py's (0.1.x
# docker-entrypoint.sh passed the same ones). The run config is named like
# setup.py names it (home() / f"strata-{tag.lower()}.json"); the server is
# started on that file, not through setup.py's start path, which starts the
# newest strata-*.json and the volume may hold several models'.
#
# serve/server.py refuses a non-loopback bind without an API key
# (server.py main(): "a non-loopback bind requires an inference API key"), and
# llamaman sends backends no key. So the server binds 127.0.0.1:SERVE_PORT and
# RELAY_SCRIPT carries PORT on every address to it. The server's Host check
# still applies (STRATA_ALLOWED_HOSTS).
SERVE_PORT = 8081

# Plain TCP relay 0.0.0.0:PORT -> 127.0.0.1:SERVE_PORT. A connection made
# before the server listens is closed, which the health poller reads as
# "starting", as it read the refused port before.
RELAY_SCRIPT = strata_scripts.script("relay.py")

# The conversation cache settings (#174), run by ENTRY_SCRIPT at every start
# with the run config's path: CONV_CACHE_MIB / CONV_CACHE_SLOTS become engine
# options in the config's "user_args", which Strata's server lays over its own
# arguments at every start and setup keeps (strata_control/user_args.py). An
# option goes in only when the engine program has it, the check Strata makes
# itself before passing one (serve/server.py conversation_cache_min_tokens_args):
# an engine without it stops on the unknown option (strata-q4-lite has no
# --conversation-cache-slots). The options written are listed under
# "llamaman_user_args", so clearing a setting takes them out again and leaves
# any a person added by hand.
CONV_CACHE_SCRIPT = strata_scripts.script("conv_cache.py")

ENTRY_SCRIPT = strata_scripts.script("entry.sh")


# ---------------------------------------------------------------------------
# The engine
# ---------------------------------------------------------------------------

class StrataEngine(Engine):
    name = "strata"
    label = "Strata"
    # docker-entrypoint.sh PORT; kept equal to llama-server's so
    # resolve_llama_endpoint's in-Docker port applies unchanged.
    internal_port = 8080
    default_ctx_size = DEFAULT_CONTEXT
    capabilities = {
        "max_concurrency": 1,
        "supports_gpu_layers": False,
        "supports_spec_decoding": False,   # it runs its own MTP drafting
        "supports_embeddings": False,
        "virtual_models": True,
        # Instances of one model share its pack and run config on /data;
        # two at once would run setup over the same files.
        "single_instance_per_model": True,
    }
    option_keys = ("strata_vision", "strata_kv", "strata_low_ram", "strata_layer_split",
                   "strata_watchdog_s", "strata_watchdog_io_s", "strata_parallel",
                   "strata_route_tail_skip", "strata_mtp", "strata_loop",
                   "strata_thinking", "strata_tier", "strata_conv_cache_mib", "strata_conv_cache_slots")
    launch_fields = frozenset({
        "ctx_size", "memory_limit", "gpu_devices", "image",
        "idle_timeout_min", "max_concurrent", "max_queue_depth",
        "share_queue", "share_queue_group", "share_queue_fallback",
        "auto_restart_on_crash", "exclude_from_max_models",
        "proxy_sampling_override_enabled", "proxy_sampling_temperature",
        "proxy_sampling_top_k", "proxy_sampling_top_p",
        "proxy_sampling_presence_penalty", "proxy_sampling_repeat_penalty",
        "loop_detect_enabled", "loop_detect_min_chunk_chars",
        "loop_detect_min_repetitions", "loop_detect_max_buffer_chars",
        "loop_detect_scan_interval_s", "loop_detect_scan_every_n_tokens",
        "thinking_override",
        "thinking_budget_tokens_override", "max_tokens_override", "token_limit_mode",
        "pdf_input_enabled", "pdf_extract_text_first", "pdf_dpi", "pdf_max_pages",
        "strata_vision", "strata_kv", "strata_low_ram", "strata_layer_split",
        "strata_watchdog_s", "strata_watchdog_io_s", "strata_parallel",
        "strata_route_tail_skip", "strata_mtp", "strata_loop",
        "strata_thinking", "strata_tier", "strata_conv_cache_mib", "strata_conv_cache_slots",
    })

    def thinking_levels(self, model_path: str | None) -> tuple | None:
        # A family with levels of its own: Qwen4-35B-A3B has no medium and an
        # xhigh (qwen4_family.EFFORTS), Muse-Glimmer low to xhigh.
        parsed = parse_model_path(model_path)
        if not parsed:
            return None
        efforts = list(FAMILIES[parsed[0]].get("efforts") or ())
        # NemoChonk's (and DeepSeek-V4.1-Flash's) top level is max; Strata's
        # server reads xhigh, llamaMan's top level, as max for them.
        if "max" in efforts and "xhigh" not in efforts:
            efforts[efforts.index("max")] = "xhigh"
        return tuple(e for e in efforts if e in KNOWN_LEVELS) or None

    def max_concurrency_for(self, config: dict, model_path: str | None = None) -> int:
        # One request at a time, except an own-path family with strata_parallel
        # slots. The gate follows the slots, so there is one source of truth.
        parsed = parse_model_path(model_path)
        if parsed and is_own_path(parsed[0]):
            return self._parallel(config, parsed[0])
        return 1

    @staticmethod
    def _parallel(config: dict, family: str | None = None) -> int:
        cap = family_parallel_max(family) if family else PARALLEL_MAX
        try:
            return min(cap, max(1, int(config.get("strata_parallel") or 1)))
        except (TypeError, ValueError):
            return 1

    # ------------------------------------------------------------- paths/ids
    def owns_model_path(self, model_path: str | None) -> bool:
        # Only the ids: a downloaded shard file is a plain file (llama.cpp by
        # default) that Strata can run when the engine is picked for it.
        # Order matters for speed (#185): the cheap prefix test must run
        # first, or every plain library path pays a full model_for_file scan
        # whose result this line then throws away. Same result either way -
        # the operands are pure booleans.
        return (str(model_path).startswith(PATH_PREFIX)
                and parse_model_path(model_path) is not None)

    def file_model_id(self, path: str) -> str | None:
        parsed = model_for_file(path)
        return model_id_for(*parsed) if parsed else None

    def is_companion_file(self, path: str) -> bool:
        return is_companion_file(path)

    def is_companion_folder(self, path: str) -> bool:
        # llamaman's folders for Strata's builds (MODELS_DIR/strata/): the
        # shards, the files beside them and what setup prepares there. A
        # config.json in them is setup's, never a model of its own.
        from config import MODELS_DIR
        root = os.path.join(os.path.abspath(MODELS_DIR), "strata")
        p = os.path.abspath(path)
        return p == root or p.startswith(root + os.sep)

    def display_name(self, model_path: str) -> str:
        parsed = parse_model_path(model_path)
        return model_id_for(*parsed) if parsed else super().display_name(model_path)

    def virtual_models(self) -> list[dict]:
        out = []
        for m in catalogue():
            size_bytes = int(m["download_gb"] * 1e9)
            max_ctx = family_max_context(m["family"], m["size"]) if m["own_path"] else FLASH_NEXT_MAX_CONTEXT
            out.append({
                "name": m["id"],
                "path": m["path"],
                "type": "strata",
                "engine": self.name,
                "quant": m["size"],
                "size_bytes": size_bytes,
                "size_display": f"~{m['download_gb']:.0f} GB",
                "title": m["title"],
                "family": m["family"],
                "served_name": m["served_name"],
                "ram_gb": m["ram_gb"],
                "vision": m["vision"],
                "experimental": m["experimental"],
                "own_path": m["own_path"],
                "max_context": max_ctx if m["own_path"] else None,
                "context_choices": [c for c in CONTEXT_CHOICES if c <= max_ctx],
                "parallel_max": family_parallel_max(m["family"]) if m["own_path"] else 1,
                "local_shards": local_shard_dir(m["family"], m["size"]) is not None,
                "download": self._download_summary(m["family"], m["size"]),
                # The setup choices the launch form shows for this family.
                "options": family_options(m["family"], m["size"]),
                "kv_choices": kv_choices(m["family"], m["size"]),
                # The Thinking levels of a family with its own (None: the usual).
                "thinking_levels": self.thinking_levels(m["path"]),
                # DeepSeek-V4.1-Flash's Engram formats, picked at download.
                **({"engrams": [{"id": fmt, "download_gb": gb}
                                for fmt, gb in family_sizes(m["family"])[m["size"]]["engram_gb"].items()]}
                   if family_sizes(m["family"])[m["size"]].get("engrams") else {}),
            })
        return out

    @staticmethod
    def _download_summary(family: str, size: str) -> dict | None:
        dl = model_download(family, size)
        return {"id": dl["id"], "status": dl.get("status")} if dl else None

    def canonical_model_path(self, name: str) -> str | None:
        parsed = parse_model_path(name)
        return model_path_for(*parsed) if parsed else None

    def engram_formats(self, model_path: str) -> list[str]:
        """The Engram formats a model's download offers (DeepSeek-V4.1-Flash)."""
        parsed = parse_model_path(model_path)
        return list(family_sizes(parsed[0])[parsed[1]].get("engrams") or ()) if parsed else []

    def download_plan(self, model_path: str, engram: str | None = None) -> dict | None:
        parsed = parse_model_path(model_path)
        if not parsed:
            return None
        family, size = parsed
        if family_sizes(family)[size].get("legacy"):
            return None                     # setup still runs it; it is no longer offered
        engrams = family_sizes(family)[size].get("engrams") or {}
        if engram and engram not in engrams:
            return None
        engram = engram or family_sizes(family)[size].get("engram_default")
        repo = model_attr(family, size, "repo")
        revision = HF_REVISIONS[repo]
        extra, sources = download_files(family, size)[0], []
        own = family_sizes(family)[size].get("sources")
        held = ""
        if own:
            # Each file from its own repo (Muse-Glimmer's Unsloth builds read the
            # drafter and the picture reader from ISTA-DASLab's).
            model_file = shard_files(family, size)[0]
            revision, held = own[model_file][1], own[model_file][2]
            # Its other parts from their own sources (a Qwen4 GGUF build's word table).
            others = [n for n in shard_files(family, size)[1:] if n in own]
            wanted = [*others, *companion_files(family, size), *engrams.get(engram, ())]
            extra = [n for n in wanted if own[n] == [repo, revision, n]]
            sources = [{"name": n, "repo": own[n][0], "revision": own[n][1], "path": own[n][2]}
                       for n in wanted if n not in extra]
            # Saved under its own name when its repo holds it under another
            # (NemoChonk's CHiPS packs carry the official pack's name there),
            # and fetched alone when its other parts come from elsewhere: the
            # repo's own second part may not be the build's (ukisai's 41 GB one).
            held = "" if held == model_file and not others else held
        return {
            "repo_id": repo,
            # Shard 1: the downloader expands a split GGUF to all its shards.
            "filename": repo_files(family, size)[0],
            "revision": revision,
            "dest_path": shards_base_dir(family, size),
            # Files setup reads beside the model (Qwen4-35B-A3B's PLE table,
            # Hy4-Flash's Engram): one download.
            "extra_files": extra,
            "extra_sources": sources,
            "filename_path": held,
            # Files the repo holds in parts (Ling-3.2-Air's model): joined.
            "joins": download_files(family, size)[1],
            "model_id": model_id_for(family, size),
            "download_gb": (family_sizes(family)[size]["engram_gb"][engram] if engrams
                            else family_sizes(family)[size]["download_gb"]),
        }

    def launch_blocker(self, model_path: str) -> str | None:
        """Strata runs only models llamaman has downloaded: never let the
        container fetch ~70 GB into its own volume. `model_path` is the
        file it is launched from, or a model id."""
        parsed = parse_model_path(model_path)
        if not parsed:
            return None
        dl = model_download(*parsed)
        if dl and dl.get("status") in ("downloading", "paused"):
            return (f"{model_id_for(*parsed)} is still being downloaded "
                    f"(download {dl['id'][:8]}, {dl['status']}); launch it when the download finishes")
        if model_for_file(model_path):
            missing = [os.path.basename(f) for f, _ in _shard_pairs(model_path, parsed)
                       if not os.path.isfile(f)]
            missing += missing_companions(os.path.dirname(model_path), *parsed)
            if missing:
                return (f"not every file of {model_id_for(*parsed)} is next to "
                        f"{os.path.basename(model_path)} (missing {', '.join(missing)}); "
                        f"download it from Recommended models in the Strata settings")
            # Inkling-2-Mini's engine reads its own GGUF quant mix (NVFP4, IQ*...).
            # So does Qwen4-35B-A3B's (Unsloth's IQ4_XS / IQ3_XXS GGUFs included).
            # So do the families of the common module shape (Muse-Glimmer).
            if is_own_path(parsed[0]) and not (is_inkling(parsed[0]) or is_qwen4(parsed[0])
                                               or FAMILIES[parsed[0]].get("builds")):
                bad = unsupported_expert_types(model_path)
                if bad:
                    found = sorted({t for types in bad.values() for t in types})
                    layers = ", ".join(str(n) for n in list(bad)[:6]) + (", ..." if len(bad) > 6 else "")
                    return (f"{os.path.basename(model_path)} can't run on Strata: its expert weights in "
                            f"layer {layers} are {'/'.join(found)}, and Strata's expert kernels take only "
                            f"{', '.join(sorted(OWN_PATH_EXPERT_TYPES))}. Use the published "
                            f"{FAMILIES[parsed[0]]['repo']} file or a build quantized like it")
        elif not local_shard_dir(*parsed):
            return (f"{model_id_for(*parsed)} is not downloaded: download it from Recommended "
                    f"models in the Strata settings, then launch it from the model library")
        return None

    def model_metadata(self, model_path: str) -> dict:
        parsed = parse_model_path(model_path)
        if not parsed:
            return {}
        family, size = parsed
        arch = FAMILIES[family].get("arch") or FAMILIES[family]["served"]
        # context_length: what a launch without a preset gets
        # (docker-entrypoint.sh CONTEXT default); _effective_ctx_for_model
        # prefers a running instance's or the preset's ctx over this.
        return {
            "general.architecture": arch,
            "general.name": f"{FAMILIES[family]['title']} {size}",
            f"{arch}.context_length": DEFAULT_CONTEXT,
        }

    def served_model_names(self, model_path: str) -> list[str]:
        parsed = parse_model_path(model_path)
        if not parsed:
            return []
        family, size = parsed
        return [model_id_for(family, size).lower(),
                f"{FAMILIES[family]['served']}-{size.lower()}"]

    def upstream_model_name(self, model_path: str) -> str | None:
        # Strata's server answers only to its own model name and 404s any
        # other ("is not loaded; currently serving ..."), so a request that
        # reached it by file name, queue group, name@node or Display Name
        # is renamed on the way in (#165).
        parsed = parse_model_path(model_path)
        if not parsed:
            return None
        return served_name(*parsed)

    # ----------------------------------------------------------------- image
    def default_image(self) -> str:
        return resolve_image()

    def image_missing_message(self, image_name: str) -> str:
        return (f"Docker image '{image_name}' not found: build or pull a Strata image in "
                f"Settings → Docker Images (NVIDIA: driver 580+; AMD: an image for the card, "
                f"e.g. ghcr.io/niko1221/strata:latest-rocm-gfx120x)")

    # ------------------------------------------------------------- options
    def parse_options(self, body: dict, model_path: str) -> tuple[dict, str | None]:
        """Validate the strata_* launch fields. Returns (options, error)."""
        parsed = parse_model_path(model_path)
        if not parsed:
            return {}, f"'{model_path}' is not a Strata model (expected strata/<family>-<size>)"
        family, size = parsed
        vision = str(body.get("strata_vision") or "no").strip().lower()
        if vision not in VISION_CHOICES:
            return {}, f"strata_vision must be one of {', '.join(VISION_CHOICES)}"
        if vision != "no" and not model_attr(family, size, "vision"):
            return {}, f"{FAMILIES[family]['title']} {size} has no image encoder; strata_vision must be 'no'"
        parallel_raw = str(body.get("strata_parallel") if body.get("strata_parallel") is not None else "").strip()
        if is_own_path(family):
            return self._parse_own_path_options(body, family, size, vision, parallel_raw)
        if parallel_raw not in ("", "1"):
            return {}, f"{FAMILIES[family]['title']} serves one request at a time; strata_parallel must be 1"
        kv = str(body.get("strata_kv") or "").strip().lower()
        if kv not in KV_CHOICES:
            return {}, "strata_kv must be one of int8, q4_0, k8v4 (or empty for Strata's default)"
        low_ram = str(body.get("strata_low_ram") or "auto").strip().lower()
        if low_ram not in LOW_RAM_CHOICES:
            return {}, f"strata_low_ram must be one of {', '.join(LOW_RAM_CHOICES)}"
        split = str(body.get("strata_layer_split") or "").strip().lower().replace(" ", "")
        if split == "auto":
            split = ""
        if split and not re.fullmatch(r"\d+(,\d+)*", split):
            return {}, ("strata_layer_split must be empty (auto) or the layer each later GPU "
                        "starts at, e.g. 18 or 16,32")
        runtime, err = self._parse_runtime_options(body)
        if err:
            return {}, err
        skip = str(body.get("strata_route_tail_skip") if body.get("strata_route_tail_skip") is not None else "").strip()
        if skip not in ROUTE_TAIL_SKIP_CHOICES:
            return {}, "strata_route_tail_skip must be 0 (off) or a rank from 1 to 9 (7 is Strata's suggestion)"
        return {"strata_vision": vision, "strata_kv": kv, "strata_low_ram": low_ram,
                "strata_layer_split": split, "strata_route_tail_skip": skip or "0", **runtime}, None

    @staticmethod
    def _parse_runtime_options(body: dict) -> tuple[dict, str | None]:
        """The settings ENTRY_SCRIPT applies at every start, for every family:
        the engine's hang watchdog and its conversation cache. Each is a whole
        number, or empty for Strata's own choice."""
        out = {}
        for key in ("strata_watchdog_s", "strata_watchdog_io_s"):
            raw = str(body.get(key) if body.get(key) is not None else "").strip()
            if raw and not raw.isdigit():
                return {}, f"{key} must be empty (Strata's default) or whole seconds, 0 = off"
            out[key] = str(int(raw)) if raw else ""
        for key, low, high, unit in (("strata_conv_cache_mib", 0, CONV_CACHE_MIB_MAX, "MB, 0 = off"),
                                     ("strata_conv_cache_slots", 1, CONV_CACHE_SLOTS_MAX, "conversations")):
            raw = str(body.get(key) if body.get(key) is not None else "").strip()
            if raw and not (raw.isascii() and raw.isdigit() and low <= int(raw) <= high):
                return {}, f"{key} must be empty (Strata's own choice) or {low}-{high} {unit}"
            out[key] = str(int(raw)) if raw else ""
        return out, None

    def _parse_own_path_options(self, body: dict, family: str, size: str, vision: str,
                                parallel_raw: str) -> tuple[dict, str | None]:
        """An own-path family's options. Low-RAM, the layer split and (but for
        Qwen4-35B-A3B) KV are Flash-Next settings (setup warns and ignores them):
        kept at their defaults so a value left in a form can't cost a pointless
        setup pass."""
        title = FAMILIES[family]["title"]
        par_max, ctx_max = family_parallel_max(family), family_max_context(family, size)
        if not parallel_raw.isdigit() or not 1 <= int(parallel_raw or 0) <= par_max:
            if parallel_raw:
                return {}, f"strata_parallel must be a whole number from 1 to {par_max}"
            parallel_raw = "1"
        try:
            context = int(body.get("ctx_size") or 0)
        except (TypeError, ValueError):
            context = 0
        if context > ctx_max:
            return {}, (f"{title} takes up to {ctx_max} tokens of context"
                        if is_inkling(family) or FAMILIES[family].get("builds") else
                        f"{title} is trained for up to {ctx_max} tokens of context and has no rope scaling yet")
        runtime, err = self._parse_runtime_options(body)
        if err:
            return {}, err
        kv, formats = "", kv_choices(family, size)
        if formats:
            kv = str(body.get("strata_kv") or "").strip().lower()
            if kv and kv not in formats:
                return {}, f"strata_kv must be one of {', '.join(formats)} (or empty for Strata's default)"
        out = {"strata_vision": vision, "strata_kv": kv, "strata_low_ram": "auto",
               "strata_layer_split": "", "strata_parallel": int(parallel_raw), **runtime}
        for key, spec in family_options(family, size).items():
            raw = str(body.get(key) or spec["default"]).strip()
            value = next((v for v in spec["values"] if v.lower() == raw.lower()), None)
            if value is None and key == "strata_loop" and raw.lower() == "on":
                return {}, f"{title}'s Loop is not in this Strata image's engine yet"
            if value is None:
                return {}, f"{key} must be empty (the image's default) or one of {', '.join(v for v in spec['values'] if v)}"
            out[key] = value
        return out, None

    records_web_hosts = True

    def web_ui_path(self, config: dict) -> str | None:
        return "/"                                   # serve/web/index.html

    def image_input_enabled(self, body: dict) -> bool | None:
        return str(body.get("strata_vision") or "no").strip().lower() != "no"

    # ------------------------------------------------------------ container
    def command(self, model_path: str, config: dict) -> list[str]:
        return []  # ENTRY_SCRIPT reads env vars only

    def _gpu_env(self, config: dict) -> dict:
        """GPU / GPUS for setup.py, in the CONTAINER's numbering.

        The container sees only the chosen host GPUs, renumbered from 0:
        device_requests on NVIDIA, ROCR_VISIBLE_DEVICES on AMD (setup.py's
        --gpu / --gpus use HIP numbering). So a pin to host GPUs "1,3" is
        GPUS=0,1 here. Pinning even a single card keeps a
        volume set up on another host from being 'offered to the pair'
        (docker-entrypoint.sh comment on offer_together)."""
        effective = (config.get("gpu_devices") or rs.gpu_devices() or "").strip()
        if not effective or effective.lower() == "all":
            return {}
        n = len([d for d in effective.split(",") if d.strip()])
        if n == 1:
            return {"GPU": "0"}
        return {"GPUS": ",".join(str(i) for i in range(n))}

    def _low_ram(self, config: dict) -> str:
        # A memory limit always asks for low-RAM mode. 0.2.x setup sees the
        # cgroup limit itself, but older images read only the host's RAM and
        # would pick the in-RAM mode in a container capped below it.
        if config.get("memory_limit"):
            return "on"
        v = str(config.get("strata_low_ram") or "auto").lower()
        return v if v in LOW_RAM_CHOICES else "auto"

    def setup_settings(self, model_path: str, config: dict) -> dict:
        """The settings Strata bakes into /data/install/strata-<tag>.json."""
        family, size = parse_model_path(model_path)
        try:
            context = int(config.get("ctx_size") or DEFAULT_CONTEXT)
        except (TypeError, ValueError):
            context = DEFAULT_CONTEXT
        settings = {
            "family": family,
            "model": size,
            "context": context,
            "vision": config.get("strata_vision") or "no",
            "kv": config.get("strata_kv") or "",
            "low_ram": self._low_ram(config),
            "gpus": self._gpu_env(config),
        }
        # Two fine-tunes of one size share a virtual model, and upstream gives that
        # one run config and one tokenizer. So the file is part of the setup: only
        # for these families, or an upgrade would re-set-up every Flash-Next install.
        if is_own_path(family):
            settings["source"] = self._source_identity(family, size, config)
        # Inkling-2-Mini's setup places the experts with room for every slot
        # (install_inkling2: inkling_fit.place(parallel=...)), so the slot count
        # is part of its setup; the run config's "parallel" follows it anyway.
        if plans_slots(family):
            settings["parallel"] = self._parallel(config, family)
        # The family's setup choices (Qwen4-35B-A3B, Ling-3.2-Air): setup
        # writes them into the run config.
        settings.update(self._option_env(family, size, config))
        return settings

    @staticmethod
    def _option_env(family: str, size: str, config: dict) -> dict:
        env = {}
        for key, spec in family_options(family, size).items():
            raw = str(config.get(key) or "").lower()
            value = next((v for v in spec["values"] if v.lower() == raw), spec["default"])
            if value:                               # "": the image's own default, no flag
                env[OPTION_ENV[key]] = value
        # An instance set up with a Thinking Effort, before #176: kept for as long
        # as its config is, so a wake finds the setup it left and the record says
        # what is on the volume. A new launch has no such key.
        effort = str(config.get(LEGACY_EFFORT_KEY) or "").lower()
        if is_qwen4(family) and effort in (FAMILIES[family].get("efforts") or ()):
            env["EFFORT"] = effort
        # The PLE table a .strata build reads (a GGUF build's second shard holds it).
        if is_qwen4(family) and family_sizes(family).get(size, {}).get("format") != "gguf":
            env["PLE"] = FAMILIES[family]["ple"]
        return env

    @staticmethod
    def _source_identity(family: str, size: str, config: dict) -> str:
        """Which file this setup is of: its path, size and modification time."""
        mounts = shard_mounts_for_file(config.get("engine_source_path"))
        if mounts:
            path = mounts[0][0]
        else:
            folder = local_shard_dir(family, size)
            path = os.path.join(folder, shard_files(family, size)[0]) if folder else ""
        try:
            st = os.stat(path)
        except OSError:
            return path
        return f"{path}|{st.st_size}|{int(st.st_mtime)}"

    def environment(self, model_path: str, config: dict) -> dict:
        s = self.setup_settings(model_path, config)
        env = {
            "FAMILY": s["family"],
            "MODEL": s["model"],
            "CONTEXT": str(s["context"]),
            "VISION": s["vision"],
            "HOST": "0.0.0.0",
            "PORT": str(self.internal_port),
            "LOW_RAM": s["low_ram"],
        }
        if s["kv"]:
            env["KV"] = s["kv"]
        env.update(s["gpus"])
        # Runtime only, like LAYER_SPLIT: its presence also marks an own-path
        # family for ENTRY_SCRIPT.
        if is_own_path(s["family"]):
            env["PARALLEL"] = str(self._parallel(config, s["family"]))
        # ...and setup plans the memory for them (Muse-Glimmer's --parallel).
        if plans_slots(s["family"]) and not is_inkling(s["family"]):
            env["PARALLEL_SETUP"] = "1"
        # Setup names the run config <tag><build>; the entry script's default
        # tag is <family>- (DeepSeek-V4.1-Flash's is deepseek-v4.1-flash-).
        fam = FAMILIES[s["family"]]
        if fam.get("builds") and fam.get("tag") and fam["tag"] != f"{s['family']}-":
            env["TAG"] = fam["tag"]
        env.update(self._option_env(s["family"], s["model"], config))
        # Where each later card's layers start; only means something across
        # several cards. The entrypoint passes it at every start, so it is not
        # part of the setup fingerprint (no REINSTALL to change it).
        split = (config.get("strata_layer_split") or "").strip()
        if split and "GPUS" in s["gpus"]:
            env["LAYER_SPLIT"] = split
        # The engine's hang watchdog (src/program/generate.cpp): seconds without
        # progress during a request before it stops itself, and the allowance
        # while it waits on slow storage / low RAM. Runtime only, like LAYER_SPLIT.
        for key, var in (("strata_watchdog_s", "STRATA_WATCHDOG_S"),
                         ("strata_watchdog_io_s", "STRATA_WATCHDOG_IO_S")):
            v = str(config.get(key) if config.get(key) is not None else "").strip()
            if v.isdigit():
                env[var] = v
        # The engine's conversation cache: runtime only too (CONV_CACHE_SCRIPT).
        for key, var in (("strata_conv_cache_mib", "CONV_CACHE_MIB"),
                         ("strata_conv_cache_slots", "CONV_CACHE_SLOTS")):
            v = str(config.get(key) if config.get(key) is not None else "").strip()
            if v.isascii() and v.isdigit():
                env[var] = v
        # Flash-Next families only (own-path families keep Strata's own setting).
        # Always sent, so going back to 0 undoes an earlier rank in the config.
        if not is_own_path(s["family"]):
            skip = str(config.get("strata_route_tail_skip") or "").strip()
            env["ROUTE_TAIL_SKIP"] = skip if skip in ROUTE_TAIL_SKIP_CHOICES and skip else "0"
        if self._shard_volumes(model_path, config):
            env["GGUF_DIR"] = GGUF_MOUNT
        if self.needs_reinstall(model_path, config):
            env["REINSTALL"] = "1"
        return env

    def container_spec(self, **kw) -> dict:
        kwargs = super().container_spec(**kw)
        # ENTRY_SCRIPT, not the image's `strata launch` entrypoint; Docker's
        # init reaps and forwards SIGTERM (0.1.x images have no tini).
        kwargs["entrypoint"] = ["sh", "-c", ENTRY_SCRIPT]
        kwargs["init"] = True
        kwargs.setdefault("environment", {}).update(SERVE_PORT=str(SERVE_PORT), RELAY_SCRIPT=RELAY_SCRIPT,
                                                    CONV_CACHE_SCRIPT=CONV_CACHE_SCRIPT)
        kwargs["environment"]["STRATA_ALLOWED_HOSTS"] = ",".join(
            self.allowed_hosts(kw["container_name"], kw.get("config") or {}))
        return kwargs

    @staticmethod
    def allowed_hosts(container_name: str, config: dict | None = None) -> list[str]:
        """Names Strata (without an API key) accepts in Host and Origin
        (serve/server.py host_allowed / origin_allowed): llamaman's own route
        to it (the container name on the Docker network, LLAMA_HOST_ADDR
        bare-metal) and the names a browser opens its web app by - the host
        of CLUSTER_ADVERTISE_URL, rs.strata_web_hosts(), and the hosts the UI was
        opened on when it launched / restarted this instance
        (config["web_hosts"]); the web app's chat
        requests carry the page's Origin. Read at every server start (no
        REINSTALL). Entries Strata would reject (it refuses to start on a
        malformed one) are dropped."""
        from urllib.parse import urlsplit
        from config import CLUSTER_ADVERTISE_URL, LLAMA_HOST_ADDR
        candidates = [container_name, LLAMA_HOST_ADDR]
        if CLUSTER_ADVERTISE_URL:
            try:
                candidates.append(urlsplit(CLUSTER_ADVERTISE_URL).hostname or "")
            except ValueError:
                pass
        for raw in [*rs.strata_web_hosts(), *((config or {}).get("web_hosts") or [])]:
            # Like Strata: drop a scheme, port or path ("http://a.lan:12021/" -> "a.lan").
            x = raw.split("://", 1)[-1].split("/", 1)[0]
            candidates.append(x.split(":", 1)[0] if x.count(":") == 1 else x.strip("[]"))
        out = []
        for h in candidates:
            h = (h or "").strip().lower().rstrip(".")
            ok = bool(h) and (all(c.isalnum() or c in "-._" for c in h) or ":" in h)
            if ok and h not in out:
                out.append(h)
        return out

    def data_mount_source(self) -> str:
        from config import HOST_STRATA_DATA_DIR, STRATA_DATA_VOLUME
        return HOST_STRATA_DATA_DIR or STRATA_DATA_VOLUME

    def _shard_volumes(self, model_path: str, config: dict) -> dict:
        """The shards' bind mounts at GGUF_MOUNT: the file it was launched
        from (launch_instance), else llamaman's own download folder for it."""
        family, size = parse_model_path(model_path)
        mounts = shard_mounts_for_file(config.get("engine_source_path"))
        if needs_prep_dir(family, size):
            # Setup writes the prepared files (trunk view, drafter, profile) beside
            # the shards and the run config points at them: llamaman's own folder
            # for this build is /models, so they outlive the container, and the
            # shards are mounted into it under the published names.
            if not mounts:
                d = local_shard_dir(family, size)
                mounts = [(os.path.join(d, n), pub) for n, pub in zip(shard_files(family, size),
                                                                       mount_names(family, size))] if d else None
            if not mounts:
                return {}
            work = shards_base_dir(family, size)
            os.makedirs(work, exist_ok=True)
            vols = {_host_path_for_models_subdir(work): {"bind": GGUF_MOUNT, "mode": "rw"}}
            for f, pub in mounts:
                if os.path.realpath(f) != os.path.realpath(os.path.join(work, pub)):
                    vols[_host_path_for_models_subdir(f)] = {"bind": f"{GGUF_MOUNT}/{pub}", "mode": "rw"}
            return vols
        if companion_files(family, size):
            # Setup reads the files beside the model from the same folder (and the
            # tokenizer from its tokenizer/ subfolder): the whole folder is mounted.
            folder = os.path.dirname(mounts[0][0]) if mounts else ""
            if not folder or missing_companions(folder, family, size):
                folder = local_shard_dir(family, size) or ""
            return {_host_path_for_models_subdir(folder): {"bind": GGUF_MOUNT, "mode": "rw"}} if folder else {}
        # rw: setup writes a <shard>.done mark beside each file it accepts.
        if mounts and (is_own_path(family) or any(os.path.basename(f) != pub for f, pub in mounts)):
            # Renamed copies: mounted under the published names setup.py looks
            # for first (gguf_dir_shards). Likewise any single file, which may sit
            # right in MODELS_DIR: its folder is not the container's to write to.
            return {_host_path_for_models_subdir(f): {"bind": f"{GGUF_MOUNT}/{pub}", "mode": "rw"}
                    for f, pub in mounts}
        shards = os.path.dirname(mounts[0][0]) if mounts else local_shard_dir(family, size)
        return {_host_path_for_models_subdir(shards): {"bind": GGUF_MOUNT, "mode": "rw"}} if shards else {}

    def volumes(self, model_path: str, config: dict) -> dict:
        from config import HOST_LOGS_DIR, LOGS_DIR
        return {
            self.data_mount_source(): {"bind": "/data", "mode": "rw"},
            HOST_LOGS_DIR: {"bind": LOGS_DIR, "mode": "rw"},
            **self._shard_volumes(model_path, config),
        }

    def ulimits(self, config: dict) -> list:
        import docker
        # The engine page-locks part of its 32-62 GB arena for GPU DMA;
        # experts it cannot pin go through slower host copies.
        return [docker.types.Ulimit(name="memlock", soft=-1, hard=-1)]

    def gpu_attachment(self, config: dict, vendor: str | None) -> str:
        # device_requests on NVIDIA; /dev/kfd + /dev/dri, the host render/video
        # GIDs and ROCR_VISIBLE_DEVICES on AMD. Never "none": no CPU mode.
        return "vendor"

    # ------------------------------------------------- setup fingerprinting
    def _setups_file(self) -> str:
        from config import DATA_DIR
        return os.path.join(DATA_DIR, "strata_setups.json")

    def _setup_key(self, model_path: str) -> str:
        family, size = parse_model_path(model_path)
        return f"{self.data_mount_source()}|{setup_tag(family, size)}"

    def _read_setups(self) -> dict:
        try:
            with open(self._setups_file()) as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def recorded_setup(self, model_path: str) -> dict | None:
        return self._read_setups().get(self._setup_key(model_path))

    def needs_reinstall(self, model_path: str, config: dict) -> bool:
        """REINSTALL=1 unless these exact settings were last seen healthy on
        this data volume. Unknown (first launch through llamaman, a volume
        set up by hand) also reinstalls: setup then reuses the files already
        there and only rewrites the config, and a wrong context is worse than
        one extra setup pass."""
        return self.recorded_setup(model_path) != self.setup_settings(model_path, config)

    def on_ready(self, inst: dict) -> None:
        """Called once an instance is healthy: the config on the volume now
        matches these settings."""
        model_path = inst.get("model_path", "")
        if not parse_model_path(model_path):
            return
        settings = self.setup_settings(model_path, inst.get("config") or {})
        key = self._setup_key(model_path)
        with _SETUPS_LOCK:
            data = self._read_setups()
            if data.get(key) == settings:
                return
            data[key] = settings
            tmp = self._setups_file() + ".tmp"
            try:
                with open(tmp, "w") as f:
                    json.dump(data, f, indent=1, sort_keys=True)
                os.replace(tmp, self._setups_file())
            except OSError:
                pass

    def forget_setups(self, tags) -> None:
        """Drop the records of setups whose files were removed from the data
        volume (core/strata_cleanup.py), so a new download sets up afresh."""
        keys = {f"{self.data_mount_source()}|{t}" for t in tags}
        with _SETUPS_LOCK:
            data = self._read_setups()
            if not keys & set(data):
                return
            for k in keys:
                data.pop(k, None)
            tmp = self._setups_file() + ".tmp"
            try:
                with open(tmp, "w") as f:
                    json.dump(data, f, indent=1, sort_keys=True)
                os.replace(tmp, self._setups_file())
            except OSError:
                pass

    # ------------------------------------------------------------ readiness
    def load_timeout(self) -> int:
        from core.runtime_settings import strata_load_timeout
        return strata_load_timeout()

    def load_stage(self, inst: dict) -> dict | None:
        log_file = inst.get("log_file")
        return load_stage_from_log(read_log_tail(log_file)) if log_file else None

    # --------------------------------------------------------- availability
    def availability(self, vendor: str | None) -> tuple[bool, str]:
        if not rs.strata_enabled():
            return False, "Strata is turned off on this node (Settings -> Node & limits, or STRATA_ENABLED)"
        if vendor in ("cuda", "rocm"):
            return True, ""
        # Intel Arc is refused on purpose (#222). Strata has an Intel build
        # (ghcr.io/niko1221/strata:latest-sycl), but its container doesn't
        # download or prepare models: the pack and MTP layer must be made
        # beforehand by Strata's Intel installer, outside the container
        # (Strata docs/DOCKER.md#intel-arc). This engine relies on the
        # container preparing each model itself, as it does on NVIDIA and AMD.
        # Strata also calls Intel Arc experimental. Revisit when its Intel
        # container prepares models like the other two.
        # Vulkan mode attaches /dev/dri only (no /dev/kfd), which the HIP engine can't use.
        found = {"intel": "an Intel GPU",
                 "vulkan": "a Vulkan GPU (set GPU_TYPE=rocm on an AMD node)"}.get(vendor or "", "no GPU")
        return False, f"Strata needs an NVIDIA or AMD (ROCm) GPU; this node has {found}."

    def image_support(self) -> tuple[bool, str]:
        if not rs.strata_enabled():
            return False, "Strata is not enabled on this node (Settings -> Node & limits)"
        return True, ""

    def on_image_changed(self) -> None:
        from config import logger
        try:
            refresh_catalogue_from_image()
        except Exception as e:
            logger.warning("Strata: could not read the image's model list: %s", e)

    def model_hint(self) -> str:
        return ("Strata runs only its recommended models - click the selected model to "
                "deselect it, then pick Strata and open its Models list")

    def describe(self, vendor: str | None) -> dict:
        d = super().describe(vendor)
        d["image"] = resolve_image()
        d["data"] = self.data_mount_source()
        d["build_command"] = f"docker build -t {rs.strata_build_image()} ."
        d["memory_warn_gb"] = MEMORY_WARN_GB
        d["context_choices"] = list(CONTEXT_CHOICES)
        d["catalogue"] = catalogue_source()
        # The launch form offers Strata only once an image is on the node.
        d["image_built"] = bool(d["catalogue"].get("image_id"))
        from core.strata_build import build_supported
        d["build_supported"] = build_supported(vendor)
        return d
