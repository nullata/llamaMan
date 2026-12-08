# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Which per-layer embedding (n-gram) table goes with which split GGUF.

Some repos ship a build as file 1 of 2 and keep file 2, a PLE table every
build shares, elsewhere (ISTA-DASLab's Qwen4-35B-A3B: ngram/*.gguf).
llama.cpp loads such a table with --ple; without it the model doesn't load.

A model is paired with the PLE tables downloaded from its own repository, and
only while its split set is incomplete on disk: a complete model never gets
--ple. The launch form shows the pairing in its PLE Table field, where it can
be changed or cleared; Extra Args with their own --ple / --shard win.
"""

import os
import re
import shlex

MULTIPART_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def missing_split_parts(model_path: str) -> list[str]:
    """The parts of model_path's split set that are not beside it on disk."""
    m = MULTIPART_RE.match(os.path.basename(model_path or ""))
    if not m:
        return []
    folder = os.path.dirname(model_path)
    stem, total = m.group(1), m.group(3)
    names = [f"{stem}-{i:05d}-of-{total}.gguf" for i in range(1, int(total) + 1)]
    return [n for n in names if not os.path.exists(os.path.join(folder, n))]


def _rank(path: str) -> tuple:
    # The ISTA card recommends the BF16 table (its results were measured with it).
    return ("bf16" not in os.path.basename(path).lower(), path)


def attach_ple_pairs(models: list[dict]) -> list[dict]:
    """Add ple_path (the table --ple will load) and missing_parts to library
    entries of incomplete split GGUFs, and paired_models to the tables.
    Run after attach_model_sources (pairing is by repo_id)."""
    out = [dict(m) for m in models]
    tables = sorted((m for m in out if m.get("is_ple") and not m.get("archived")),
                    key=lambda m: _rank(m["path"]))
    if not tables:
        return out
    for model in out:
        if (model.get("type") != "gguf" or model.get("is_ple") or model.get("is_mmproj")
                or model.get("archived") or not model.get("repo_id")):
            continue
        missing = missing_split_parts(model["path"])
        if not missing:
            continue
        same_repo = [t for t in tables if t.get("repo_id") == model["repo_id"]]
        if not same_repo:
            continue
        model["ple_path"] = same_repo[0]["path"]
        model["missing_parts"] = missing
        same_repo[0].setdefault("paired_models", []).append(model["path"])
    return out


def _has_own_shard_flag(extra_args: str) -> bool:
    try:
        tokens = shlex.split(extra_args or "")
    except ValueError:
        tokens = (extra_args or "").split()
    return any(t in ("--ple", "--shard") or t.startswith(("--ple=", "--shard="))
               for t in tokens)


def ple_for_launch(model_path: str, config: dict) -> str:
    """The table to pass with --ple for this launch, or "".

    config["ple_path"] is the launch form's PLE Table field: a path to use, ""
    for none, or absent/None (an older preset, an API launch) to pair
    automatically."""
    if _has_own_shard_flag(config.get("extra_args", "")):
        return ""
    chosen = config.get("ple_path")
    if chosen is not None:
        return str(chosen).strip()
    if not missing_split_parts(model_path):
        return ""
    try:
        from api.models import attach_model_sources, discover_models
        from config import MODELS_DIR
        from core.model_sources import get_model_sources
        from storage import get_storage
        library = attach_model_sources(discover_models(MODELS_DIR),
                                       get_model_sources(get_storage().get_settings()))
    except Exception:
        return ""
    entry = next((m for m in attach_ple_pairs(library) if m["path"] == model_path), None)
    return (entry or {}).get("ple_path", "")
