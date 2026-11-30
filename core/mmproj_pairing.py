# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Which mmproj (multimodal projector) files go with which models.

By default a projector is paired with every model downloaded from its source
repository. A manual choice is stored on the projector's preset, so it lives in
both storage backends: a model path, or PAIR_NONE for "deliberately unpaired".
No stored value means automatic.
"""

import os

from core.model_alias import invalidate as invalidate_preset_cache
from storage import get_storage

PAIR_KEY = "mmproj_pair"
PAIR_NONE = "none"


def is_mmproj(path: str) -> bool:
    name = os.path.basename(path).lower()
    if not name.endswith(".gguf"):
        return False
    # A repo may keep its projectors as mmproj/<precision>.gguf.
    parent = os.path.basename(os.path.dirname(path)).lower()
    return "mmproj" in name or parent == "mmproj" or parent.startswith("mmproj--")


def attach_mmproj_pairs(models: list[dict], presets: dict) -> list[dict]:
    """Add the pairing to /api/models entries (after attach_model_sources).

    Projectors get is_mmproj, pairing ("auto"/"manual"/"none"), pair_target (the
    manually chosen model) and paired_models; models get mmproj_paths. llama.cpp
    GGUFs only; archived models are left alone."""
    out = [dict(m) for m in models]
    usable = [m for m in out
              if m.get("type") == "gguf" and not m.get("archived") and not m.get("engine_only")]
    targets = [m for m in usable if not is_mmproj(m["path"])]
    by_path = {m["path"]: m for m in targets}

    for proj in (m for m in usable if is_mmproj(m["path"])):
        choice = str((presets.get(proj["path"]) or {}).get(PAIR_KEY, "") or "")
        repo_id = proj.get("repo_id", "")
        target = ""
        if choice == PAIR_NONE:
            pairing, paired = "none", []
        elif choice in by_path:
            pairing, target = "manual", choice
            # One projector serves every quant of the chosen model's repo.
            repo_id = by_path[choice].get("repo_id", "")
            paired = [m for m in targets
                      if m["path"] == choice or (repo_id and m.get("repo_id") == repo_id)]
        else:
            pairing = "auto"
            paired = [m for m in targets if repo_id and m.get("repo_id") == repo_id]
        proj.update(is_mmproj=True, pairing=pairing, pair_target=target,
                    paired_models=[m["path"] for m in paired])
        for model in paired:
            model.setdefault("mmproj_paths", []).append(proj["path"])
    return out


def forget_pairings(deleted_path: str) -> None:
    """Drop manual pairings of, or pointing at, a deleted file or folder."""
    def gone(path: str) -> bool:
        return path == deleted_path or path.startswith(deleted_path + os.sep)

    storage = get_storage()
    changed = False
    for path, preset in (storage.get_all_presets() or {}).items():
        choice = (preset or {}).get(PAIR_KEY)
        if choice and (gone(path) or gone(choice)):
            storage.save_preset(path, {k: v for k, v in preset.items() if k != PAIR_KEY})
            changed = True
    if changed:
        invalidate_preset_cache()
