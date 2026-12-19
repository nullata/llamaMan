# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Strata's prepared data for models that are gone.

A Strata setup leaves its own files on the Strata data volume (/data in every
Strata container, HOST_STRATA_DATA_DIR or STRATA_DATA_VOLUME), next to the
GGUF files llamaMan keeps in MODELS_DIR:

- Strata-data/packs/<tag>/          the prepared pack (experts.bin and dense.bin:
                                    tens of GB for a Flash-Next model)
- install/strata-<tag>.json (.bak, .log), run-<tag>.sh   its run config
- files a model family shares: the vision encoder (models/mmproj-...), the MTP
  draft layer (mtp/) and the DFlash2 drafter (dflash2/)

Strata never removes any of them, and deleting the GGUF in llamaMan used not
to either. The run config is the record: its args name the pack, the GGUFs
(at /models/..., llamaMan's bind mount) and the shared files it reads.

Two ways in:
- cleanup_after_delete: after a model is deleted in the library, the setups of
  the models it held (when no other copy of them is left) are removed.
- run(orphans=True): every setup whose model files llamaMan mounted and no
  longer has, and packs with no run config (Settings -> Docker Images).

A shared file goes only when no remaining run config names it; the files a
family shares that no config names (the drafters setup fetches itself) go
with that family's last setup. A setup Strata downloaded the model for itself
(its GGUFs on /data, not /models) is never an orphan.

The volume is not mounted in llamaMan, so the work is done in a throwaway
container of the Strata image (CLEANUP_SCRIPT, stdlib only, with the image's
Python) with the volume at /data, as Strata's own containers see it.
"""

from __future__ import annotations
from core import runtime_settings as rs
from core.engines import strata_scripts

import json
import os
import threading

# Run inside the Strata image with the data volume at /data. Input (env
# LLAMAMAN_CLEANUP): {"tags": [...], "present": [...], "orphans": bool,
# "apply": bool}. Prints one JSON line: the plan (and what failed, applied).
CLEANUP_SCRIPT = strata_scripts.script("cleanup.py")

_RUN_LOCK = threading.Lock()

_ENTRYPOINT = ['sh', '-c', 'if [ -x /opt/strata/terminal/python/bin/python3 ]; then '
               'exec /opt/strata/terminal/python/bin/python3 -I -c "$LLAMAMAN_SCRIPT"; fi; '
               'exec python3 -I -c "$LLAMAMAN_SCRIPT"']


def model_files_under(path: str) -> list[str]:
    """The model files a library path holds: itself, or the files in a folder."""
    if os.path.isfile(path):
        return [path]
    out = []
    for d, _, files in os.walk(path):
        out += [os.path.join(d, f) for f in files if f.lower().endswith((".gguf", ".strata"))]
    return out


def tags_for_files(paths) -> set[str]:
    """The Strata setup tags of the models these files are (of) - read before
    they are deleted (an unsplit GGUF may be told by its architecture)."""
    from core.engines.strata import model_for_file, setup_tag
    out = set()
    for p in paths:
        try:
            parsed = model_for_file(p)
        except Exception:
            parsed = None
        if parsed:
            out.add(setup_tag(*parsed))
    return out


def present_tags() -> set[str]:
    """Setups still in use: a model in the library is one of them, or an
    instance (any state but stopped) runs one."""
    from config import MODELS_DIR
    from core.engines.strata import parse_model_path, setup_tag
    from core.state import instances, instances_lock
    files = []
    for d, _, names in os.walk(MODELS_DIR):
        if "/.llamaman-partial-" in d + "/":
            continue
        files += [os.path.join(d, n) for n in names if n.lower().endswith((".gguf", ".strata"))]
    tags = tags_for_files(files)
    with instances_lock:
        paths = [inst.get("model_path") for inst in instances.values() if inst.get("status") != "stopped"]
    for p in paths:
        parsed = parse_model_path(p)
        if parsed:
            tags.add(setup_tag(*parsed))
    return tags


def _image() -> str:
    import docker
    from core.engines.strata import image_candidates
    from core.helpers import get_docker_client
    client = get_docker_client()
    for name in image_candidates():
        try:
            client.images.get(name)
            return name
        except docker.errors.ImageNotFound:
            continue
    raise RuntimeError("no Strata image on this node (build or pull one in Settings -> Docker Images)")


def run(tags=(), orphans: bool = False, apply: bool = False) -> dict:
    """Find (and with apply, remove) the Strata data of `tags`, and with
    orphans of every setup whose model is gone. Returns the plan:
    {"items": [{"path", "bytes"}], "bytes", "tags", "applied", "errors"}."""
    from config import logger
    from core.engines import ENGINES
    from core.helpers import get_docker_client
    if not rs.strata_enabled():
        raise RuntimeError("Strata is disabled on this node")
    eng = ENGINES["strata"]
    with _RUN_LOCK:
        present = present_tags()
        request = {"tags": sorted(set(tags) - present), "present": sorted(present),
                   "orphans": bool(orphans), "apply": bool(apply)}
        if not request["tags"] and not orphans:
            return {"items": [], "bytes": 0, "tags": [], "applied": bool(apply), "errors": []}
        out = get_docker_client().containers.run(
            _image(), remove=True, network_disabled=True, stdout=True, stderr=False,
            entrypoint=_ENTRYPOINT,
            environment={"LLAMAMAN_SCRIPT": CLEANUP_SCRIPT, "LLAMAMAN_CLEANUP": json.dumps(request)},
            volumes={eng.data_mount_source(): {"bind": "/data", "mode": "rw"}},
        )
        result = json.loads(out.decode("utf-8", "replace").strip().splitlines()[-1])
        if apply and result.get("tags"):
            eng.forget_setups(result["tags"])
    if apply and result.get("items"):
        logger.info("strata: removed the data of %s (%.1f GB): %s", ", ".join(result["tags"]),
                    result["bytes"] / 1e9, ", ".join(i["path"] for i in result["items"]))
    for e in result.get("errors") or []:
        logger.warning("strata cleanup: could not remove %s", e)
    return result


def cleanup_after_delete(tags: set[str]) -> bool:
    """After a model was deleted from the library: remove the setups of the
    models it held, in the background (a container start takes a moment).
    Tags another copy in the library (or an instance) still uses are kept.
    Returns whether a cleanup was started."""
    from config import logger
    if not rs.strata_enabled() or not tags:
        return False

    def work():
        try:
            run(tags, apply=True)
        except Exception as e:
            logger.warning("strata: could not remove the data of %s: %s", ", ".join(sorted(tags)), e)

    threading.Thread(target=work, daemon=True, name="strata-cleanup").start()
    return True

