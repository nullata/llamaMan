import json, os, sys
sys.path.insert(0, os.getcwd())
sys.argv = ["setup.py"]
import setup as s
def usable(f):
    return not f.get("ready") and f.get("hf") and "{i}" in (f.get("file") or "")
fam = {k: {"title": f.get("title"), "name": f.get("name"), "hf": f.get("hf"), "file": f.get("file"),
           "shards": f.get("shards", 2), "vision": f.get("vision", True),
           "experimental": f.get("experimental", False)} for k, f in s.FAMILIES.items() if usable(f)}
mod = {}
for k, m in s.MODELS.items():
    fams = [f for f in m.get("families", ("qwen", "swift")) if f in fam]
    if fams and "{i}" in m.get("file", "{i}"):
        mod[k] = {"download_gb": m.get("download_gb"), "ram_gb": m.get("ram_gb"), "families": fams,
                  **{o: m[o] for o in ("vision", "experimental", "file", "shards") if o in m}}
own = {}
for k, f in (getattr(s, "OWN_PATH_FAMILIES", None) or getattr(s, "PREVIEW_FAMILIES", {})).items():
    file = f.get("file") or ""
    if f.get("hf") and "{q}" in file and "{i}" not in file:
        own[k] = {"title": f.get("title"), "name": f.get("name"), "hf": f.get("hf"), "file": file,
                  "arch": f.get("arch"),
                  "models": {q: {"ram_gb": m.get("ram_gb"), "bytes": f["sha256"][file.format(q=q)][0]}
                             for q, m in f["models"].items()}}
ink = {}
if getattr(s, "INKLING_FAMILIES", None):
    from strata_control import inkling_family as IF, inkling_fit as IFIT
    bases = lambda srcs: [x.get("base") for x in srcs if x.get("base")]
    for k, f in s.INKLING_FAMILIES.items():
        ink[k] = {"title": f.get("title"), "name": f.get("name"), "arch": f.get("arch"), "tag": f.get("tag"),
                  "vision": bool(f.get("vision", True)), "max_context": getattr(IFIT, "MAX_CONTEXT", None),
                  "parallel_max": getattr(IF, "MAX_PARALLEL", None),
                  "sources": bases(IF.sources()), "gguf_sources": bases(IF.gguf_sources()),
                  "models": {b: {"ram_gb": m.get("ram_gb"), "file": IF.build_file(b), "bytes": IF.size_of(IF.build_file(b)),
                                 "format": m.get("format") or ("gguf" if IF.is_gguf_build(b) else "strata")}
                             for b, m in f["models"].items()}}
q4 = {}
if getattr(s, "QWEN4_FAMILIES", None):
    from strata_control import qwen4_family as QF, qwen4_fit as QFIT
    part = lambda n: [n, QF.size_of(n)]
    def kvs(b):                                     # the K/V cache formats the engine takes for a build
        try:
            return list(QF.kv_choices(b))
        except Exception:
            return []
    for k, f in s.QWEN4_FAMILIES.items():
        try:
            srcs = [x.get("base") for x in QF.sources() if x.get("base")]
        except Exception:
            srcs = []
        q4[k] = {"title": f.get("title"), "name": f.get("name"), "arch": f.get("arch"), "tag": f.get("tag"), "sources": srcs,
                 "models": {b: {"ram_gb": f["models"][b]["ram_gb"], "file": QF.build_file(b), "bytes": QF.size_of(QF.build_file(b)),
                                "max_context": QFIT.max_context_for(b), "kv": kvs(b)} for b in QF.BUILDS if b in f["models"]},
                 "ple": {p: part(QF.ple_file(p)) for p in QF.PLE_KINDS}, "default_ple": QF.DEFAULT_PLE,
                 "mtp": part(QF.MTP_FILE), "loop": part(QF.LOOP_FILE),
                 "tokenizer": {"dir": QF.TOKENIZER_DIR, "files": {n: v[0] for n, v in QF.TOKENIZER_FILES.items()}},
                 "efforts": list(QF.EFFORTS), "default_effort": QF.DEFAULT_EFFORT,
                 "loop_ready": all(QF.loop_ready(b, "cuda") for b in QF.BUILDS)}
        try:                                        # Unsloth's GGUF builds (setup prepares them at install)
            gg = {}
            for b in getattr(QF, "GGUF_BUILDS", ()):
                if b not in f["models"]:
                    continue
                files = QF.gguf_files(b)
                gg[b] = {"ram_gb": f["models"][b]["ram_gb"], "shard1": files["shard1"][0], "shard2": files["shard2"][0],
                         "bytes": files["shard1"][1] + files["shard2"][1], "remote": QF.gguf_remote(b)["shard1"],
                         "trunk": QF.gguf_trunk_view(b),
                         "max_context": QFIT.max_context_for(b), "kv": kvs(b)}
            q4[k].update(gguf=gg, gguf_repo=QF.GGUF_REPO, gguf_revision=QF.GGUF_REVISION or "main")
        except Exception:
            pass
files, bad = {}, []
import importlib
def read_files(tname, tab, F):
    try:
        src = next((x for x in F.sources() if x.get("base")), None)
    except Exception:
        src = None
    def paths(name):
        base = src["base"].rstrip("/") + "/"
        return [u[len(base):] if u.startswith(base) else None for u in F.urls_for(name, src)]
    hy4 = tname == "HY4_FAMILIES"
    for k, f in tab.items():
        models = {}
        for b, m in f["models"].items():
            try:                                    # Hy4-Flash's GGUF builds have no .strata file
                fn = F.build_file(b) if hasattr(F, "build_file") else F.MODEL_FILE
            except (KeyError, ValueError):
                continue
            if fn in F.FILES and fn.endswith(".strata"):
                models[b] = {"ram_gb": m.get("ram_gb"), "file": fn}
        comps = [F.ENGRAM_FILE] if hy4 else [F.MTP_FILE, F.VISION_FILE]
        names = [m["file"] for m in models.values()] + comps
        opts = {} if hy4 else {
            "strata_thinking": {"values": list(F.THINKING), "default": F.DEFAULT_THINKING},
            "strata_mtp": {"values": list(F.MTP_MODES), "default": F.DEFAULT_MTP_MODE},
            "strata_tier": {"values": list(F.TIERS), "default": F.TIERS[0]}}
        files[k] = {"kind": "hy4" if hy4 else "ling32", "title": f.get("title"), "name": f.get("name"),
                    "arch": f.get("arch"), "tag": f.get("tag"), "base": src and src.get("base"),
                    "files": {n: {"bytes": F.FILES[n][0], "paths": paths(n) if src else []} for n in names},
                    "models": models, "companions": comps,
                    "max_context": max(F.CONTEXTS) if hy4 else F.MAX_CONTEXT,
                    # Hy4-Flash's engine doesn't read pictures yet; Ling's does.
                    "vision": not hy4, "options": opts}
for tname, mname in (("HY4_FAMILIES", "hy4_family"), ("LING32_FAMILIES", "ling32_family")):
    tab = getattr(s, tname, None)
    if tab:
        try:
            read_files(tname, tab, importlib.import_module("strata_control." + mname))
        except Exception:                           # a table of another shape: named as unread
            bad.append(tname)
known = {"FAMILIES", "OWN_PATH_FAMILIES", "PREVIEW_FAMILIES", "INKLING_FAMILIES", "QWEN4_FAMILIES",
         "HY4_FAMILIES", "LING32_FAMILIES"}
unread = sorted(bad + [n for n in dir(s) if n.endswith("_FAMILIES") and n not in known and isinstance(getattr(s, n), dict) and getattr(s, n)])
print(json.dumps({"families": fam, "models": mod, "own_path": own, "inkling": ink, "qwen4": q4, "files": files, "unread": unread,
                  "revisions": s.HF_REVISIONS}))
