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
                # 0.2.31+: a build's first file from its own repo (ISTA-DASLab's,
                # AtomicChat's...), its word table (shard 2) from Unsloth's.
                if hasattr(QF, "gguf_source"):
                    remote = QF.gguf_remote(b)
                    gg[b]["sources"] = {role: [*QF.gguf_source(b, role), remote[role]] for role in ("shard1", "shard2")}
            q4[k].update(gguf=gg, gguf_repo=QF.GGUF_REPO, gguf_revision=QF.GGUF_REVISION or "main")
        except Exception:
            pass
files, bad = {}, []
import importlib, inspect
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
        # Hy4.0's .strata builds are legacy_models from 0.2.44 (Hy4.1-Flash's GGUF
        # builds are the "models"): setup still runs them when they are there.
        for b, m in [*f["models"].items(), *((b, {**m, "legacy": True}) for b, m in (f.get("legacy_models") or {}).items())]:
            try:                                    # Hy4-Flash's GGUF builds have no .strata file
                fn = F.build_file(b) if hasattr(F, "build_file") else F.MODEL_FILE
            except (KeyError, ValueError):
                continue
            if fn in F.FILES and fn.endswith(".strata"):
                models[b] = {"ram_gb": m.get("ram_gb"), "file": fn, **({"legacy": True} if m.get("legacy") else {})}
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
# Any other table whose strata_control/<name>_family module has the common shape
# (Muse-Glimmer's): FAMILY, TAG, files_of(build), size_of(name), urls_for(name),
# MAX_CONTEXT, PARALLEL_MAX, REASONING_LEVELS. Each build is read as its files,
# each with the Hugging Face repo, revision and path it comes from; a build with
# a file of no known size or no such source is left out.
HF = "https://huggingface.co/"
def hf_source(url):
    parts = url[len(HF):].split("/") if url.startswith(HF) else []
    if len(parts) < 5 or parts[2] != "resolve":
        return None
    return {"repo": parts[0] + "/" + parts[1], "revision": parts[3], "path": "/".join(parts[4:])}
def read_engrams(F, b, extras, formats, base, urls):
    """{format: {"bytes", "files"}} for each Engram format of build b with a
    source. A file upstream gives no size for (MXFP8's safetensors) has None;
    the format's total is then the module's ENGRAM_<FORMAT>_GIB."""
    out, seen = {}, []
    for fmt in formats:
        try:
            names = [n for n in F.files_of(b, **{**extras, "engram": fmt}) if n not in base]
        except Exception:
            continue
        if not names or set(names) in seen:
            continue
        seen.append(set(names))
        files = {}
        for n in names:
            src = next((x for x in map(hf_source, urls(n)) if x), None)
            if not src:
                files = None
                break
            files[n] = {"bytes": F.size_of(n), **src}
        if not files:
            continue
        sizes = [v["bytes"] for v in files.values()]
        total = sum(sizes) if all(sizes) else round(float(getattr(F, "ENGRAM_" + fmt.upper() + "_GIB", 0) or 0) * 2 ** 30)
        if total:
            out[fmt] = {"bytes": total, "files": files}
    return out
def read_builds(tab, F, kind):
    # Hy4.1-Flash's hy4_gguf names the parts its own way: first_shard_name, one
    # url_of, no slots (setup takes no --parallel) and no levels of its own.
    model_file = getattr(F, "build_file", None) or F.first_shard_name
    if hasattr(F, "sources_for_file"):              # NemoChonk: the source depends on the file
        def urls(n):
            return [u for src in F.sources_for_file(n) for u in F.urls_for(n, src)]
    else:
        urls = getattr(F, "urls_for", None) or (lambda n: [F.url_of(n)])
    # NemoChonk's files_of leaves its DMTP5 drafter out unless asked: it comes
    # with the build, like the other families' drafters, so drafting can be on.
    params = inspect.signature(F.files_of).parameters
    extras = {"dmtp5": True} if "dmtp5" in params else {}
    # DeepSeek-V4.1-Flash's files_of takes its Engram table's format: each one
    # a source publishes is a choice made at download ("engrams"; BF16 reads
    # MXFP8's files), and the build's own files are the rest.
    engram_default = params["engram"].default if "engram" in params else None
    formats = ("iq4_nl", "q8_0", "mxfp8", "bf16") if "engram" in params else ()
    if formats:
        extras["engram"] = None
    # ...and its tokenizer files sit in the repo's tokenizer/ folder, where setup
    # reads them beside the model too (<folder>/tokenizer/).
    tok_dir = getattr(F, "TOKENIZER_DIR", None)
    tokenizer = [(n, tok_dir + "/" + n) for n in getattr(F, "TOKENIZER_NEEDED", ())] if tok_dir else []
    out = {}
    for k, f in tab.items():
        models, left = {}, []
        for group in ("models", "legacy_models"):
            for b, m in (f.get(group) or {}).items():
                try:
                    fs = {}
                    for n, name, size in [*((n, n, F.size_of(n)) for n in F.files_of(b, **extras)),
                                          *((n, name, F.TOKENIZER_FILES[n][0]) for n, name in tokenizer)]:
                        src = next((x for x in map(hf_source, urls(n)) if x), None)
                        if not src or not size:
                            fs = None
                            break
                        fs[name] = {"bytes": size, **src}
                    engrams = read_engrams(F, b, extras, formats, fs, urls) if fs and formats else {}
                    if formats and not engrams:
                        fs = None
                    file = model_file(b) if fs else None
                except Exception:                   # not one of this module's builds
                    fs = None
                if fs:
                    models[b] = {"ram_gb": m.get("ram_gb"), "format": m.get("format"), "file": file,
                                 "extended": group != "models", "files": fs}
                    if engrams:
                        models[b].update(engrams=engrams, engram_default=engram_default
                                         if engram_default in engrams else next(iter(engrams)))
                else:
                    left.append(b)
        out[k] = {"kind": kind, "title": f.get("title"), "name": f.get("name"), "tag": f.get("tag") or F.TAG,
                  "arch": f.get("arch"), "vision": bool(f.get("vision")), "max_context": F.MAX_CONTEXT,
                  "parallel_max": getattr(F, "PARALLEL_MAX", 1), "levels": list(getattr(F, "REASONING_LEVELS", ())),
                  "models": models, "left_out": left}
    return out
builds = {}
for tname in sorted(n for n in dir(s) if n.endswith("_FAMILIES") and n not in known):
    tab = getattr(s, tname)
    if not (isinstance(tab, dict) and tab):
        continue
    kind = tname[:-len("_FAMILIES")].lower()
    try:
        read = read_builds(tab, importlib.import_module("strata_control." + kind + "_family"), kind)
    except Exception:                               # no such module, or one of another shape
        read = {}
    if read and all(v["models"] for v in read.values()):
        builds.update(read)
    else:
        bad.append(tname)
# Hy4.1-Flash (0.2.44+): HY4_FAMILIES' GGUF builds, from strata_control/hy4_gguf.py.
# An image without it, or with no build it reads, keeps the old reader's .strata ones.
for tname, kind, mname in (("HY4_FAMILIES", "hy4", "hy4_gguf"),):
    tab = getattr(s, tname, None)
    if tab:
        try:
            read = read_builds(tab, importlib.import_module("strata_control." + mname), kind)
        except Exception:
            read = {}
        builds.update({k: v for k, v in read.items() if v["models"]})
unread = sorted(bad)
print(json.dumps({"families": fam, "models": mod, "own_path": own, "inkling": ink, "qwen4": q4, "files": files,
                  "builds": builds, "unread": unread, "revisions": s.HF_REVISIONS}))
