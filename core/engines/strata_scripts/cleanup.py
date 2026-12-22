import fnmatch, json, os, re, shutil

ROOT = os.environ.get("LLAMAMAN_STRATA_ROOT", "/data").rstrip("/") or "/"
MOUNT = "/data"
REQ = json.loads(os.environ.get("LLAMAMAN_CLEANUP") or "{}")
DATA = os.path.join(ROOT, "Strata-data")
INSTALL = os.path.join(ROOT, "install")
PACKS = os.path.join(DATA, "packs")
TAG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
# Files a model family shares that no run config names (setup fetches the
# drafters by itself): they go with the family's last setup. Keyed by the
# start of the configs' model_name (setup.py FAMILIES "name").
FAMILY_ASSETS = {
    "qwen3.8-flash-next": ["mtp", "dflash2/qwen3.8-flash-next-*", "dflash2/draft_vocab*.bin",
                           "models/mmproj-Qwen3.8-Flash-Next-*"],
}
MARKS = (".done", ".ok")


def local(p):
    """A config's /data/... path -> the same path under ROOT; else None."""
    if p == MOUNT or p.startswith(MOUNT + "/"):
        return os.path.normpath(ROOT + p[len(MOUNT):])
    return None


def strings(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from strings(v)
    elif isinstance(x, str):
        yield x


def listdir(d):
    try:
        return sorted(os.listdir(d))
    except OSError:
        return []


def read_configs():
    out = {}
    for n in listdir(INSTALL):
        if not (n.startswith("strata-") and n.endswith(".json")):
            continue
        tag = n[len("strata-"):-len(".json")]
        try:
            with open(os.path.join(INSTALL, n)) as f:
                c = json.load(f)
            ok = isinstance(c, dict)
        except (OSError, ValueError):
            ok = False
        c = c if ok else {}
        refs = set()
        for s in strings(c):
            p = local(s)
            if p and p.startswith(DATA + "/"):
                refs.add(p)
        out[tag] = {"ok": ok, "refs": refs, "name": str(c.get("model_name") or "").lower(),
                    "mounted": any(s.startswith("/models/") for s in strings(c))}
    return out


def inside(p):
    p = os.path.normpath(p)
    return any(p.startswith(base + "/") for base in (DATA, INSTALL))


def size(p):
    try:
        if os.path.islink(p) or not os.path.isdir(p):
            return os.lstat(p).st_size
    except OSError:
        return 0
    total = 0
    for d, _, files in os.walk(p):
        for f in files:
            try:
                total += os.lstat(os.path.join(d, f)).st_size
            except OSError:
                pass
    return total


def main():
    configs = read_configs()
    present = {t for t in REQ.get("present") or [] if isinstance(t, str)}
    tags = {t for t in REQ.get("tags") or [] if isinstance(t, str) and TAG_RE.match(t)}
    orphans = bool(REQ.get("orphans"))
    if orphans:
        tags |= {t for t, c in configs.items() if c["mounted"] and t not in present}
    tags -= present
    tags = {t for t in tags if TAG_RE.match(t)}

    items = []

    def add(p):
        p = os.path.normpath(p)
        if inside(p) and p not in items and (os.path.lexists(p)):
            items.append(p)

    def leftovers(t):
        add(os.path.join(PACKS, t))
        for n in listdir(INSTALL):
            if n.startswith("strata-%s." % t) or n.startswith("run-%s." % t):
                add(os.path.join(INSTALL, n))

    for t in sorted(tags):
        leftovers(t)
    if orphans:
        # packs and install files whose run config is gone
        stray = {n for n in listdir(PACKS) if os.path.isdir(os.path.join(PACKS, n))}
        for n in listdir(INSTALL):
            m = re.match(r"^(?:strata|run)-(.+?)\.(?:json\.bak|log|sh|bat)$", n)
            if m:
                stray.add(m.group(1))
        for t in sorted(stray - set(configs) - present):
            if TAG_RE.match(t):
                tags.add(t)
                leftovers(t)

    kept = {t: c for t, c in configs.items() if t not in tags}
    # An unreadable remaining config may name anything: shared files stay.
    if all(c["ok"] for c in kept.values()):
        kept_refs = set().union(*(c["refs"] for c in kept.values())) if kept else set()

        def used(p):
            return any(k == p or k.startswith(p + "/") or p.startswith(k + "/") for k in kept_refs)

        def shared(p):
            # never a top folder (models/, mtp/ itself is a family asset below) or a pack
            if p.startswith(PACKS + "/") or "/" not in os.path.relpath(p, DATA) or used(p):
                return
            add(p)
            for m in MARKS:
                add(p + m)

        for t in sorted(tags):
            for r in sorted(configs.get(t, {}).get("refs", ())):
                shared(r)
        gone = {configs[t]["name"] for t in tags if t in configs}
        left = {c["name"] for c in kept.values()}
        for prefix, patterns in FAMILY_ASSETS.items():
            if not any(n.startswith(prefix) for n in gone) or any(n.startswith(prefix) for n in left):
                continue
            for pat in patterns:
                folder, _, base = pat.rpartition("/")
                parent = os.path.join(DATA, folder) if folder else DATA
                for n in listdir(parent):
                    p = os.path.join(parent, n)
                    if fnmatch.fnmatch(n, base) and not used(p):
                        add(p)

    plan = [{"path": MOUNT + p[len(ROOT):], "bytes": size(p)} for p in items]
    errors = []
    if REQ.get("apply"):
        for p in items:
            try:
                if os.path.isdir(p) and not os.path.islink(p):
                    shutil.rmtree(p)
                else:
                    os.remove(p)
            except OSError as e:
                errors.append("%s: %s" % (MOUNT + p[len(ROOT):], e.strerror or e))
    print(json.dumps({"items": plan, "bytes": sum(i["bytes"] for i in plan), "tags": sorted(tags),
                      "applied": bool(REQ.get("apply")), "errors": errors}))


main()
