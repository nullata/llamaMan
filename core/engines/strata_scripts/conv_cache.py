import json, mmap, os, sys
FLAGS = (("--conversation-cache-mib", "CONV_CACHE_MIB"), ("--conversation-cache-slots", "CONV_CACHE_SLOTS"))
MARK = "llamaman_user_args"
path = sys.argv[1]
with open(path) as f:
    cfg = json.load(f)
want = [(flag, os.environ.get(var, "").strip()) for flag, var in FLAGS]
want = [(flag, v) for flag, v in want if v.isascii() and v.isdigit()]
before = [a for a in (cfg.get(MARK) or []) if isinstance(a, str)]
user = cfg.get("user_args", [])
if (not want and not before) or not isinstance(user, list):
    sys.exit(0)


def engine():
    exe = str(cfg.get("exe") or "")
    if exe.startswith("component:"):
        from strata_control import engine_component as ec
        try:
            return ec.expand(exe, cfg, full=False)
        except TypeError:
            return ec.expand(exe, cfg)
    return exe if os.path.isabs(exe) else os.path.join(cfg.get("cwd") or ".", exe)


def has(program, flag):
    with open(program, "rb") as h, mmap.mmap(h.fileno(), 0, access=mmap.ACCESS_READ) as data:
        return data.find(flag.encode()) >= 0


program = None
if want:
    try:
        program = engine()
    except (Exception, SystemExit) as e:
        print(f"llamaman: conversation cache settings not applied: engine program not found ({e})")
drop = set(before) | {flag for flag, _ in want}
args, dropping = [], False
for a in map(str, user):
    if a.startswith("--"):
        dropping = a in drop
    if not dropping:
        args.append(a)
wrote = []
for flag, v in want if program else ():
    try:
        known = has(program, flag)
    except (OSError, ValueError) as e:
        print(f"llamaman: {flag} not applied: cannot read the engine program ({e})")
        continue
    if known:
        args += [flag, v]
        wrote.append(flag)
        print(f"llamaman: {flag} {v}")
    else:
        print(f"llamaman: {flag} not applied: this Strata engine does not have it")
new = {k: v for k, v in cfg.items() if k not in ("user_args", MARK)}
if args:
    new["user_args"] = args
if wrote:
    new[MARK] = wrote
if new != cfg:
    with open(path, "w") as f:
        json.dump(new, f, indent=1)
