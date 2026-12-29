# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

import json
import os
import re
import sys
import time

import requests

MULTIPART_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)

repo_id = os.environ.get("HF_REPO_ID", "")
local_dir = os.environ.get("HF_LOCAL_DIR", "")
filename = os.environ.get("HF_FILENAME", "").strip()
# The model file's path in the repo when it is held under another name there
# (#229: NemoChonk's CHiPS packs): fetched from it, saved as `filename`.
filename_path = os.environ.get("HF_FILENAME_PATH", "").strip().lstrip("/")
# More repo paths fetched by the same download (an engine's files beside the model).
extra_files = [f.strip().lstrip("/") for f in os.environ.get("HF_EXTRA_FILES", "").splitlines() if f.strip()]
# The repo files a whole-repo download fetches, when its engine picked them
# (api/downloads.py, #206). Empty fetches every file.
only_files = [f.strip() for f in os.environ.get("HF_ONLY_FILES", "").splitlines() if f.strip()]
# Files a repo holds split byte-wise (`split -b`: <file>.part-aa, .part-ab, ...):
# {joined file: [its parts in order]}, all of them repo paths in this download.
# Each part is appended to <file>.joining as it completes and then deleted, so
# the disk holds the file plus one part; <file> appears when every part is in.
try:
    joins = {str(k): [str(p) for p in v] for k, v in json.loads(os.environ.get("HF_JOINS") or "{}").items()}
except (ValueError, AttributeError):
    joins = {}
# Files from other repos fetched by the same download (#229): [{name: its path
# in local_dir, repo, revision, path: its path in that repo}].
try:
    extra_sources = [{k: str(x[k]) for k in ("name", "repo", "revision", "path")}
                     for x in json.loads(os.environ.get("HF_EXTRA_SOURCES") or "[]")]
except (ValueError, TypeError, KeyError):
    extra_sources = []
# A commit sha (or branch) to download from instead of main. Set for engines
# that pin their model files (core/engines/strata.py HF_REVISIONS).
revision = os.environ.get("HF_REVISION", "").strip() or "main"
token = os.environ.get("HF_TOKEN", "").strip() or None
speed_limit = int(os.environ.get("HF_SPEED_LIMIT", "0"))        # effective at launch (for log)
per_model_limit = int(os.environ.get("HF_PER_MODEL_SPEED_LIMIT", "0"))  # per-model fallback

_SUBPROCESS_SETTINGS_FILE = os.path.join(
    os.environ.get("DATA_DIR", "/data"), "subprocess_settings.json"
)

CHUNK_SIZE = 64 * 1024  # 64 KB

# Left in a whole-repo download's folder once every file is in: the repo, the
# commit and the files it fetched (#206). Not there while it's still fetching.
COMPLETE_MARKER = ".llamaman-download.json"
HF_API = "https://huggingface.co"

progress_path = os.environ.get("HF_PROGRESS_FILE", "").strip()

_PROGRESS = {
    "repo_id": repo_id,
    "filename": filename,
    "status": "downloading",   # downloading | done | error
    "error": None,
    "started_at": time.time(),
    "updated_at": time.time(),
    "parts": [],               # [{name, index, total, downloaded, size, speed, status}]
}
_last_progress_write = 0.0


def _write_progress(force: bool = False) -> None:
    """Atomically write the structured progress snapshot (throttled to ~2/sec)."""
    global _last_progress_write
    if not progress_path:
        return
    now = time.monotonic()
    if not force and now - _last_progress_write < 0.5:
        return
    _last_progress_write = now
    _PROGRESS["updated_at"] = time.time()
    try:
        tmp = progress_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(_PROGRESS, f)
        os.replace(tmp, progress_path)
    except Exception:
        pass


def _read_global_speed_limit() -> int:
    """Read the current global speed limit from the subprocess-facing settings
    snapshot (bytes/sec). Maintained by the main process regardless of storage
    backend, so live UI updates are picked up within 1 second by running
    downloads on both JSON and MariaDB backends.

    Returns:
        > 0  - global limit active
          0  - global limit explicitly disabled
         -1  - snapshot missing or unreadable (first run before any save,
               or the main process hasn't written it yet)
    """
    try:
        with open(_SUBPROCESS_SETTINGS_FILE) as f:
            s = json.load(f)
        mbps = float(s.get("global_speed_limit_mbps", 0) or 0)
        return int(mbps * 1_000_000 / 8) if mbps > 0 else 0
    except FileNotFoundError:
        return -1
    except Exception:
        return -1


def _effective_limit() -> int:
    """Return the current effective speed limit in bytes/sec (0 = unlimited).

    Priority:
      1. Global setting from settings.json if > 0
      2. Per-model limit if global is explicitly 0
      3. Launch-time effective limit (speed_limit) if settings.json is unreadable
    """
    g = _read_global_speed_limit()
    if g > 0:
        return g
    if g == 0:
        return per_model_limit
    return speed_limit  # settings.json unreadable >> launch-time fallback


def _headers(tok=None):
    h = {"User-Agent": "llamaman/1.0"}
    if tok:
        h["Authorization"] = f"Bearer {tok}"
    return h


def _fmt_size(n):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def _throttled_iter(resp):
    """Yield chunks, throttling to the current effective speed limit.

    Re-reads the global speed limit control file every second so that changes
    made in the UI take effect immediately on running downloads.
    Token bucket: when the limit changes, the bucket resets to the new rate.
    """
    lim = _effective_limit()
    last_check = time.monotonic()
    last = time.monotonic()
    bucket = float(lim) if lim > 0 else 0.0

    for chunk in resp.iter_content(chunk_size=CHUNK_SIZE):
        if not chunk:
            continue
        now = time.monotonic()

        # Re-read limit every second
        if now - last_check >= 1.0:
            new_lim = _effective_limit()
            if new_lim != lim:
                lim = new_lim
                bucket = float(lim) if lim > 0 else 0.0
            last_check = now

        if lim > 0:
            nbytes = len(chunk)
            bucket += (now - last) * lim
            if bucket > lim:
                bucket = float(lim)
            last = now
            bucket -= nbytes
            if bucket < 0:
                time.sleep(-bucket / lim)
                bucket = 0.0
                last = time.monotonic()
        else:
            last = now  # keep last current so bucket math is correct if limit is set later

        yield chunk


def list_repo_files(rid=None, tok=None, rev=None):
    """Fetch file list from HuggingFace API.

    Defaults to module-level repo_id/token/revision (script use); pass args
    when imported from another module.
    """
    return repo_snapshot(rid, tok, rev)[1]


def repo_snapshot(rid=None, tok=None, rev=None):
    """(commit, files) of a repo at a revision: the commit sha the revision
    is at now, and the file list as list_repo_files gives it. A whole-repo
    download pins the commit, so every file comes from the same one (#206)."""
    rid = rid or repo_id
    tok = tok if tok is not None else token
    rev = rev or revision
    # blobs=true is what makes HF populate `size` and the `lfs` object on each
    # sibling; without it the API returns rfilename only, so sizes came back
    # None and there was no content hash to compare against for updates.
    if rev == "main":
        url = f"{HF_API}/api/models/{rid}?blobs=true"
    else:
        url = f"{HF_API}/api/models/{rid}/revision/{rev}?blobs=true"
    r = requests.get(url, headers=_headers(tok), timeout=30)
    if r.status_code in (401, 403):
        raise RuntimeError(f"Authentication failed ({r.status_code}). Check your HF token.")
    if r.status_code == 404:
        raise RuntimeError(f"Repository not found: {rid}")
    r.raise_for_status()
    info = r.json()
    siblings = info.get("siblings", [])
    return info.get("sha") or "", [
        {
            "name": s["rfilename"],
            "size": s.get("size") or s.get("lfs", {}).get("size"),
            # sha256 of the file content, present only for LFS-tracked files
            # (which is every GGUF). Plain git blobs have no content hash here.
            "sha256": (s.get("lfs") or {}).get("sha256", ""),
        }
        for s in siblings
    ]


def download_file(fname, file_num=None, total_files=None, part_idx=None, src=None):
    """Download a single file with resume support and rate limiting. `src`
    ({repo, revision, path}) fetches it from another repo than this download's."""
    local_path = os.path.join(local_dir, fname)
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    url = (f"{HF_API}/{src['repo']}/resolve/{src['revision']}/{src['path']}" if src
           else f"{HF_API}/{repo_id}/resolve/{revision}/{fname}")

    part = None
    if part_idx is not None and 0 <= part_idx < len(_PROGRESS["parts"]):
        part = _PROGRESS["parts"][part_idx]
        part["status"] = "downloading"
        _write_progress(force=True)

    prefix = f"[{file_num}/{total_files}] " if file_num else ""
    print(f"{prefix}{fname}", flush=True)

    existing = 0
    if os.path.isfile(local_path):
        existing = os.path.getsize(local_path)

    hdrs = _headers(token)
    if existing > 0:
        hdrs["Range"] = f"bytes={existing}-"

    r = requests.get(url, headers=hdrs, stream=True, timeout=30, allow_redirects=True)

    if r.status_code == 416:
        print(f"  Already complete ({_fmt_size(existing)})", flush=True)
        if part is not None:
            part["downloaded"] = part.get("size") or existing
            part["speed"] = 0
            part["status"] = "done"
            _write_progress(force=True)
        return

    if existing > 0 and r.status_code == 200:
        existing = 0

    if r.status_code not in (200, 206):
        raise RuntimeError(f"HTTP {r.status_code} downloading {fname}: {r.text[:200]}")

    content_length = r.headers.get("Content-Length")
    total = int(content_length) + existing if content_length else None

    if existing > 0 and r.status_code == 206:
        print(f"  Resuming from {_fmt_size(existing)}", flush=True)
        mode = "ab"
    else:
        mode = "wb"
        existing = 0

    downloaded = existing
    if part is not None:
        if total is not None:
            part["size"] = total
        part["downloaded"] = downloaded
        _write_progress(force=True)
    last_print = time.monotonic()
    start_time = last_print

    with open(local_path, mode) as f:
        for chunk in _throttled_iter(r):
            f.write(chunk)
            downloaded += len(chunk)
            now = time.monotonic()
            if now - last_print >= 1.0:
                elapsed = now - start_time
                speed = (downloaded - existing) / elapsed if elapsed > 0 else 0
                pct = f"  {downloaded * 100 / total:.0f}%" if total else ""
                print(f"  {_fmt_size(downloaded)}{f' / {_fmt_size(total)}' if total else ''}{pct}  {_fmt_size(speed)}/s", flush=True)
                if part is not None:
                    part["downloaded"] = downloaded
                    part["speed"] = speed
                    _write_progress()
                last_print = now

    elapsed = time.monotonic() - start_time
    speed = (downloaded - existing) / elapsed if elapsed > 0 else 0
    print(f"  {_fmt_size(downloaded)}{f' / {_fmt_size(total)}' if total else ''}  100%  {_fmt_size(speed)}/s  done", flush=True)
    if part is not None:
        part["downloaded"] = downloaded
        part["speed"] = speed
        part["status"] = "done"
        _write_progress(force=True)


def _joined_upto(joining: str, sizes: list[int]) -> int:
    """How many whole parts `joining` holds; a part appended only partly (a stop
    mid-append) is cut off so the next run appends it again."""
    have = os.path.getsize(joining) if os.path.isfile(joining) else 0
    n = end = 0
    for size in sizes:
        if end + size > have:
            break
        end += size
        n += 1
    if have != end:
        with open(joining, "r+b") as f:
            f.truncate(end)
    return n


def download_joined(target: str, parts: list[dict], first_idx: int, total_files: int) -> None:
    """Fetch `target` from its parts: each is downloaded, appended to
    <target>.joining and deleted; a part already in the joined file is skipped,
    so a resumed download carries on after the last whole part."""
    dst = os.path.join(local_dir, target)
    sizes = [int(p.get("size") or 0) for p in parts]
    if os.path.isfile(dst) and os.path.getsize(dst) == sum(sizes):
        print(f"{target}: already complete", flush=True)
        for i in range(len(parts)):
            _mark_part_done(first_idx + i)
        return
    joining = dst + ".joining"
    done_n = _joined_upto(joining, sizes)
    for i, p in enumerate(parts):
        if i < done_n:
            leftover = os.path.join(local_dir, p["name"])
            if os.path.isfile(leftover):
                os.remove(leftover)
            _mark_part_done(first_idx + i)
            continue
        download_file(p["name"], file_num=first_idx + i + 1, total_files=total_files, part_idx=first_idx + i)
        src = os.path.join(local_dir, p["name"])
        got = os.path.getsize(src)
        if got != sizes[i]:
            raise RuntimeError(f"{p['name']} is {got} bytes, not the {sizes[i]} the repo lists")
        print(f"  joining {p['name']} into {target}", flush=True)
        with open(joining, "ab") as out, open(src, "rb") as f:
            while chunk := f.read(16 * 1024 * 1024):
                out.write(chunk)
        os.remove(src)
    os.replace(joining, dst)
    print(f"{target}: {len(parts)} parts joined", flush=True)


def _mark_part_done(idx: int) -> None:
    if 0 <= idx < len(_PROGRESS["parts"]):
        part = _PROGRESS["parts"][idx]
        part["downloaded"] = part.get("size") or 0
        part["speed"] = 0
        part["status"] = "done"
        _write_progress(force=True)


def resolve_filename(requested: str, repo_files: list[dict], rid: str = "") -> list[dict]:
    """Resolve a user-supplied filename to one or more repo-relative paths.

    Handles two UI gotchas: HF's file browser shows only basenames even when
    the file is nested in a subfolder, and multipart GGUFs ("...-00001-of-00008.gguf")
    are useless without their siblings. Matches by exact path first, then by
    basename; if the resolved name is a multipart shard, expands to every shard
    in that group so the user only has to pick one. Shards the repo doesn't
    have are left out (missing_shards names them): some repos keep a shard
    elsewhere, e.g. a PLE table shared by every build, loaded with --ple.
    """
    rid = rid or repo_id
    requested_norm = requested.strip().lstrip("/")
    by_path = {f["name"]: f for f in repo_files}

    match = by_path.get(requested_norm)
    if match is None:
        basename = os.path.basename(requested_norm)
        basename_matches = [f for f in repo_files if os.path.basename(f["name"]) == basename]
        if len(basename_matches) == 1:
            match = basename_matches[0]
        elif len(basename_matches) > 1:
            paths = ", ".join(f["name"] for f in basename_matches)
            raise RuntimeError(f"Ambiguous filename '{basename}' matches multiple paths: {paths}")
        else:
            raise RuntimeError(f"File '{requested}' not found in {rid}")

    m = MULTIPART_RE.match(match["name"])
    if not m:
        return [match]

    return [by_path[n] for n in _shard_names(match["name"]) if n in by_path]


def _shard_names(name: str) -> list[str]:
    """Every shard name of the multipart group `name` belongs to ([] if none)."""
    m = MULTIPART_RE.match(name)
    if not m:
        return []
    stem, total_str = m.group(1), m.group(3)
    return [f"{stem}-{i:05d}-of-{total_str}.gguf" for i in range(1, int(total_str) + 1)]


def missing_shards(targets: list[dict], repo_files: list[dict]) -> list[str]:
    """The shards of the resolved multipart group that the repo doesn't have."""
    if not targets:
        return []
    listed = {f["name"] for f in repo_files}
    return [n for n in _shard_names(targets[0]["name"]) if n not in listed]


def _marker_path() -> str:
    return os.path.join(local_dir, COMPLETE_MARKER)


def _clear_marker() -> None:
    try:
        os.remove(_marker_path())
    except FileNotFoundError:
        pass


def _write_marker(targets: list[dict]) -> None:
    path = _marker_path()
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"repo_id": repo_id, "commit": revision,
                   "files": [t["name"] for t in targets],
                   "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, f, indent=2)
    os.replace(tmp, path)


def main():
    print(f"Starting download: {repo_id}", flush=True)
    if filename:
        print(f"Single file: {filename}", flush=True)
    if revision != "main":
        print(f"Revision: {revision}", flush=True)
    print(f"Destination: {local_dir}", flush=True)
    if speed_limit:
        print(f"Speed limit: {speed_limit * 8 / 1_000_000:.0f} Mbps ({speed_limit / 1024 / 1024:.1f} MB/s)", flush=True)
    print("", flush=True)

    try:
        if not filename:
            # The folder isn't whole again until this download finishes.
            _clear_marker()
        print("Fetching file list...", flush=True)
        all_files = list_repo_files()
        if not all_files:
            raise RuntimeError(f"No files found in {repo_id}")

        if filename_path:                           # held under another name
            held = next((f for f in all_files if f["name"] == filename_path), None)
            if held is None:
                raise RuntimeError(f"{repo_id} has no {filename_path}")
            targets = [{**held, "name": filename,
                        "_src": {"name": filename, "repo": repo_id, "revision": revision, "path": filename_path}}]
        elif filename in joins:                     # the model itself is held in parts
            by_path0 = {f["name"]: f for f in all_files}
            missing = [p for p in joins[filename] if p not in by_path0]
            if missing:
                raise RuntimeError(f"{repo_id} has no {', '.join(missing)}")
            targets = [by_path0[p] for p in joins[filename]]
        else:
            targets = resolve_filename(filename, all_files) if filename else all_files
            if not filename and only_files:
                by_name = {f["name"]: f for f in all_files}
                absent = [n for n in only_files if n not in by_name]
                if absent:
                    raise RuntimeError(f"{repo_id} has no {', '.join(absent)}")
                targets = [by_name[n] for n in only_files]
            for name in (missing_shards(targets, all_files) if filename else ()):
                print(f"Warning: {name} is not in {repo_id}; the model needs it beside it "
                      "or passed with --ple", flush=True)
        if extra_files:
            by_path = {f["name"]: f for f in all_files}
            absent = [f for f in extra_files if f not in by_path]
            if absent:
                raise RuntimeError(f"{repo_id} has no {', '.join(absent)}")
            targets = targets + [by_path[f] for f in extra_files if by_path[f] not in targets]
        for rid, rev in dict.fromkeys((x["repo"], x["revision"]) for x in extra_sources):
            theirs = {f["name"]: f for f in list_repo_files(rid, token, rev)}
            mine = [x for x in extra_sources if (x["repo"], x["revision"]) == (rid, rev)]
            absent = [x["path"] for x in mine if x["path"] not in theirs]
            if absent:
                raise RuntimeError(f"{rid} has no {', '.join(absent)}")
            targets = targets + [{**theirs[x["path"]], "name": x["name"], "_src": x} for x in mine]

        _PROGRESS["parts"] = [
            {
                "name": finfo["name"],
                "index": i,
                "total": len(targets),
                "downloaded": 0,
                "size": finfo.get("size"),
                "speed": 0,
                "status": "pending",
            }
            for i, finfo in enumerate(targets, 1)
        ]
        _write_progress(force=True)

        single = bool(filename) and len(targets) == 1 and targets[0]["name"] == filename.strip().lstrip("/")
        if single:
            download_file(targets[0]["name"], part_idx=0, src=targets[0].get("_src"))
        else:
            print(f"Resolved to {len(targets)} file(s)" if filename else f"Found {len(targets)} files", flush=True)
            print("", flush=True)
            part_of = {p: t for t, ps in joins.items() for p in ps}
            for i, finfo in enumerate(targets, 1):
                target = part_of.get(finfo["name"])
                if target is None:
                    download_file(finfo["name"], file_num=i, total_files=len(targets), part_idx=i - 1,
                                  src=finfo.get("_src"))
                elif finfo["name"] == joins[target][0]:
                    names = joins[target]
                    by_name = {t["name"]: (j, t) for j, t in enumerate(targets)}
                    if any(n not in by_name for n in names):
                        raise RuntimeError(f"{target}: not every part is in this download")
                    download_joined(target, [by_name[n][1] for n in names], by_name[names[0]][0], len(targets))

        if not filename:
            _write_marker(targets)
        _PROGRESS["status"] = "done"
        _write_progress(force=True)
        print(f"\nCompleted: {local_dir}", flush=True)
        sys.exit(0)

    except Exception as e:
        _PROGRESS["status"] = "error"
        _PROGRESS["error"] = str(e)
        _write_progress(force=True)
        print(f"\nError: {e}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
