# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""The per-file header caches in api/models.py are bounded (#181 side note).

_ple_cache, _gguf_cache and _tensor_types_cache key a parsed GGUF header on
the file's path and re-read it when mtime or size changes. They were never
evicted: a deleted, moved or archived model left its key behind for the life
of the worker. Now a lookup of a missing file drops its key,
invalidate_library_cache() sweeps out every key whose file is gone, and a
per-cache LRU cap backstops out-of-band churn. Hits, and the mtime/size
refresh, behave as before.
"""

import os
import struct
import tempfile
import threading
import unittest
from unittest.mock import patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

import api.models as models_api


def _gguf_string(s: str) -> bytes:
    raw = s.encode()
    return struct.pack("<Q", len(raw)) + raw


def _write_gguf(path: str, arch: str = "llama", tensors=("blk.0.weight",)) -> str:
    """A minimal GGUF: one string KV (general.architecture) and a tensor
    directory of 1-dim F16 tensors. Enough for all three header readers."""
    body = b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", len(tensors), 1)
    body += _gguf_string("general.architecture") + struct.pack("<I", 8) + _gguf_string(arch)
    for name in tensors:
        body += _gguf_string(name) + struct.pack("<I", 1) + struct.pack("<Q", 4)
        body += struct.pack("<I", 1) + struct.pack("<Q", 0)
    with open(path, "wb") as f:
        f.write(body)
    return path


_CACHES = ("_ple_cache", "_gguf_cache", "_tensor_types_cache")


def _touch_all(path: str) -> None:
    models_api.is_ple_table(path)
    models_api.get_cached_gguf_metadata(path)
    models_api.get_gguf_tensor_types(path)


class _SideCacheCase(unittest.TestCase):
    """Each test starts from empty caches and leaves them empty."""

    def setUp(self):
        self._clear()
        self.addCleanup(self._clear)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name

    @staticmethod
    def _clear():
        with models_api._gguf_cache_lock:
            for name in _CACHES:
                getattr(models_api, name).clear()

    def _file(self, name: str, **kw) -> str:
        return _write_gguf(os.path.join(self.tmp, name), **kw)

    def assertCached(self, path, msg=None):
        for name in _CACHES:
            self.assertIn(path, getattr(models_api, name), msg or name)

    def assertNotCached(self, path, msg=None):
        for name in _CACHES:
            self.assertNotIn(path, getattr(models_api, name), msg or name)


class ReaderBehaviourTests(_SideCacheCase):
    """What the caches did before bounding still holds."""

    def test_readers_parse_and_cache(self):
        ple = self._file("ngram.gguf", tensors=(models_api.PLE_TENSOR,))
        model = self._file("model.gguf", tensors=("a.weight", "b.weight"))

        self.assertTrue(models_api.is_ple_table(ple))
        self.assertFalse(models_api.is_ple_table(model))
        self.assertEqual(models_api.get_cached_gguf_metadata(model), {"general.architecture": "llama"})
        self.assertEqual(models_api.get_gguf_tensor_types(model), {"a.weight": "F16", "b.weight": "F16"})

    def test_hit_does_not_reparse(self):
        path = self._file("model.gguf")
        with patch.object(models_api, "get_gguf_full_metadata",
                          wraps=models_api.get_gguf_full_metadata) as parse:
            first = models_api.get_cached_gguf_metadata(path)
            second = models_api.get_cached_gguf_metadata(path)
        self.assertEqual(parse.call_count, 1)
        self.assertIs(first, second, "a hit returns the cached dict, as before")

    def test_ple_false_verdict_is_a_hit(self):
        path = self._file("model.gguf")
        self.assertFalse(models_api.is_ple_table(path))
        with patch.object(models_api, "_read_gguf_string", side_effect=AssertionError("re-read")):
            self.assertFalse(models_api.is_ple_table(path))

    def test_changed_mtime_or_size_refreshes(self):
        path = self._file("model.gguf", arch="llama", tensors=("a.weight",))
        _touch_all(path)

        # Same path, new content (an update swap): a PLE table of another arch.
        _write_gguf(path, arch="qwen4-longer", tensors=(models_api.PLE_TENSOR,))
        st = os.stat(path)
        os.utime(path, (st.st_atime, st.st_mtime + 5))

        self.assertTrue(models_api.is_ple_table(path))
        self.assertEqual(models_api.get_cached_gguf_metadata(path)["general.architecture"], "qwen4-longer")
        self.assertEqual(models_api.get_gguf_tensor_types(path), {models_api.PLE_TENSOR: "F16"})
        for name in _CACHES:
            self.assertEqual(len(getattr(models_api, name)), 1, name)

    def test_missing_file_is_never_cached(self):
        path = os.path.join(self.tmp, "nope.gguf")
        _touch_all(path)
        self.assertNotCached(path)


class EvictionTests(_SideCacheCase):
    """Keys for files that are gone do not outlive them."""

    def test_lookup_of_a_deleted_file_drops_its_key(self):
        path = self._file("model.gguf")
        _touch_all(path)
        self.assertCached(path)

        os.remove(path)
        self.assertFalse(models_api.is_ple_table(path))
        self.assertEqual(models_api.get_cached_gguf_metadata(path), {})
        self.assertEqual(models_api.get_gguf_tensor_types(path), {})
        self.assertNotCached(path, "a stat miss must evict")

    def test_unreadable_is_not_gone(self):
        # EACCES / a stale NFS handle says nothing about the file: keep the
        # entry so a storage hiccup doesn't cost a re-parse of the library.
        path = self._file("model.gguf")
        _touch_all(path)
        with patch.object(models_api.os, "stat", side_effect=PermissionError("nope")):
            self.assertEqual(models_api.get_cached_gguf_metadata(path), {})
            models_api.invalidate_library_cache()
        self.assertCached(path)

    def test_invalidate_prunes_gone_files_and_keeps_present_ones(self):
        kept = self._file("kept.gguf")
        gone = self._file("gone.gguf")
        os.mkdir(os.path.join(self.tmp, ".llamaman-partial-abc"))
        partial = self._file(os.path.join(".llamaman-partial-abc", "moving.gguf"))
        for p in (kept, gone, partial):
            _touch_all(p)
        kept_meta = models_api.get_cached_gguf_metadata(kept)

        os.remove(gone)
        os.rename(os.path.join(self.tmp, ".llamaman-partial-abc"), os.path.join(self.tmp, "moved"))
        models_api.invalidate_library_cache()

        self.assertNotCached(gone, "invalidate must sweep a deleted file")
        self.assertNotCached(partial, "invalidate must sweep a finished move's partial path")
        self.assertCached(kept)
        with patch.object(models_api, "get_gguf_full_metadata", side_effect=AssertionError("re-parse")):
            self.assertIs(models_api.get_cached_gguf_metadata(kept), kept_meta,
                          "a present file must stay a hit across an invalidation")

    def test_delete_route_drops_the_side_cache_keys(self):
        from flask import Flask
        path = self._file("gone.gguf")
        keep = self._file("keep.gguf")
        _touch_all(path)
        _touch_all(keep)

        app = Flask(__name__)
        app.register_blueprint(models_api.bp)
        with patch.object(models_api, "MODELS_DIR", self.tmp), \
                patch("core.archive.busy_reason", return_value=None), \
                patch.object(models_api, "remove_model_sources_for_path"), \
                patch.object(models_api, "forget_pairings"):
            resp = app.test_client().post("/api/models/delete", json={"path": path})
        self.assertEqual(resp.status_code, 200, resp.get_data(as_text=True))
        self.assertNotCached(path, "delete must drop the file's cache entries")
        self.assertCached(keep)


class CapTests(_SideCacheCase):
    """The entry cap evicts least recently used first."""

    def test_cap_evicts_the_oldest(self):
        paths = [self._file(f"m{i}.gguf") for i in range(4)]
        with patch.object(models_api, "GGUF_CACHE_MAX", 3), \
                patch.object(models_api, "PLE_CACHE_MAX", 3), \
                patch.object(models_api, "TENSOR_TYPES_CACHE_MAX", 3):
            for p in paths:
                _touch_all(p)
        for name in _CACHES:
            self.assertEqual(list(getattr(models_api, name)), paths[1:], name)

    def test_a_hit_protects_an_entry_from_eviction(self):
        a, b, c = (self._file(f"{n}.gguf") for n in "abc")
        with patch.object(models_api, "GGUF_CACHE_MAX", 2):
            models_api.get_cached_gguf_metadata(a)
            models_api.get_cached_gguf_metadata(b)
            models_api.get_cached_gguf_metadata(a)      # a is now the most recent
            models_api.get_cached_gguf_metadata(c)
        self.assertEqual(list(models_api._gguf_cache), [a, c])

    def test_default_caps_leave_a_library_listing_warm(self):
        # /api/tags and /v1/models read every library GGUF per call; a cap
        # below the library size would re-parse on every listing.
        self.assertGreaterEqual(models_api.GGUF_CACHE_MAX, 1024)
        self.assertGreaterEqual(models_api.PLE_CACHE_MAX, models_api.GGUF_CACHE_MAX)
        paths = [self._file(f"m{i}.gguf") for i in range(40)]
        for p in paths:
            models_api.get_cached_gguf_metadata(p)
        with patch.object(models_api, "get_gguf_full_metadata", side_effect=AssertionError("re-parse")):
            for p in paths:
                models_api.get_cached_gguf_metadata(p)


class RaceTests(_SideCacheCase):
    """A sweep and a fill running at once."""

    def test_fill_racing_an_invalidation_does_not_resurrect_the_key(self):
        # Parse starts, the app deletes the file and invalidates, the parse
        # finishes: its result describes a file that is gone and must not be
        # stored - nothing would ever look that path up again to evict it.
        path = self._file("model.gguf")
        parsing, release = threading.Event(), threading.Event()
        real = models_api.get_gguf_full_metadata

        def slow_parse(p):
            meta = real(p)
            parsing.set()
            self.assertTrue(release.wait(5))
            return meta

        out = {}
        with patch.object(models_api, "get_gguf_full_metadata", side_effect=slow_parse):
            t = threading.Thread(target=lambda: out.update(meta=models_api.get_cached_gguf_metadata(path)))
            t.start()
            self.assertTrue(parsing.wait(5))
            os.remove(path)
            models_api.invalidate_library_cache()
            release.set()
            t.join(5)
        self.assertFalse(t.is_alive())
        self.assertEqual(out["meta"]["general.architecture"], "llama", "the caller still gets its answer")
        self.assertNotIn(path, models_api._gguf_cache, "a fill must not undo the sweep")

    def test_sweep_keeps_an_entry_refreshed_while_it_was_statting(self):
        # The sweep saw the path missing, but by the time it takes the lock a
        # lookup has stored a fresh entry for a file that is back (delete +
        # re-download): that newer entry is not the one it checked.
        path = self._file("model.gguf")
        models_api.get_cached_gguf_metadata(path)
        os.remove(path)
        real_stat = os.stat
        fired = []

        def stat_then_recreate(p, *a, **kw):
            try:
                return real_stat(p, *a, **kw)
            except FileNotFoundError:
                if p == path and not fired:
                    fired.append(1)
                    _write_gguf(path, arch="fresh")
                    fresh = real_stat(path)
                    with models_api._gguf_cache_lock:
                        models_api._gguf_cache[path] = (fresh.st_mtime, fresh.st_size, {"new": True})
                raise

        with patch.object(models_api.os, "stat", side_effect=stat_then_recreate):
            models_api.invalidate_library_cache()
        self.assertTrue(fired)
        self.assertEqual(models_api._gguf_cache[path][2], {"new": True})

    def test_concurrent_fills_and_sweeps_stay_bounded(self):
        paths = [self._file(f"m{i}.gguf") for i in range(12)]
        errors = []
        stop = threading.Event()

        def reader(offset):
            try:
                i = offset
                while not stop.is_set():
                    _touch_all(paths[i % len(paths)])
                    i += 1
            except Exception as e:                      # pragma: no cover
                errors.append(e)

        def sweeper():
            try:
                for i in range(60):
                    victim = paths[i % len(paths)]
                    os.remove(victim)
                    models_api.invalidate_library_cache()
                    _write_gguf(victim)
            except Exception as e:                      # pragma: no cover
                errors.append(e)

        with patch.object(models_api, "GGUF_CACHE_MAX", 5), \
                patch.object(models_api, "PLE_CACHE_MAX", 5), \
                patch.object(models_api, "TENSOR_TYPES_CACHE_MAX", 5):
            threads = [threading.Thread(target=reader, args=(n,)) for n in range(4)]
            for t in threads:
                t.start()
            sweeper()
            stop.set()
            for t in threads:
                t.join(5)
            self.assertFalse(any(t.is_alive() for t in threads))
            self.assertEqual(errors, [])
            for name in _CACHES:
                self.assertLessEqual(len(getattr(models_api, name)), 5, name)


class DiscoverModelsTests(_SideCacheCase):
    """The library scan is the PLE cache's only writer."""

    def test_rescan_after_a_delete_leaves_no_orphan(self):
        a = self._file("a.gguf")
        b = self._file("b.gguf")
        with patch("core.engines.file_engine_models", return_value=[]):
            self.assertEqual(len(models_api.discover_models(self.tmp)), 2)
            self.assertEqual(sorted(models_api._ple_cache), [a, b])
            os.remove(b)
            models_api.invalidate_library_cache()
            self.assertEqual(len(models_api.discover_models(self.tmp)), 1)
        self.assertEqual(list(models_api._ple_cache), [a])


if __name__ == "__main__":
    unittest.main()
