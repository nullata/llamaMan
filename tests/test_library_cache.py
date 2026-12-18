# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""The request-path library cache (#181).

_library() feeds every inference request's model lookup; it used to run a
full discover_models walk (3 rglobs + a stat walk per HF folder) per request.
It is now cached with a 3s TTL, keyed on MODELS_DIR + scan-function identity,
invalidated when the app itself changes MODELS_DIR, and guarded against the
scan-racing-an-invalidation lost-update.
"""

import os
import threading
import time
import unittest
from unittest.mock import patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

import api.llamaman as llamaman
import api.models as models_api


def _entry(name):
    return {"name": name, "path": f"/models/{name}/{name}.gguf",
            "type": "gguf", "quant": "Q4_K_M", "size_bytes": 1, "size_display": "1 B"}


class CachedLibraryTests(unittest.TestCase):
    """api.models.cached_library itself."""

    def test_ttl_hits_and_misses(self):
        calls = []

        def scan(d):
            calls.append(d)
            return [_entry("a")]

        with patch.object(models_api, "LIBRARY_CACHE_TTL", 0.2):
            r1 = models_api.cached_library("/dir", scan)
            r2 = models_api.cached_library("/dir", scan)
            self.assertEqual(len(calls), 1)
            self.assertEqual(r1, r2)
            time.sleep(0.25)
            models_api.cached_library("/dir", scan)
            self.assertEqual(len(calls), 2)

    def test_reset_forces_rescan(self):
        calls = []

        def scan(d):
            calls.append(1)
            return [_entry("a")]

        models_api.cached_library("/dir", scan)
        models_api.cached_library("/dir", scan)
        self.assertEqual(len(calls), 1)
        models_api.invalidate_library_cache()
        models_api.cached_library("/dir", scan)
        self.assertEqual(len(calls), 2)

    def test_different_scan_function_misses(self):
        # A patched discover_models (tests) must never read another
        # function's cached list.
        a_calls, b_calls = [], []

        def scan_a(d):
            a_calls.append(1)
            return [_entry("a")]

        def scan_b(d):
            b_calls.append(1)
            return [_entry("b")]

        models_api.cached_library("/dir", scan_a)
        r = models_api.cached_library("/dir", scan_b)
        self.assertEqual(len(a_calls), 1)
        self.assertEqual(len(b_calls), 1)
        self.assertEqual(r[0]["name"], "b")

    def test_different_dir_misses(self):
        calls = []

        def scan(d):
            calls.append(d)
            return [_entry(os.path.basename(d))]

        models_api.cached_library("/dir1", scan)
        models_api.cached_library("/dir2", scan)
        self.assertEqual(calls, ["/dir1", "/dir2"])

    def test_returned_entries_are_copies(self):
        def scan(d):
            return [_entry("a")]

        r1 = models_api.cached_library("/dir", scan)
        r1[0]["name"] = "mutated"
        r2 = models_api.cached_library("/dir", scan)
        self.assertEqual(r2[0]["name"], "a")

    def test_empty_result_is_cached(self):
        # Truthiness as a cache-miss test would rescan forever on an empty
        # library.
        calls = []

        def scan(d):
            calls.append(1)
            return []

        models_api.cached_library("/dir", scan)
        models_api.cached_library("/dir", scan)
        self.assertEqual(len(calls), 1)

    def test_invalidation_during_a_scan_is_not_lost(self):
        # The scan starts, an invalidation lands, the scan finishes: its
        # result predates the change and must NOT be stored.
        started = threading.Event()
        release = threading.Event()

        def scan(d):
            started.set()
            release.wait(5)
            return [_entry("stale")]

        t = threading.Thread(target=models_api.cached_library, args=("/dir", scan))
        t.start()
        self.assertTrue(started.wait(5))
        models_api.invalidate_library_cache()
        release.set()
        t.join(5)

        calls = []

        def scan2(d):
            calls.append(1)
            return [_entry("fresh")]

        r = models_api.cached_library("/dir", scan2)
        self.assertEqual(len(calls), 1, "the pre-invalidation scan was stored")
        self.assertEqual(r[0]["name"], "fresh")

    def test_generation_bumps_on_invalidate(self):
        before = models_api.library_cache_reset_count()
        models_api.invalidate_library_cache()
        self.assertEqual(models_api.library_cache_reset_count(), before + 1)


class LibraryWiringTests(unittest.TestCase):
    """api.llamaman._library goes through the cache, and patched scans miss."""

    def test_library_cached_across_calls(self):
        with patch.object(llamaman, "discover_models", return_value=[_entry("a")]) as dm:
            llamaman._library()
            llamaman._library()
            self.assertEqual(dm.call_count, 1)

    def test_return_value_change_needs_a_reset(self):
        # One MagicMock whose return_value changes keeps its identity, so the
        # cache holds within the TTL - callers that change a mock's return
        # value mid-test must invalidate (or re-patch, which swaps the
        # function object and misses).
        with patch.object(llamaman, "discover_models", return_value=[_entry("a")]) as dm:
            llamaman._library()
            dm.return_value = [_entry("b")]
            r = llamaman._library()
            self.assertEqual(r[0]["name"], "a")  # still the cached scan
            models_api.invalidate_library_cache()
            r2 = llamaman._library()
            self.assertEqual(r2[0]["name"], "b")

    def test_invalidate_then_fresh_scan(self):
        with patch.object(llamaman, "discover_models", return_value=[_entry("a")]) as dm:
            llamaman._library()
            dm.return_value = [_entry("b")]
            models_api.invalidate_library_cache()
            r = llamaman._library()
        self.assertEqual(r[0]["name"], "b")

    def test_advertised_library_uses_the_cache(self):
        with patch.object(llamaman, "discover_models", return_value=[_entry("a")]) as dm:
            llamaman._advertised_library()
            llamaman._advertised_library()
            self.assertEqual(dm.call_count, 1)


class DeleteInvalidationTests(unittest.TestCase):
    """The delete route invalidates: the user sees their own delete now."""

    def test_delete_rescans(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            gguf = os.path.join(tmp, "m.gguf")
            with open(gguf, "w") as f:
                f.write("x")
            with patch.object(models_api, "MODELS_DIR", tmp), \
                 patch.object(llamaman, "MODELS_DIR", tmp), \
                 patch("core.model_updates.local_hash_state", return_value=None), \
                 patch("core.archive.busy_reason", return_value=None), \
                 patch.object(models_api, "remove_model_sources_for_path"), \
                 patch("core.mmproj_pairing.forget_pairings"), \
                 patch("core.strata_cleanup.cleanup_after_delete", return_value=[]), \
                 patch.object(models_api, "discover_models", wraps=models_api.discover_models) as dm, \
                 patch.object(llamaman, "discover_models", wraps=models_api.discover_models) as dm_l:
                models_api.invalidate_library_cache()
                first = llamaman._library()
                self.assertTrue(any(m["name"] == "m" for m in first))
                self.assertEqual(dm_l.call_count, 1)
                # Same again: cached.
                llamaman._library()
                self.assertEqual(dm_l.call_count, 1)

                from flask import Flask
                app = Flask(__name__)
                app.register_blueprint(models_api.bp)
                with patch("core.runtime_settings.strata_enabled", return_value=False), \
                     patch("storage.get_storage") as gs:
                    gs.return_value.get_model_sources.return_value = {}
                    resp = app.test_client().post("/api/models/delete", json={"path": gguf})
                self.assertEqual(resp.status_code, 200)

                after = llamaman._library()
                self.assertFalse(any(m["name"] == "m" for m in after))
                self.assertEqual(dm_l.call_count, 2, "delete must invalidate the cache")


class SingleLookupTests(unittest.TestCase):
    """An unknown name no longer scans twice in one request: the old code
    scanned in the alias branch (_stopped_alias_error) and again below."""

    def test_unknown_name_scans_once(self):
        from core.state import instances, instances_lock
        with instances_lock:
            saved = dict(instances)
            instances.clear()
        self.addCleanup(lambda: (instances.clear(), instances.update(saved)))

        calls = []
        real = llamaman._find_model_by_name

        def counting(name):
            calls.append(name)
            return real(name)

        models_api.invalidate_library_cache()
        with patch.object(llamaman, "_find_model_by_name", counting), \
             patch.object(llamaman, "discover_models", return_value=[]), \
             patch("core.model_alias.resolve_to_path", return_value=None), \
             patch("api.cluster.group_unroutable_error", return_value=None):
            inst, err = llamaman._ensure_model_running("no-such-model")
        self.assertIsNone(inst)
        self.assertIn("not found", err or "")
        self.assertEqual(len(calls), 1, f"_find_model_by_name ran {len(calls)} times, expected 1")


if __name__ == "__main__":
    unittest.main()
