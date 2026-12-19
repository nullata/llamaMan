# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Request-path Strata attribution no longer rescans the catalogue per file (#185).

Two changes, both measured with cProfile over a 400-entry library (the cost
was CPU, not disk):

1. StrataEngine.owns_model_path now tests the cheap /strata/ prefix BEFORE
   parse_model_path. Library entries are real file paths, so the old order
   ran a full model_for_file family x size scan per entry per lookup and
   threw the answer away at the prefix check.
2. model_for_file's exact-published-name pass is a {name: (family, size)}
   index built over the current catalogue (same iteration order, same
   first-match-wins semantics as the loop it replaces). _apply_catalogue,
   the only runtime writer of FAMILIES/SIZES, drops it; it rebuilds lazily.
"""

import copy
import os
import unittest
from unittest.mock import patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

import core.engines as engines
import core.engines.strata as S

ENGINE = S.StrataEngine()
STRATA_PATHS = ["/strata/qwen-IQ2_XS", " /strata/x", "strata/qwen-IQ2_XS",
                "STRATA/QWEN-IQ2_XS"]
FILE_PATHS = ["/models/whatever.gguf", "/models/some/dir/model-Q4_K_M.gguf",
              "model.gguf", "", None, 42, os.path.join("rel", "a.gguf")]


class OwnsPathOrderTests(unittest.TestCase):
    """The prefix check runs first; a plain file never reaches model_for_file."""

    def test_plain_paths_never_call_model_for_file(self):
        def boom(*_a, **_k):
            raise AssertionError("model_for_file called for a non-/strata/ path")
        with patch.object(S, "model_for_file", boom):
            for p in FILE_PATHS:
                self.assertFalse(ENGINE.owns_model_path(p))
            self.assertIsNone(engines.engine_for_path("/models/whatever.gguf"))

    def test_old_and_new_expressions_agree(self):
        for p in STRATA_PATHS + FILE_PATHS:
            old = (S.parse_model_path(p) is not None
                   and str(p).startswith(S.PATH_PREFIX))
            self.assertEqual(ENGINE.owns_model_path(p), old, p)

    def test_real_strata_paths_still_own(self):
        self.assertTrue(ENGINE.owns_model_path("/strata/qwen-IQ2_XS"))
        self.assertEqual(engines.engine_for_path("/strata/qwen-IQ2_XS"), "strata")

    def test_strata_prefix_but_unknown_model_does_not_own(self):
        self.assertFalse(ENGINE.owns_model_path("/strata/not-in-the-catalogue-xyz"))


def old_scan(families, sizes, name):
    """The loop the index replaced, as reference."""
    def fam_sizes(family):
        fam = families.get(family, {})
        if fam.get("models"):
            return fam["models"]
        return {s: m for s, m in sizes.items() if family in m["families"]}

    def attr(family, size, key):
        v = fam_sizes(family).get(size, {}).get(key)
        return v if v is not None else families[family][key]

    def shards(family, size):
        f = attr(family, size, "file")
        return [f.format(q=size, i=i) for i in range(1, attr(family, size, "shards") + 1)]

    for family in families:
        for size in fam_sizes(family):
            if name in shards(family, size):
                return family, size
    return None


class PublishedIndexParityTests(unittest.TestCase):
    """The index answers exactly what the scan answered, for every name."""

    def setUp(self):
        # These tests swap the catalogue tables; restore exactly what was
        # there before, or we poison later modules like #186's flake did.
        saved = (copy.deepcopy(S.FAMILIES), copy.deepcopy(S.SIZES),
                 dict(S.HF_REVISIONS))
        self.addCleanup(lambda: S._apply_catalogue(*saved))

    def _tables_variants(self):
        yield "built-in", copy.deepcopy(S.FAMILIES), copy.deepcopy(S.SIZES)
        fam = copy.deepcopy(S.FAMILIES)
        sizes = copy.deepcopy(S.SIZES)
        target = next(f for f, d in fam.items() if d.get("models"))
        fam[target]["models"]["QQ99"] = {"file": "custom-QQ99.gguf", "shards": 1}
        yield "added size", fam, sizes
        # A name two families would both claim: first in iteration order wins.
        fam2 = copy.deepcopy(S.FAMILIES)
        a, b = [f for f, d in fam2.items() if not d.get("models")][:2]
        fam2[a].setdefault("models", {})
        sizes2 = copy.deepcopy(S.SIZES)
        sizes2["ZZ_SHARED"] = {"families": (a, b), "download_gb": 1.0, "ram_gb": 1}
        fam2[a]["file-clone"] = None
        yield "shared size", fam2, sizes2

    def test_parity_over_every_published_name(self):
        for label, fam, sizes in self._tables_variants():
            S._apply_catalogue(fam, sizes, dict(S.HF_REVISIONS))
            names = set()
            for f in fam:
                d = fam.get(f, {})
                sub = d.get("models") or sizes
                for s in (sub if d.get("models") else [k for k, v in sizes.items() if f in v["families"]]):
                    try:
                        names.update(S.shard_files(f, s))
                    except Exception:
                        pass
            self.assertTrue(names, label)
            for name in names:
                want = old_scan(fam, sizes, name)
                got = S.model_for_file(f"/models/{name}")
                self.assertEqual(got, want, f"{label}: {name}")

    def test_catalogue_swap_changes_the_answer(self):
        path = "/models/custom-QQ99.gguf"
        self.assertIsNone(S.model_for_file(path))  # warms the index
        fam = copy.deepcopy(S.FAMILIES)
        sizes = copy.deepcopy(S.SIZES)
        target = next(f for f, d in fam.items() if d.get("models"))
        fam[target]["models"]["QQ99"] = {"file": "custom-QQ99.gguf", "shards": 1}
        S._apply_catalogue(fam, sizes, dict(S.HF_REVISIONS))
        self.assertEqual(S.model_for_file(path), (target, "QQ99"))

    def test_index_built_during_a_swap_is_not_kept(self):
        # A refresh landing while a lookup builds the index from the old
        # tables must not leave that old index behind: the new catalogue's
        # files would go unrecognised until the next refresh.
        import threading
        path = "/models/custom-QQ99.gguf"
        fam = copy.deepcopy(S.FAMILIES)
        sizes = copy.deepcopy(S.SIZES)
        target = next(f for f, d in fam.items() if d.get("models"))
        fam[target]["models"]["QQ99"] = {"file": "custom-QQ99.gguf", "shards": 1}
        S._apply_catalogue(copy.deepcopy(S.FAMILIES), copy.deepcopy(S.SIZES),
                           dict(S.HF_REVISIONS))  # index empty, old tables
        last = [(f, sz) for f in S.FAMILIES for sz in S.family_sizes(f)][-1]
        real_shards = S.shard_files
        refresh = threading.Thread(
            target=S._apply_catalogue, args=(fam, sizes, dict(S.HF_REVISIONS)))

        def shards_then_refresh(family, size):
            out = real_shards(family, size)
            if (family, size) == last and not refresh.is_alive() and refresh.ident is None:
                # The build has read every old table: the refresh lands now.
                refresh.start()
                refresh.join(0.2)  # blocks on the lock while the build holds it
            return out

        with patch.object(S, "shard_files", side_effect=shards_then_refresh):
            try:
                S.model_for_file(path)
            except RuntimeError:
                pass  # unlocked builds can trip over the swap mid-iteration
        refresh.join(5)
        self.assertFalse(refresh.is_alive())
        self.assertEqual(S.model_for_file(path), (target, "QQ99"))


class NoPathMemoTests(unittest.TestCase):
    """The own-path fallback reads the GGUF's arch: two arch mocks, same
    path, different answers. Guards against a path-keyed memo creeping back
    (#185 review): that would make results depend on test order."""

    def test_arch_dependent_answer_is_not_memoized_by_path(self):
        # A fine-tune name with no family hint: only the GGUF's architecture
        # decides (qwen36 publishes Q8_0). If anything memoized the answer by
        # path, the second call would return the first call's hit.
        path = "/models/Some-Tune-XYZ-Q8_0.gguf"
        with patch("core.engines.strata._gguf_arch", return_value="qwen35moe"):
            hit = S.model_for_file(path)
        with patch("core.engines.strata._gguf_arch", return_value="llama"):
            miss = S.model_for_file(path)
        self.assertIsNotNone(hit)
        self.assertIsNone(miss)


class ModelNameParityTests(unittest.TestCase):
    """os.path stem in model_name_from_path agrees with Path(path).stem on
    every path shape discover_models and the request paths produce (#185)."""

    def test_parity_on_library_shapes(self):
        from core.helpers import model_name_from_path
        from pathlib import Path
        shapes = [
            "/models/foo.gguf", "/models/Foo Bar/Q4.gguf", "/models/a.b.gguf",
            "/models/.hidden", "/models/UPPER.Q8_0.GGUF",
            "/mnt/d/models/inkling/SQ-20.strata", "/models/strata/qwen-iq2_xs",
            "model.gguf", "a/b/c", "plain",
        ]
        for p in shapes:
            # Non-engine paths: the stem branch is what we changed.
            import core.engines as e
            assert e.engine_for_path(p) is None, p
            self.assertEqual(model_name_from_path(p), Path(p).stem.lower(), p)

    def test_trailing_slash_keeps_path_semantics(self):
        from core.helpers import model_name_from_path
        from pathlib import Path
        self.assertEqual(model_name_from_path("/models/Old/"),
                         Path("/models/Old/").stem.lower())


class Benchmark(unittest.TestCase):
    """Not an assertion so much as a recorded measure for the issue thread."""

    def test_engine_for_path_is_cheap_for_files(self):
        import statistics, time
        paths = [f"/models/m-{i}.gguf" for i in range(400)]
        t = []
        for _ in range(12):
            t0 = time.perf_counter()
            for p in paths:
                engines.engine_for_path(p)
            t.append((time.perf_counter() - t0) * 1000)
        ms = statistics.median(t)
        print(f"\n#185: engine_for_path over 400 file paths: {ms:.2f} ms")
        self.assertLess(ms, 5.0, "attribution over 400 entries regressed")


if __name__ == "__main__":
    unittest.main()
