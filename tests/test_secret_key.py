# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.
"""#183: SECRET_KEY fallback must be random per install, not machine-derived.

The old fallback hashed /etc/machine-id (constant inside a container image,
and "llamaman" when the file is absent), so a forged session cookie was the
same secret for every stock Docker install. The fallback is now a random
token generated once and persisted in DATA_DIR/secret_key (0600).
"""
import glob
import os
import tempfile
import unittest
from unittest.mock import patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

from core.secret import SECRET_KEY_FILE, _persist, get_secret_key


class GetSecretKeyTests(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.data = self.dir.name
        # Never depend on the caller's environment: SECRET_KEY exported in
        # a dev shell or CI would short-circuit every file-path test below.
        patcher = patch.dict(os.environ, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("SECRET_KEY", None)

    def test_env_var_wins_and_no_file_is_written(self):
        os.environ["SECRET_KEY"] = "from-env"
        self.assertEqual(get_secret_key(self.data), "from-env")
        self.assertFalse(os.path.exists(os.path.join(self.data, SECRET_KEY_FILE)))

    def test_env_var_whitespace_only_is_treated_as_unset(self):
        os.environ["SECRET_KEY"] = "   "
        self.assertEqual(len(get_secret_key(self.data)), 64)

    def test_env_var_placeholder_is_ignored_for_the_generated_key(self):
        # The old docker-compose example value is public: it must not become
        # the key, and it must not stop the app from starting either.
        os.environ["SECRET_KEY"] = "change-me-to-something-random"
        with self.assertLogs("llamaman", level="ERROR") as logs:
            key = get_secret_key(self.data)
        self.assertNotEqual(key, "change-me-to-something-random")
        self.assertEqual(len(key), 64)
        with open(os.path.join(self.data, SECRET_KEY_FILE)) as f:
            self.assertEqual(f.read(), key)
        self.assertIn("example value", "\n".join(logs.output))

    def test_two_fresh_installs_get_different_keys(self):
        with tempfile.TemporaryDirectory() as other:
            a = get_secret_key(self.data)
            b = get_secret_key(other)
        self.assertNotEqual(a, b)
        self.assertEqual(len(a), 64)  # token_hex(32)

    def test_key_persists_across_restarts(self):
        first = get_secret_key(self.data)
        second = get_secret_key(self.data)
        self.assertEqual(first, second)

    def test_generated_key_never_equals_the_old_derivations(self):
        # Any cookie signed with the old machine-id/"llamaman" key fails to
        # decode after the upgrade, because the two can never coincide.
        import hashlib
        legacy = {hashlib.sha256(seed.encode()).hexdigest()
                  for seed in ("llamaman", "")}
        self.assertNotIn(get_secret_key(self.data), legacy)

    def test_key_file_is_0600(self):
        get_secret_key(self.data)
        mode = os.stat(os.path.join(self.data, SECRET_KEY_FILE)).st_mode & 0o777
        self.assertEqual(mode, 0o600)

    def test_empty_key_file_is_replaced(self):
        # An upgrade from an interrupted first boot could leave an empty
        # file; the loader regenerates instead of booting with "".
        path = os.path.join(self.data, SECRET_KEY_FILE)
        with open(path, "w") as f:
            f.write("")
        key = get_secret_key(self.data)
        self.assertEqual(len(key), 64)
        self.assertEqual(get_secret_key(self.data), key)

    def test_undecodable_key_file_is_replaced(self):
        path = os.path.join(self.data, SECRET_KEY_FILE)
        with open(path, "wb") as f:
            f.write(b"\xff\xfe\xff binary garbage")
        key = get_secret_key(self.data)
        self.assertEqual(len(key), 64)

    def test_unreadable_key_file_exits_loudly(self):
        # Fail closed on a misconfigured file rather than silently rotating.
        path = os.path.join(self.data, SECRET_KEY_FILE)
        os.mkdir(path)  # Docker creates a dir for a missing bind-mount file
        with self.assertRaises(SystemExit) as cm:
            get_secret_key(self.data)
        self.assertEqual(cm.exception.code, 78)

    def test_data_dir_created_if_missing(self):
        nested = os.path.join(self.data, "sub", "dir")
        key = get_secret_key(nested)
        self.assertTrue(key)
        self.assertTrue(os.path.exists(os.path.join(nested, SECRET_KEY_FILE)))

    def test_unwritable_data_dir_still_yields_a_working_key(self):
        # Best-effort persistence: if we can't save it the app still runs,
        # just with a per-boot key (sessions reset on restart).
        with patch("core.secret._persist", side_effect=OSError("read-only")):
            key = get_secret_key(self.data)
        self.assertEqual(len(key), 64)

    def test_persist_is_create_if_absent_and_leaves_no_tmp(self):
        # Two nodes sharing one DATA_DIR generating at the same first boot:
        # the first writer wins and the loser adopts its key.
        first = _persist(self.data, "a" * 64)
        second = _persist(self.data, "b" * 64)
        self.assertEqual(first, "a" * 64)
        self.assertEqual(second, "a" * 64)
        leftovers = glob.glob(os.path.join(self.data, ".secret_key.*"))
        self.assertEqual(leftovers, [])
        self.assertEqual(open(os.path.join(self.data, SECRET_KEY_FILE)).read(),
                         "a" * 64)

    def test_persist_replaces_an_empty_file_the_other_way_round(self):
        _persist(self.data, "")
        won = _persist(self.data, "b" * 64)
        self.assertEqual(won, "b" * 64)


if __name__ == "__main__":
    unittest.main()
