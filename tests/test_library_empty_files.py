# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""An empty .gguf is not a model, and the library doesn't list it.

The case it was written for: a build Strata prepares in its own folder
(MODELS_DIR/strata/<tag>/) has the shards it runs from mounted into that
folder, one file at a time. Docker leaves an empty file on the host at each
of those mount points, under the shard's own name, so the library listed the
model twice: once for the real file and once for the empty one, under the
same name in /api/tags and /v1/models.
"""

import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

from flask import Flask

import api.llamaman as llamaman
from api.models import discover_models
from test_ple_pairing import write_gguf

SHARDS = ("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
          "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")


class _Library(unittest.TestCase):

    def setUp(self):
        self.base = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.base, True)
        self.real = os.path.join(self.base, "Qwen4-35B-A3B--unsloth--Qwen4-35B-A3B-GGUF", "UD-Q4_K_XL")
        self.work = os.path.join(self.base, "strata", "qwen4-35b-a3b-ud-q4_k_xl")
        for name in SHARDS:
            write_gguf(os.path.join(self.real, name), tensors=("token_embd.weight",))
        os.makedirs(self.work)
        for name in SHARDS:     # the mount points Docker leaves behind
            open(os.path.join(self.work, name), "wb").close()


class Discovery(_Library):

    def test_an_empty_gguf_is_not_listed(self):
        paths = sorted(m["path"] for m in discover_models(self.base))
        self.assertEqual(paths, [os.path.join(self.real, n) for n in SHARDS])

    def test_a_small_gguf_is_still_listed(self):
        tiny = os.path.join(self.base, "tiny.gguf")
        with open(tiny, "wb") as f:
            f.write(b"GGUF")
        self.assertIn(tiny, [m["path"] for m in discover_models(self.base)])


class ModelApi(_Library):

    def setUp(self):
        super().setUp()
        for target, value in (
            ("api.llamaman.MODELS_DIR", self.base),
            ("api.llamaman._gguf_meta_for", lambda *_a: {}),
            ("api.llamaman._effective_ctx_for_model", lambda *_a: 0),
            ("api.llamaman._remote_library_entries", lambda taken, builder: []),
            ("api.llamaman._cluster_group_entries", lambda taken, builder: []),
            ("api.cluster_library.advertise_tag", lambda: False),
            ("core.model_alias.pretty_name_for_path", lambda _p: ""),
        ):
            p = patch(target, value)
            p.start()
            self.addCleanup(p.stop)
        app = Flask(__name__)
        app.register_blueprint(llamaman.bp)
        self.client = app.test_client()

    def test_v1_models_lists_the_model_once(self):
        ids = [m["id"] for m in self.client.get("/v1/models").get_json()["data"]]
        self.assertEqual(ids, ["qwen4-35b-a3b-ud-q4_k_xl-00001-of-00002"])


if __name__ == "__main__":
    unittest.main()
