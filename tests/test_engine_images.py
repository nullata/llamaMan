# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""The Docker Images tab lists every engine's images (#206, step 2).

/api/images lists each engine besides the default one that offers images on
this node, with its default image and the images pulled for it; pulling works
for any of them. A fake third engine gets a plain card of its own
(engineImagesCard in static/js/engine_ui.js, run here under Node; skipped
where it isn't installed). Strata keeps its own card (built image, cleanup),
drawn by its own code, and the tab's shared script names no engine.
"""

import json
import os
import re
import shutil
import subprocess
import unittest
from unittest.mock import MagicMock, patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

from flask import Flask

import api.images as images_api
from core.engines import ENGINES
from core.engines.base import Engine
from core.state import instances, instances_lock

JS_DIR = os.path.join(REPO_ROOT, "static", "js")
ENGINE_UI_JS = os.path.join(JS_DIR, "engine_ui.js")
TEMPLATE = os.path.join(REPO_ROOT, "templates", "index.html")
NODE = shutil.which("node")


class DummyEngine(Engine):
    name = "dummy"
    label = "Dummy"
    changed = 0

    def default_image(self) -> str:
        return "dummy:latest"

    def on_image_changed(self) -> None:
        DummyEngine.changed += 1


class OffEngine(DummyEngine):
    name = "off"
    label = "Off"

    def image_support(self) -> tuple[bool, str]:
        return False, "Off is not enabled on this node"


TRACKED = {"images": [
    {"name": "ghcr.io/ggml-org/llama.cpp:server"},
    {"name": "dummy:2", "engine": "dummy", "last_pulled_at": 5},
]}


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


class _Api(unittest.TestCase):

    def setUp(self):
        app = Flask(__name__)
        app.register_blueprint(images_api.bp)
        self.client = app.test_client()
        self.patches = [
            patch.dict(ENGINES, {"dummy": DummyEngine(), "off": OffEngine()}),
            patch("config.STRATA_ENABLED", False),
            patch("api.images._read_docker_images", return_value=json.loads(json.dumps(TRACKED))),
            patch("api.images._get_image_local_info", return_value={"present": True}),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()


class ListTests(_Api):

    def test_a_new_engine_is_listed_with_its_images(self):
        data = self.client.get("/api/images").get_json()
        (dummy,) = [e for e in data["engine_images"] if e["engine"] == "dummy"]
        self.assertEqual(dummy["label"], "Dummy")
        self.assertEqual(dummy["default_image"], "dummy:latest")
        self.assertEqual([p["name"] for p in dummy["pulled"]], ["dummy:2"])
        # Not in the default engine's list.
        self.assertNotIn("dummy:2", [i["name"] for i in data["images"]])

    def test_an_engine_that_offers_no_images_here_is_left_out(self):
        listed = [e["engine"] for e in self.client.get("/api/images").get_json()["engine_images"]]
        self.assertIn("dummy", listed)
        self.assertNotIn("off", listed)


class PullTests(_Api):

    def test_pulling_works_for_any_engine_on_the_node(self):
        with patch("api.images._trigger_pull", return_value=True) as pull:
            r = self.client.post("/api/images/pull", json={"image": "dummy:3", "engine": "dummy"})
        self.assertEqual(r.status_code, 200)
        pull.assert_called_once_with("dummy:3", "dummy")

    def test_an_engine_that_offers_no_images_here_is_refused(self):
        with patch("api.images._trigger_pull", return_value=True) as pull:
            r = self.client.post("/api/images/pull", json={"image": "off:1", "engine": "off"})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.get_json()["error"], "Off is not enabled on this node")
        pull.assert_not_called()

    def test_an_unknown_engine_is_refused(self):
        r = self.client.post("/api/images/pull", json={"image": "x:1", "engine": "nope"})
        self.assertEqual(r.status_code, 400)

    def test_a_finished_pull_tells_the_engine(self):
        DummyEngine.changed = 0
        client = MagicMock()
        client.api.pull.return_value = iter([])
        client.images.get.return_value.attrs = {"RepoDigests": [], "Size": 1}
        with patch("core.helpers.get_docker_client", return_value=client), \
             patch("api.images._update_image_record"):
            images_api._do_pull("dummy:3", "dummy")
        self.assertEqual(DummyEngine.changed, 1)


class InUseTests(_Api):

    def setUp(self):
        super().setUp()
        with instances_lock:
            self._saved = {k: dict(v) for k, v in instances.items()}
            instances.clear()
            instances["i1"] = {"status": "healthy", "port": 8001, "config": {"engine": "dummy"}}

    def tearDown(self):
        with instances_lock:
            instances.clear()
            instances.update(self._saved)
        super().tearDown()

    def test_an_instance_on_an_engines_default_image_keeps_it(self):
        self.assertIn("port 8001", images_api._image_in_use("dummy:latest") or "")


@unittest.skipUnless(NODE, "node is not installed")
class CardTests(unittest.TestCase):

    def _card(self, rec):
        script = (
            "const { engineImagesCard } = require(process.argv[1]);"
            "process.stdout.write(engineImagesCard(JSON.parse(process.argv[2])));"
        )
        out = subprocess.run([NODE, "-e", script, ENGINE_UI_JS, json.dumps(rec)],
                             capture_output=True, text=True, timeout=30)
        if out.returncode != 0:
            raise AssertionError(out.stderr.strip())
        return out.stdout

    def test_an_engine_without_its_own_card_gets_a_plain_one(self):
        html = self._card({"engine": "dummy", "label": "Dummy", "default_image": "dummy:latest", "pulled": []})
        self.assertIn('data-engine-images="dummy"', html)
        self.assertIn(">Dummy</span>", html)
        self.assertIn('class="engine-pulled-list"', html)
        self.assertRegex(html, r'<input[^>]*class="[^"]*engine-pull-name[^"]*"')
        self.assertRegex(html, r'<button[^>]*class="[^"]*engine-pull-btn[^"]*"')

    def test_its_label_is_escaped(self):
        html = self._card({"engine": "x", "label": "<b>X</b>", "pulled": []})
        self.assertNotIn("<b>X</b>", html)
        self.assertIn("&lt;b&gt;X&lt;/b&gt;", html)


class SourceTests(unittest.TestCase):

    def test_the_images_tab_script_names_no_engine(self):
        src = re.sub(r"/\*.*?\*/", "", _read(os.path.join(JS_DIR, "system.js")), flags=re.S)
        code = "\n".join(re.sub(r"(^|\s)//.*$", "", line) for line in src.splitlines())
        found = [line.strip() for line in code.splitlines() if re.search(r"strata|llamacpp", line, re.I)]
        self.assertEqual(found, [])

    def test_strata_draws_its_own_card(self):
        self.assertRegex(_read(os.path.join(JS_DIR, "strata_ui.js")), r"\bimages\s*\(|\bimages:\s*")

    def test_plain_cards_have_a_place_and_no_fixed_engine_picker(self):
        html = _read(TEMPLATE)
        self.assertIn('id="engine-images-cards"', html)
        self.assertNotIn('id="f-image-pull-engine"', html)


if __name__ == "__main__":
    unittest.main()
