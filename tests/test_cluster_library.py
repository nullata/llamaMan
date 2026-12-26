# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""#150: the cluster-wide model library.

- "Advertise remote node models" lists every reachable node's models, and a
  request for one goes to the node that has it (running there first, then
  asleep, then with a free slot; this node first on a tie).
- "Advertise hosted node tag" names every listed model name@node; a tagged
  request goes only to that node. Untagged names keep working.
- With advertising off, a model only another node has by that exact name is
  refused here instead of launching a local file that merely contains the name."""

import json
import os
import unittest
from unittest.mock import Mock, patch

from flask import Flask

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

import api.cluster as ca
import api.cluster_library as lib
import api.llamaman as llamaman
from core.engines.base import Engine
from core.state import instances, instances_lock

SELF = ca.cl.get_node_id()
CHAT = {"messages": [{"role": "user", "content": "hi"}]}


def _model(path, **extra):
    return {"path": path, "name": os.path.basename(path), "type": "gguf",
            "quant": "Q4_K_M", "size_bytes": 10, **extra}


def _peer(name, models=(), insts=(), url=True, online=True):
    return {"node_id": name, "node_name": name, "online": online,
            "advertise_url": f"http://{name}:5000" if url else "",
            "snapshot": {"system": {"features": ["alias_wake"]}, "instances": list(insts),
                         "models": list(models)}}


def _inst(path, status="healthy", **config):
    return {"id": path, "status": status, "model_path": path, "config": config}


class _Case(unittest.TestCase):

    def setUp(self):
        with instances_lock:
            saved = dict(instances)
            instances.clear()

        def restore():
            with instances_lock:
                instances.clear()
                instances.update(saved)
        self.addCleanup(restore)
        ca._load_cache.clear()
        ca._unreachable_peers.clear()
        self.addCleanup(ca._load_cache.clear)
        self.nodes = []
        self.library = []
        self.settings = {"cluster_advertise_remote_models": True}
        self.forwards = []
        self.storage = Mock()
        self.storage.list_nodes.side_effect = lambda: self.nodes
        self.storage.get_settings.side_effect = lambda: self.settings
        for target, value in (
            ("api.cluster.get_storage", lambda: self.storage),
            ("api.cluster_library.get_storage", lambda: self.storage),
            ("api.llamaman.get_storage", lambda: self.storage),
            ("api.cluster._is_online", lambda n: n.get("online", True)),
            ("api.cluster._inflight_get", lambda _n: 0),
            ("core.cluster.is_cluster_enabled", lambda: True),
            ("core.cluster.cluster_request", self._cluster_request),
            ("core.runtime_settings.max_models", lambda: 2),
            ("api.llamaman._library", lambda: self.library),
            ("api.llamaman._effective_ctx_for_model", lambda *_a: 0),
            ("api.llamaman._gguf_meta_for", lambda *_a: {}),
            ("api.llamaman._details_from_gguf", lambda *_a, **_k: {}),
            ("api.llamaman._openai_can_evict_admin_instances", lambda: False),
            ("core.model_alias.resolve_to_path", Mock(return_value=None)),
            ("core.model_alias.canonical_name", lambda n: n),
            ("core.model_alias.pretty_name_for_path", lambda _p: ""),
            ("core.engines.virtual_model_key", lambda _n: None),
        ):
            p = patch(target, value)
            p.start()
            self.addCleanup(p.stop)

    def _cluster_request(self, node, method, path, **kw):
        if method == "GET":                              # a peer's live group load: none
            return Mock(status_code=200, json=Mock(return_value={}))
        self.forwards.append({"node": node["node_id"], "path": path, "body": json.loads(kw["data"]),
                              "hops": kw["headers"].get("X-Cluster-Dispatch")})
        return Mock(status_code=200, headers={"Content-Type": "application/json"},
                    content=json.dumps({"served_by": node["node_id"]}).encode())

    def client(self):
        app = Flask(__name__)
        app.register_blueprint(llamaman.bp)
        return app.test_client()

    def route(self, name, path="/v1/chat/completions", headers=None):
        body = {"model": name, **CHAT}
        app = Flask(__name__)
        with app.test_request_context(path, method="POST", json=body, headers=headers or {}):
            served, resp = lib.route_model_request(name, body)
        return served, resp, body


class ListingTests(_Case):

    def models(self):
        return [(m["id"], m["owned_by"]) for m in self.client().get("/v1/models").get_json()["data"]]

    def tags(self):
        return [m["name"] for m in self.client().get("/api/tags").get_json()["models"]]

    def test_off_lists_only_this_node(self):
        self.settings = {}
        self.library = [_model("/models/local-a.gguf")]
        self.nodes = [_peer("b", [_model("/models/remote-b.gguf")])]
        self.assertEqual(self.models(), [("local-a", "local")])

    def test_on_lists_every_reachable_node(self):
        self.library = [_model("/models/local-a.gguf")]
        self.nodes = [_peer("b", [_model("/models/remote-b.gguf"),
                                  _model("/models/proj.gguf", is_mmproj=True)]),
                      _peer("gone", [_model("/models/remote-gone.gguf")], online=False),
                      _peer("view", [_model("/models/remote-view.gguf")], url=False)]
        self.assertEqual(self.models(), [("local-a", "local"), ("remote-b", "b")])
        self.assertEqual(self.tags(), ["local-a", "remote-b"])

    def test_the_same_model_on_two_nodes_is_listed_once(self):
        self.library = [_model("/models/same.gguf")]
        self.nodes = [_peer("b", [_model("/models/same.gguf")]), _peer("c", [_model("/models/same.gguf")])]
        self.assertEqual(self.models(), [("same", "local")])

    def test_tags_name_every_model_by_its_node(self):
        self.settings["cluster_advertise_node_tag"] = True
        self.library = [_model("/models/same.gguf")]
        self.nodes = [_peer("b", [_model("/models/same.gguf"), _model("/models/only-b.gguf")])]
        self.assertEqual(self.models(), [(f"same@{SELF}", "local"), ("same@b", "b"), ("only-b@b", "b")])
        self.assertEqual(self.tags(), [f"same@{SELF}", "same@b", "only-b@b"])

    def test_the_tag_needs_remote_models_on(self):
        self.settings = {"cluster_advertise_node_tag": True}
        self.library = [_model("/models/same.gguf")]
        self.assertEqual(self.models(), [("same", "local")])

    def test_a_node_name_with_spaces_makes_a_clean_tag(self):
        self.assertEqual(lib.node_tag(" gpu box@2 "), "gpu-box-2")


class TaggedRoutingTests(_Case):

    def test_a_tag_goes_only_to_that_node(self):
        self.library = [_model("/models/same.gguf")]
        self.nodes = [_peer("b", [_model("/models/same.gguf")])]
        served, resp, body = self.route("same@b")
        self.assertEqual((served, resp.status_code), ("same", 200))
        self.assertEqual(self.forwards, [{"node": "b", "path": "/v1/chat/completions",
                                          "body": {"model": "same", **CHAT}, "hops": "1"}])

    def test_this_nodes_tag_is_served_here(self):
        served, resp, body = self.route(f"same@{SELF}")
        self.assertEqual((served, resp, body["model"]), ("same", None, "same"))
        self.assertEqual(self.forwards, [])

    def test_an_ollama_tag_after_the_node_tag(self):
        self.nodes = [_peer("b", [_model("/models/same.gguf")])]
        served, resp, _ = self.route("same@b:latest", path="/api/chat")
        self.assertEqual((served, resp.status_code, self.forwards[0]["node"]), ("same", 200, "b"))

    def test_an_offline_nodes_tag_is_refused(self):
        self.nodes = [_peer("b", [_model("/models/same.gguf")], online=False)]
        _, resp, _ = self.route("same@b")
        self.assertEqual(resp.status_code, 503)
        self.assertIn("node b is offline", resp.get_json()["error"]["message"])
        self.assertEqual(self.forwards, [])

    def test_a_refusing_node_is_reported(self):
        self.nodes = [_peer("b", [_model("/models/same.gguf")])]
        with patch("core.cluster.cluster_request",
                   side_effect=lambda n, m, p, **k: Mock(status_code=429, headers={}, close=Mock())):
            _, resp, _ = self.route("same@b")
        self.assertEqual(resp.status_code, 503)
        self.assertIn("could not take", resp.get_json()["error"]["message"])

    def test_errors_on_v1_messages_are_anthropic_shaped(self):
        # #201: an Anthropic client gets the cluster's refusals in its shape.
        def refuse(n, m, p, **k):
            return Mock(status_code=429, headers={}, close=Mock())

        def time_out(n, m, p, **k):
            import requests
            raise requests.ReadTimeout("slow")

        for case, online, side_effect, status, kind, text in (
            ("offline", False, None, 503, "overloaded_error", "node b is offline"),
            ("refusing", True, refuse, 503, "overloaded_error", "could not take"),
            ("read timeout", True, time_out, 504, "timeout_error", "did not respond"),
        ):
            with self.subTest(case=case):
                self.nodes = [_peer("b", [_model("/models/same.gguf")], online=online)]
                with patch("core.cluster.cluster_request",
                           side_effect=side_effect or self._cluster_request):
                    _, resp, _ = self.route("same@b", path="/v1/messages")
                self.assertEqual(resp.status_code, status)
                body = resp.get_json()
                self.assertEqual(body["type"], "error")
                self.assertEqual(body["error"]["type"], kind)
                self.assertIn(text, body["error"]["message"])

    def test_errors_elsewhere_keep_their_shape(self):
        self.nodes = [_peer("b", [_model("/models/same.gguf")], online=False)]
        _, resp, _ = self.route("same@b", path="/api/chat")
        self.assertIsInstance(resp.get_json()["error"], str)
        _, resp, _ = self.route("same@b")
        self.assertEqual(set(resp.get_json()), {"error"})

    def test_forward_carries_the_anthropic_headers(self):
        self.nodes = [_peer("b", [_model("/models/same.gguf")])]
        sent = {}

        def capture(n, m, p, **k):
            sent.update(path=p, headers=k["headers"])
            return Mock(status_code=200, headers={"Content-Type": "application/json"}, content=b"{}")

        with patch("core.cluster.cluster_request", side_effect=capture):
            self.route("same@b", path="/v1/messages?beta=true",
                       headers={"x-api-key": "llm-k", "anthropic-version": "2023-06-01",
                                "anthropic-beta": "b1"})
        self.assertEqual(sent["path"], "/v1/messages?beta=true")
        for name, value in (("x-api-key", "llm-k"), ("anthropic-version", "2023-06-01"),
                            ("anthropic-beta", "b1")):
            self.assertEqual(sent["headers"].get(name), value, name)

    def test_an_unknown_tag_is_part_of_the_name(self):
        served, resp, body = self.route("me@home")
        self.assertEqual((served, resp, body["model"]), ("me@home", None, "me@home"))

    def test_a_forwarded_request_is_never_forwarded_again(self):
        self.nodes = [_peer("b", [_model("/models/same.gguf")])]
        served, resp, _ = self.route("only-b", headers={"X-Cluster-Dispatch": "1"})
        self.assertEqual((served, resp), ("only-b", None))
        served, resp, _ = self.route("same@b", headers={"X-Cluster-Dispatch": "1"})
        self.assertEqual((served, resp), ("same", None))
        self.assertEqual(self.forwards, [])


class UntaggedRoutingTests(_Case):

    def test_a_model_only_another_node_has_goes_there(self):
        self.nodes = [_peer("b", [_model("/models/only-b.gguf")])]
        r = self.client().post("/v1/chat/completions", json={"model": "only-b", **CHAT})
        self.assertEqual((r.status_code, r.get_json()), (200, {"served_by": "b"}))
        self.assertEqual(self.forwards[0]["hops"], "1")

    def test_with_advertising_off_it_isnt_launched_from_a_similar_local_file(self):
        self.settings = {}
        self.library = [_model("/models/only-b-but-longer.gguf")]
        self.nodes = [_peer("b", [_model("/models/only-b.gguf")])]
        with patch("api.instances.launch_instance") as launch:
            r = self.client().post("/v1/chat/completions", json={"model": "only-b", **CHAT})
        self.assertEqual(r.status_code, 404)
        self.assertIn("is on node b", r.get_json()["error"]["message"])
        launch.assert_not_called()
        self.assertEqual(self.forwards, [])

    def test_with_advertising_off_a_local_model_is_served_here(self):
        self.settings = {}
        self.library = [_model("/models/same.gguf")]
        self.nodes = [_peer("b", [_model("/models/same.gguf")])]
        self.assertEqual(self.route("same")[:2], ("same", None))

    def test_both_have_it_and_neither_runs_it_this_node_serves(self):
        self.library = [_model("/models/same.gguf")]
        self.nodes = [_peer("b", [_model("/models/same.gguf")])]
        self.assertEqual(self.route("same")[:2], ("same", None))

    def test_both_have_it_and_another_node_runs_it_it_goes_there(self):
        self.library = [_model("/models/same.gguf")]
        self.nodes = [_peer("b", [_model("/models/same.gguf")], [_inst("/models/same.gguf")])]
        _, resp, _ = self.route("same")
        self.assertEqual((resp.status_code, self.forwards[0]["node"]), (200, "b"))

    def test_running_here_beats_running_there(self):
        self.library = [_model("/models/same.gguf")]
        instances["x"] = _inst("/models/same.gguf")
        self.nodes = [_peer("b", [_model("/models/same.gguf")], [_inst("/models/same.gguf")])]
        self.assertEqual(self.route("same")[:2], ("same", None))

    def test_asleep_there_beats_a_full_node_here(self):
        self.library = [_model("/models/same.gguf")]
        instances["x"] = _inst("/models/x.gguf")
        instances["y"] = _inst("/models/y.gguf")
        self.nodes = [_peer("b", [_model("/models/same.gguf")], [_inst("/models/same.gguf", "sleeping")])]
        _, resp, _ = self.route("same")
        self.assertEqual(self.forwards[0]["node"], "b")

    def test_a_node_with_a_free_slot_beats_a_full_one(self):
        self.nodes = [_peer("b", [_model("/models/only.gguf")],
                            [_inst("/models/x.gguf"), _inst("/models/y.gguf")]),
                      _peer("c", [_model("/models/only.gguf")])]
        self.route("only")
        self.assertEqual(self.forwards[0]["node"], "c")

    def test_a_busy_node_falls_through_to_the_next(self):
        self.nodes = [_peer("b", [_model("/models/only.gguf")]), _peer("c", [_model("/models/only.gguf")])]

        def request(node, method, path, **kw):
            if method == "POST" and node["node_id"] == "b":
                return Mock(status_code=429, headers={}, close=Mock())
            return self._cluster_request(node, method, path, **kw)

        with patch("core.cluster.cluster_request", side_effect=request):
            _, resp, _ = self.route("only")
        self.assertEqual((resp.status_code, [f["node"] for f in self.forwards]), (200, ["c"]))

    def test_nobody_can_take_it(self):
        self.nodes = [_peer("b", [_model("/models/only.gguf")])]
        with patch("core.cluster.cluster_request",
                   side_effect=lambda n, m, p, **k: Mock(status_code=200, json=Mock(return_value={}))
                   if m == "GET" else Mock(status_code=429, headers={}, close=Mock())):
            _, resp, _ = self.route("only")
        self.assertEqual(resp.status_code, 503)
        self.assertIn("none could take", resp.get_json()["error"]["message"])

    def test_a_queue_group_keeps_its_own_routing(self):
        self.nodes = [_peer("b", [_model("/models/pool.gguf")],
                            [_inst("/models/pool.gguf", share_queue=True)])]
        with patch("api.cluster.dispatch_inference", return_value=None) as dispatch:
            served, resp, _ = self.route("pool")
        dispatch.assert_called_once_with("pool")
        self.assertEqual((served, resp, self.forwards), ("pool", None, []))

    def test_cluster_off_changes_nothing(self):
        self.nodes = [_peer("b", [_model("/models/only-b.gguf")])]
        with patch("core.cluster.is_cluster_enabled", lambda: False):
            self.assertEqual(self.route("only-b@b")[:2], ("only-b@b", None))


class _Folders(Engine):
    """A third engine, made up here: it runs model folders."""
    name = "folders"
    label = "Folders"

    def __init__(self, ok):
        self.ok = ok

    def availability(self, vendor):
        return self.ok, "" if self.ok else "Folders is off here"


def _folder(path):
    return _model(path, type="hf", quant="", engine_models={"folders": path}, engine_only="folders")


def _with_engines(node, **available):
    """The engines a peer says it has (its heartbeat's /api/engines)."""
    node["snapshot"]["system"]["engines"] = {
        "vendor": "cuda", "engines": [{"name": n, "available": a} for n, a in available.items()]}
    return node


class EngineRoutingTests(_Case):
    """#206 step 6: a model that only some engines run goes only to nodes that
    have one of them, this node included. If none has, it's tried as before
    and the node's own error says why. A GGUF (llama.cpp runs it) and a node
    that doesn't say which engines it has route as before."""

    def setUp(self):
        super().setUp()
        for target, value in (("core.gpu.get_vendor", lambda: "cuda"),):
            p = patch(target, value)
            p.start()
            self.addCleanup(p.stop)

    def engine_here(self, ok):
        p = patch.dict("core.engines.ENGINES", {"folders": _Folders(ok)})
        p.start()
        self.addCleanup(p.stop)

    def test_it_skips_a_node_without_the_engine(self):
        self.engine_here(True)
        self.nodes = [_with_engines(_peer("b", [_folder("/models/fold")]), llamacpp=True, folders=False),
                      _with_engines(_peer("c", [_folder("/models/fold")]), llamacpp=True, folders=True)]
        self.route("fold")
        self.assertEqual([f["node"] for f in self.forwards], ["c"])

    def test_this_node_without_the_engine_sends_it_to_one_that_has_it(self):
        self.engine_here(False)
        self.library = [_folder("/models/fold")]
        self.nodes = [_with_engines(_peer("b", [_folder("/models/fold")]), folders=True)]
        _, resp, _ = self.route("fold")
        self.assertIsNotNone(resp, "served here, where its engine is off")
        self.assertEqual((resp.status_code, self.forwards[0]["node"]), (200, "b"))

    def test_this_node_with_the_engine_serves_it(self):
        self.engine_here(True)
        self.library = [_folder("/models/fold")]
        self.nodes = [_with_engines(_peer("b", [_folder("/models/fold")]), folders=True)]
        self.assertEqual(self.route("fold")[:2], ("fold", None))

    def test_a_strata_file_goes_to_a_node_with_strata(self):
        strata = _model("/models/m.strata", type="strata", engine_only="strata")
        self.nodes = [_with_engines(_peer("b", [strata]), llamacpp=True, strata=False),
                      _with_engines(_peer("c", [dict(strata)]), llamacpp=True, strata=True)]
        self.route("m")
        self.assertEqual([f["node"] for f in self.forwards], ["c"])

    def test_a_gguf_goes_as_before_whatever_engines_a_node_has(self):
        self.nodes = [_with_engines(_peer("b", [_model("/models/g.gguf")]), llamacpp=True, strata=False),
                      _with_engines(_peer("c", [_model("/models/g.gguf")]), llamacpp=True, strata=True)]
        self.route("g")
        self.assertEqual([f["node"] for f in self.forwards], ["b"])

    def test_a_node_that_doesnt_say_its_engines_is_tried_as_before(self):
        self.engine_here(True)
        self.nodes = [_peer("b", [_folder("/models/fold")]),
                      _with_engines(_peer("c", [_folder("/models/fold")]), folders=True)]
        self.route("fold")
        self.assertEqual([f["node"] for f in self.forwards], ["b"])

    def test_with_no_node_that_has_the_engine_it_goes_as_before(self):
        self.engine_here(False)
        self.nodes = [_with_engines(_peer("b", [_folder("/models/fold")]), folders=False),
                      _with_engines(_peer("c", [_folder("/models/fold")]), folders=False)]
        self.route("fold")
        self.assertEqual([f["node"] for f in self.forwards], ["b"])


class SurfaceTests(_Case):

    ROUTES = (
        ("/api/chat", {"model": "only-b", **CHAT}),
        ("/api/generate", {"model": "only-b", "prompt": "hi"}),
        ("/v1/chat/completions", {"model": "only-b", **CHAT}),
        ("/v1/completions", {"model": "only-b", "prompt": "hi"}),
        ("/v1/embeddings", {"model": "only-b", "input": "hi"}),
        ("/v1/rerank", {"model": "only-b", "query": "q", "documents": ["a"]}),
        ("/v1/messages", {"model": "only-b", "max_tokens": 64, **CHAT}),
        ("/v1/messages/count_tokens", {"model": "only-b", **CHAT}),
        ("/api/show", {"model": "only-b"}),
    )

    def test_every_route_forwards_a_remote_model(self):
        self.nodes = [_peer("b", [_model("/models/only-b.gguf")])]
        for path, body in self.ROUTES:
            with self.subTest(path=path):
                self.forwards.clear()
                r = self.client().post(path, json=body)
                self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
                self.assertEqual((self.forwards[0]["node"], self.forwards[0]["path"]), ("b", path))

    def test_every_route_takes_a_tag(self):
        self.nodes = [_peer("b", [_model("/models/only-b.gguf")])]
        for path, body in self.ROUTES:
            with self.subTest(path=path):
                self.forwards.clear()
                r = self.client().post(path, json={**body, "model": "only-b@b"})
                self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
                self.assertEqual(self.forwards[0]["body"]["model"], "only-b")


class SettingsTests(unittest.TestCase):

    def test_saved_as_booleans_and_off_by_default(self):
        from api import settings as S
        self.assertEqual(S._normalize_settings_patch({"cluster_advertise_remote_models": "true",
                                                      "cluster_advertise_node_tag": 0}),
                         {"cluster_advertise_remote_models": True, "cluster_advertise_node_tag": False})
        defaults = S._apply_settings_defaults({})
        self.assertFalse(defaults["cluster_advertise_remote_models"])
        self.assertFalse(defaults["cluster_advertise_node_tag"])


if __name__ == "__main__":
    unittest.main()
