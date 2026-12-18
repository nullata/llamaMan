# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Request-path correctness (#178).

- The Ollama path translates the body BEFORE taking a gate slot, and any
  translation error returns without leaking the slot or the in-flight count
  (the old order released nothing on a translator/PDF exception: one bad
  request wedged a max_concurrent=1 instance until stop/restart).
- "options": null and other bad option shapes are client errors, not 500s.
- /v1/embeddings and /v1/rerank respect the instance gate (max_concurrent,
  queue, cluster overflow) and count as in-flight, matching the sidecar in
  proxy/__init__.py - the two entry points used to disagree.
"""

import base64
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

import api.llamaman as llamaman
import proxy
from core.state import instances, instances_lock

# A "PDF" that pypdf rejects: right magic bytes, garbage body.
_BAD_PDF_B64 = base64.b64encode(b"%PDF-1.4\nthis is not a pdf\n%%EOF\n").decode()


def _inst(inst_id="inst-1", **config):
    return {"id": inst_id, "port": 8001, "status": "healthy",
            "_server_host": "llamaman-inst-1", "_server_port": 8080,
            "_internal_port": 8080, "_last_request_at": 0,
            "stats": {}, "config": config}


def _upstream(payload=None):
    resp = Mock(status_code=200)
    resp.json.return_value = payload or {"data": [{"embedding": [0.1]}]}
    return resp


class _Case(unittest.TestCase):

    def setUp(self):
        self.app = Flask(__name__)
        self.app.register_blueprint(llamaman.bp)
        with instances_lock:
            saved = dict(instances)
        self.addCleanup(lambda: (instances.clear(), instances.update(saved)))

        self.records = []

        for target, value in (
            ("api.cluster.dispatch_inference", Mock(return_value=None)),
            ("api.llamaman._openai_can_evict_admin_instances", Mock(return_value=False)),
            ("api.llamaman.record_request", Mock(side_effect=lambda b, **kw: self.records.append(kw.get("endpoint")) or None)),
            ("api.llamaman._touch_instance", Mock()),
            ("api.llamaman.finalize_async", Mock()),
            ("core.runtime_settings.request_timeout", lambda: 0.05),
        ):
            p = patch(target, value)
            p.start()
            self.addCleanup(p.stop)

        self.addCleanup(self._assert_no_inflight_leaks)

    def _assert_no_inflight_leaks(self):
        with proxy._inflight_lock:
            leaked = dict(proxy._inflight)
        self.assertEqual(leaked, {}, f"in-flight leak: {leaked}")

    def _gate(self, inst_id, max_concurrent=1, depth=200):
        proxy.create_gate(inst_id, max_concurrent, depth, model_path=None, share_queue=False)
        self.addCleanup(lambda: proxy.remove_gate(inst_id))

    def _post(self, path, body, inst, upstream=None, ensure=True):
        upstream = upstream if upstream is not None else _upstream()
        with patch.object(llamaman, "_ensure_model_running",
                          return_value=(inst, None)) as ensure_mock, \
             patch.object(llamaman, "request_local_worker", return_value=upstream) as worker:
            r = self.app.test_client().post(path, json=body)
        return r, worker


class OllamaGateLeakTests(_Case):
    """The old order leaked a gate slot on any translation error."""

    def setUp(self):
        super().setUp()
        self.inst = _inst()
        with instances_lock:
            instances["inst-1"] = self.inst

    def test_options_null_is_not_a_500(self):
        self._gate("inst-1")
        r, worker = self._post("/api/chat",
                               {"model": "m", "stream": False,
                                "options": None,
                                "messages": [{"role": "user", "content": "hi"}]},
                               self.inst,
                               upstream=_upstream({"choices": [{"message": {"content": "ok"}}]}))
        self.assertEqual(r.status_code, 200)
        worker.assert_called_once()
        self.assertEqual(proxy.get_gate("inst-1").active, 0)

    def test_non_list_messages_is_not_a_500(self):
        self._gate("inst-1")
        r, worker = self._post("/api/chat",
                               {"model": "m", "stream": False, "messages": "oops"},
                               self.inst,
                               upstream=_upstream({"choices": [{"message": {"content": "ok"}}]}))
        self.assertEqual(r.status_code, 200)
        self.assertEqual(proxy.get_gate("inst-1").active, 0)

    def test_malformed_pdf_returns_400_no_slot_leaked(self):
        # PDFs on the Ollama path ride in images[] and expand inside
        # _translate_to_openai; that path raised a bare PDFError which used
        # to escape as a 500 - after acquiring the slot.
        self._gate("inst-1")
        inst = _inst(pdf_input_enabled=True)
        with instances_lock:
            instances["inst-1"] = inst
        r, worker = self._post("/api/chat",
                               {"model": "m", "stream": False,
                                "messages": [{"role": "user", "content": "read this",
                                              "images": [_BAD_PDF_B64]}]},
                               inst)
        self.assertEqual(r.status_code, 400)
        self.assertIn("PDF", r.get_json()["error"])
        worker.assert_not_called()
        self.assertEqual(proxy.get_gate("inst-1").active, 0)

    def test_translator_crash_releases_slot_and_inflight(self):
        # Whatever still raises inside translation, admission must unwind.
        self._gate("inst-1")
        with patch.object(llamaman, "_translate_to_openai", side_effect=RuntimeError("boom")):
            r, worker = self._post("/api/chat",
                                   {"model": "m", "stream": False,
                                    "messages": [{"role": "user", "content": "hi"}]},
                                   self.inst)
        self.assertIn(r.status_code, (500, 502))
        worker.assert_not_called()
        self.assertEqual(proxy.get_gate("inst-1").active, 0)
        self.assertEqual(self.records, [], "a failed request must not be logged")

    def test_translation_happens_before_admission(self):
        # With the gate full (and only a 0.05s admission timeout, so a gate
        # wait would fail fast as 504), a request with a bad PDF is still
        # rejected on the PDF error (400): proof translation runs before
        # acquire.
        self._gate("inst-1")
        gate = proxy.get_gate("inst-1")
        self.assertTrue(gate.acquire(0))  # occupy the only slot
        inst = _inst(pdf_input_enabled=True)
        with instances_lock:
            instances["inst-1"] = inst
        r, _ = self._post("/api/chat",
                          {"model": "m", "stream": False,
                           "messages": [{"role": "user", "content": "x",
                                         "images": [_BAD_PDF_B64]}]},
                          inst)
        self.assertEqual(r.status_code, 400)
        gate.release()


class EmbeddingsGateTests(_Case):
    """/v1/embeddings and /v1/rerank honour the instance gate (#178)."""

    def setUp(self):
        super().setUp()
        self.inst = _inst(embedding_model=True)
        with instances_lock:
            instances["inst-1"] = self.inst

    def _embed(self, worker_ret=None):
        return self._post("/v1/embeddings",
                          {"model": "m", "input": "hello"},
                          self.inst, upstream=worker_ret)

    def test_full_gate_rejects_without_forwarding(self):
        self._gate("inst-1")
        gate = proxy.get_gate("inst-1")
        self.assertTrue(gate.acquire(0))
        r, worker = self._embed()
        self.assertEqual(r.status_code, 504)
        self.assertIn("message", r.get_json()["error"])
        worker.assert_not_called()
        gate.release()

    def test_request_counts_inflight_until_done(self):
        self._gate("inst-1")
        seen = {}

        def slow_worker(*a, **kw):
            seen["inflight"] = proxy.inflight_count("inst-1")
            seen["active"] = proxy.get_gate("inst-1").active
            return _upstream()

        with patch.object(llamaman, "_ensure_model_running", return_value=(self.inst, None)), \
             patch.object(llamaman, "request_local_worker", side_effect=slow_worker):
            r = self.app.test_client().post("/v1/embeddings", json={"model": "m", "input": "hi"},
                                            buffered=True)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(seen.get("inflight"), 1)
        self.assertEqual(seen.get("active"), 1)
        # After the response: released.
        self.assertEqual(proxy.inflight_count("inst-1"), 0)
        self.assertEqual(proxy.get_gate("inst-1").active, 0)

    def test_upstream_error_still_releases(self):
        self._gate("inst-1")
        with patch.object(llamaman, "_ensure_model_running", return_value=(self.inst, None)), \
             patch.object(llamaman, "request_local_worker", side_effect=ConnectionError("down")):
            r = self.app.test_client().post("/v1/embeddings", json={"model": "m", "input": "hi"})
        self.assertEqual(r.status_code, 502)
        self.assertEqual(proxy.get_gate("inst-1").active, 0)

    def test_no_gate_behaves_as_before(self):
        r, worker = self._embed()
        self.assertEqual(r.status_code, 200)
        worker.assert_called_once()

    def test_rerank_gated_too(self):
        self._gate("inst-1")
        gate = proxy.get_gate("inst-1")
        self.assertTrue(gate.acquire(0))
        inst = _inst()
        with instances_lock:
            instances["inst-1"] = inst
        r, worker = self._post("/v1/rerank", {"model": "m", "query": "q", "documents": ["d"]}, inst)
        self.assertEqual(r.status_code, 504)
        worker.assert_not_called()
        gate.release()


if __name__ == "__main__":
    unittest.main()
