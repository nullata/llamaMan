# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Tests for speech-to-text on the llamaman API port (#227, stage C).

POST /v1/audio/transcriptions and /v1/audio/translations take OpenAI's
multipart upload and go through the same pipeline as every other inference
route: model lookup, start and wake, the gate, cluster routing, the request
log. A fake whisper-server answers with responses recorded from the real one
(tests/fixtures/whisper_server.json). Speech models are listed in /v1/models,
kept out of the Ollama API, and refused by the text routes.
"""

import hashlib
import json
import os
import shutil
import struct
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from flask import Flask
from urllib3 import encode_multipart_formdata
from werkzeug.serving import make_server
from werkzeug.wrappers import Request as WRequest, Response as WResponse

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODELS_DIR", os.path.join(REPO_ROOT, "test-models"))
os.environ.setdefault("DATA_DIR", os.path.join(REPO_ROOT, "test-data"))
os.environ.setdefault("LOGS_DIR", os.path.join(REPO_ROOT, "test-logs"))
os.environ.setdefault("LLAMAMAN_NODE_NAME", "test-node")

import api.llamaman as llamaman
import proxy
from core.state import instances, instances_lock
from tests.test_cluster_library import _Case as _ClusterCase, _peer, _with_engines

with open(os.path.join(REPO_ROOT, "tests", "fixtures", "whisper_server.json"), encoding="utf-8") as _f:
    RECORDED = json.load(_f)

INST = "inst-w"
WHISPER_PATH = "/models/ggml-base--ggerganov--whisper.cpp/ggml-base.bin"
WHISPER = {"name": "ggml-base", "path": WHISPER_PATH, "type": "ggml", "quant": "",
           "size_bytes": 147951465, "kind": "speech-to-text", "engine_only": "whisper",
           "engine_models": {"whisper": WHISPER_PATH}}
GGUF = {"name": "chat-model", "path": "/models/chat-model.gguf", "type": "gguf",
        "quant": "Q4_K_M", "size_bytes": 10}
AUDIO = b"RIFF\x24\x00\x00\x00WAVEfmt " + bytes(range(256)) * 8
TRANSCRIPT = json.loads(RECORDED["json"]["body"])["text"]
# The real lookup, for the tests that go through it (_Audio patches it out).
REAL_ENSURE = llamaman._ensure_model_running


BIG_AUDIO = AUDIO + bytes(600 * 1024)  # over Werkzeug's 500 KB in-memory limit


class _NoTempFiles:
    """Records each temp file Werkzeug's form parser makes on this thread
    (it writes a file part over 500 KB to one, on disk). The fake
    whisper-server parses in its own thread and isn't counted."""

    def __enter__(self):
        import tempfile as tf
        import werkzeug.formparser as fp
        me, self.made = threading.get_ident(), []

        def spy(real):
            def make(*a, **kw):
                if threading.get_ident() == me:
                    self.made.append(real.__name__)
                return real(*a, **kw)
            return make
        self.patch = patch.object(fp, "SpooledTemporaryFile", spy(tf.SpooledTemporaryFile))
        self.patch.start()
        return self

    def __exit__(self, *exc):
        self.patch.stop()


def _multipart(fields: dict, audio: bytes | None = AUDIO, filename="jfk.wav"):
    parts = list(fields.items())
    if audio is not None:
        parts.append(("file", (filename, audio, "audio/wav")))
    return encode_multipart_formdata(parts)


class FakeWhisper:
    """whisper-server as the spike recorded it, on its OpenAI inference path."""

    def __init__(self):
        self.requests = []
        self.server = make_server("127.0.0.1", 0, self.app, threaded=True)
        self.port = self.server.server_port
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02},
                         daemon=True).start()

    def app(self, environ, start_response):
        req = WRequest(environ)
        f = req.files.get("file")
        seen = {"path": req.path, "form": req.form.to_dict(),
                "file": (f.filename, f.read()) if f else None}
        self.requests.append(seen)
        if req.path != "/v1/audio/transcriptions":
            rec = {"status": 404, "content_type": "text/plain", "body": f"File Not Found ({req.path})"}
        elif f is None:
            rec = RECORDED["no_file"]
        elif seen["file"][1].startswith(b"NOT AUDIO"):
            rec = RECORDED["not_audio"]
        elif seen["form"].get("translate") == "true":
            rec = RECORDED["translate"]
        else:
            rec = RECORDED[seen["form"].get("response_format") or "json"]
        resp = WResponse(rec["body"], status=rec["status"], content_type=rec["content_type"])
        return resp(environ, start_response)

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class FakeHandle:
    def __init__(self, body, endpoint):
        self.body, self.endpoint = body, endpoint
        self.response = None
        self.error = None

    def mark_first_token(self):
        pass

    def set_metrics(self, **kw):
        pass

    def set_response(self, text="", usage=None, status_code=None):
        self.response = {"text": text, "status": status_code}

    def set_error(self, status, message):
        self.error = (status, message)

    def finalize(self, streamed=False):
        pass


class _Audio(unittest.TestCase):

    def setUp(self):
        self.whisper = FakeWhisper()
        self.addCleanup(self.whisper.close)
        self.inst = {"id": INST, "port": 8100, "status": "healthy",
                     "_server_host": "127.0.0.1", "_server_port": self.whisper.port,
                     "_internal_port": 8080, "_last_request_at": 0, "started_at": 0,
                     "model_path": WHISPER_PATH, "stats": {}, "config": {"engine": "whisper"}}
        with instances_lock:
            saved = dict(instances)
            instances[INST] = self.inst
        self.addCleanup(lambda: (instances.clear(), instances.update(saved)))
        self.handles = []

        def _record(body, **kw):
            h = FakeHandle(body, kw.get("endpoint"))
            self.handles.append(h)
            return h

        self.ensure = Mock(side_effect=lambda *a, **kw: (self.inst, None))
        self.ready = Mock(return_value=True)
        for target, value in (
            ("api.cluster.dispatch_inference", Mock(return_value=None)),
            ("core.cluster.is_cluster_enabled", lambda: False),
            ("api.llamaman._openai_can_evict_admin_instances", Mock(return_value=False)),
            ("api.llamaman._ensure_model_running", self.ensure),
            ("api.llamaman._wait_for_model_ready", self.ready),
            ("api.llamaman._library", lambda: [WHISPER, GGUF]),
            ("api.llamaman.record_request", Mock(side_effect=_record)),
            ("api.llamaman.finalize_async", Mock(side_effect=lambda h, streamed=False: h.finalize())),
            ("core.model_alias.resolve_to_path", Mock(return_value=None)),
            ("proxy.drain_gate", Mock()),
        ):
            p = patch(target, value)
            p.start()
            self.addCleanup(p.stop)
        proxy.create_gate(INST, 1, 10, model_path=None, share_queue=False)
        self.addCleanup(lambda: proxy.remove_gate(INST))
        self.addCleanup(self._no_inflight_leaks)
        self.app = Flask(__name__)
        self.app.register_blueprint(llamaman.bp)

    def _no_inflight_leaks(self):
        with proxy._inflight_lock:
            self.assertEqual(dict(proxy._inflight), {}, "a gate slot was not given back")

    def post(self, path="/v1/audio/transcriptions", fields=None, audio=AUDIO, filename="jfk.wav"):
        body, ctype = _multipart({"model": "ggml-base", **(fields or {})}, audio, filename)
        return self.app.test_client().post(path, data=body, content_type=ctype)

    def upstream(self):
        self.assertEqual(len(self.whisper.requests), 1, "whisper-server got no request")
        return self.whisper.requests[0]

    def error_message(self, r):
        return r.get_json()["error"]["message"]


class TranscriptionTests(_Audio):

    def test_it_transcribes_by_model_name(self):
        r = self.post()
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        self.assertEqual(r.get_json(), json.loads(RECORDED["json"]["body"]))
        self.assertEqual(self.ensure.call_args.args[0], "ggml-base")
        up = self.upstream()
        self.assertEqual(up["path"], "/v1/audio/transcriptions")
        self.assertEqual(up["file"], ("jfk.wav", AUDIO))
        self.assertNotEqual(up["form"].get("translate"), "true")

    def test_each_response_format_comes_back_as_whisper_wrote_it(self):
        types = {"json": "application/json", "verbose_json": "application/json",
                 "text": "text/plain", "srt": "application/x-subrip", "vtt": "text/vtt"}
        for fmt, ctype in types.items():
            with self.subTest(fmt=fmt):
                self.whisper.requests.clear()
                r = self.post(fields={"response_format": fmt})
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.mimetype, ctype)
                self.assertEqual(r.get_data(as_text=True), RECORDED[fmt]["body"])

    def test_each_answer_counts_as_a_request_on_the_instance(self):
        # The dashboard's request count, as for text models.
        self.post()
        self.post(fields={"response_format": "srt"})
        self.assertEqual(self.inst["stats"].get("total_requests"), 2)

    def test_a_request_refused_before_the_engine_is_not_counted(self):
        self.post(fields={"response_format": "mp3"})
        self.assertNotIn("total_requests", self.inst["stats"])

    def test_language_prompt_and_temperature_are_passed_on(self):
        self.post(fields={"language": "de", "prompt": "Namen: Jörg", "temperature": "0.2"})
        form = self.upstream()["form"]
        self.assertEqual((form["language"], form["prompt"], form["temperature"]), ("de", "Namen: Jörg", "0.2"))

    def test_an_unknown_response_format_is_refused(self):
        r = self.post(fields={"response_format": "docx"})
        self.assertEqual(r.status_code, 400)
        self.assertIn("response_format", self.error_message(r))
        self.assertEqual(self.whisper.requests, [])

    def test_a_request_without_a_file_is_refused_before_any_model_work(self):
        r = self.post(audio=None)
        self.assertEqual(r.status_code, 400)
        self.assertIn("file", self.error_message(r))
        self.ensure.assert_not_called()

    def test_a_file_whisper_cant_read_is_the_clients_error(self):
        r = self.post(audio=b"NOT AUDIO at all")
        self.assertEqual(r.status_code, 400)
        self.assertIn("FFmpeg conversion failed", self.error_message(r))

    def test_an_upload_over_the_limit_is_refused(self):
        with patch("core.runtime_settings.audio_upload_max_mb", return_value=1):
            r = self.post(audio=b"\0" * (1024 * 1024 + 1))
        self.assertEqual(r.status_code, 413)
        self.assertIn("1 MB", self.error_message(r))
        self.ensure.assert_not_called()
        self.assertEqual(self.whisper.requests, [])

    def post_chunked(self, audio):
        """An upload sent with no length (chunked), as a WSGI server that
        reads chunked bodies passes it on."""
        body, ctype = _multipart({"model": "ggml-base"}, audio)
        return self.app.test_client().post(
            "/v1/audio/transcriptions", data=body, content_type=ctype,
            headers={"Transfer-Encoding": "chunked"},
            environ_overrides={"wsgi.input_terminated": True})

    def test_an_upload_with_no_length_over_the_limit_is_refused(self):
        with patch("core.runtime_settings.audio_upload_max_mb", return_value=1):
            r = self.post_chunked(b"\0" * (1024 * 1024 + 1))
        self.assertEqual(r.status_code, 413, r.get_data(as_text=True))
        self.assertIn("1 MB", self.error_message(r))
        self.ensure.assert_not_called()
        self.assertEqual(self.whisper.requests, [])

    def test_an_upload_with_no_length_under_the_limit_is_transcribed(self):
        with patch("core.runtime_settings.audio_upload_max_mb", return_value=1):
            r = self.post_chunked(AUDIO)
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        self.assertEqual(self.upstream()["file"], ("jfk.wav", AUDIO))

    def test_the_default_limit_is_25_mb(self):
        from core import runtime_settings as rs
        self.assertEqual(rs.audio_upload_max_mb(), 25)

    def test_a_model_still_loading_is_waited_for(self):
        self.inst["status"] = "starting"
        r = self.post()
        self.assertEqual(r.status_code, 200)
        self.ready.assert_called_once()


class OffDiskTests(_Audio):
    """A recording never goes to disk on its way through llamaMan (#227)."""

    def test_an_upload_is_read_in_memory(self):
        with _NoTempFiles() as spy:
            r = self.post(audio=BIG_AUDIO)
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        self.assertEqual(self.upstream()["file"], ("jfk.wav", BIG_AUDIO))
        self.assertEqual(spy.made, [])


class TranslationTests(_Audio):

    def test_a_translation_asks_whisper_to_translate(self):
        r = self.post("/v1/audio/translations")
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        self.assertEqual(r.get_json(), json.loads(RECORDED["translate"]["body"]))
        up = self.upstream()
        self.assertEqual(up["path"], "/v1/audio/transcriptions")
        self.assertEqual(up["form"].get("translate"), "true")

    def test_a_transcription_never_translates(self):
        self.post(fields={"translate": "true"})
        self.assertNotEqual(self.upstream()["form"].get("translate"), "true")


class LogTests(_Audio):

    def test_the_log_keeps_the_transcript_and_the_files_name_and_size(self):
        self.post(fields={"language": "en"})
        (h,) = self.handles
        self.assertEqual(h.endpoint, "openai_transcription")
        self.assertEqual(h.body["file"], {"name": "jfk.wav", "size": len(AUDIO),
                                          "sha256": hashlib.sha256(AUDIO).hexdigest()})
        self.assertEqual(h.body["language"], "en")
        self.assertEqual(h.response["text"], TRANSCRIPT)

    def test_the_log_never_holds_the_audio(self):
        self.post()
        (h,) = self.handles
        logged = json.dumps(h.body, default=repr)
        self.assertNotIn("RIFF", logged)
        self.assertLess(len(logged), 300)

    def test_a_subtitle_answer_is_logged_as_its_text(self):
        self.post(fields={"response_format": "srt"})
        self.assertEqual(self.handles[0].response["text"], RECORDED["srt"]["body"])

    def test_a_translation_is_logged_as_one(self):
        self.post("/v1/audio/translations")
        self.assertEqual(self.handles[0].endpoint, "openai_translation")

    def test_each_recording_is_its_own_conversation(self):
        from core.request_log import conversation_id
        self.post(audio=AUDIO)
        self.post(audio=AUDIO + b"more")
        self.post(audio=AUDIO, filename="again.wav")
        first, other, again = (conversation_id(h.body) for h in self.handles)
        self.assertNotEqual(first, other)
        self.assertEqual(first, again, "the same audio sent again is the same conversation")

    def test_an_audio_conversation_is_titled_by_its_file(self):
        from storage.json_backend import JsonBackend
        from storage.mariadb_backend import MariaDBBackend
        self.post()
        request_body = json.dumps(self.handles[0].body)
        self.assertEqual(MariaDBBackend._extract_title(request_body), "jfk.wav")
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        backend = JsonBackend(*(os.path.join(tmp, n) for n in ("s", "p", "u", "set", "k")),
                              recordings_dir=os.path.join(tmp, "rec"))
        backend.append_request_log({"conversation_id": "c" * 32, "created_at": "2026-12-27T00:00:00Z",
                                    "request_body": request_body, "endpoint": "openai_transcription"},
                                   "per_request")
        (conv,) = backend.list_conversations()
        self.assertEqual(conv["title"], "jfk.wav")


class KindTests(_Audio):

    def chat(self, path, model):
        body = {"model": model, "messages": [{"role": "user", "content": "hi"}], "stream": False}
        if path == "/api/generate":
            body = {"model": model, "prompt": "hi", "stream": False}
        return self.app.test_client().post(path, json=body)

    def test_the_text_routes_refuse_a_speech_model(self):
        for path in ("/v1/chat/completions", "/v1/completions", "/v1/embeddings",
                     "/v1/messages", "/api/chat", "/api/generate"):
            with self.subTest(path=path):
                r = self.chat(path, "ggml-base")
                self.assertEqual(r.status_code, 422, r.get_data(as_text=True))
                self.assertIn("speech-to-text", r.get_data(as_text=True))
        self.ensure.assert_not_called()

    def test_transcription_refuses_a_text_model(self):
        body, ctype = _multipart({"model": "chat-model"})
        r = self.app.test_client().post("/v1/audio/transcriptions", data=body, content_type=ctype)
        self.assertEqual(r.status_code, 422)
        self.assertIn("not a speech-to-text model", self.error_message(r))
        self.ensure.assert_not_called()

    def test_a_whisper_file_without_a_preset_starts_on_whisper(self):
        from core.engines import get_engine
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        path = os.path.join(tmp, "ggml-base.bin")
        with open(path, "wb") as f:
            f.write(struct.pack("<I11i", 0x67676D6C, 51865, 1500, 512, 8, 6, 448, 512, 8, 6, 80, 1))
        self.assertEqual(get_engine({}, path).name, "whisper")
        self.assertEqual(get_engine(None, path).name, "whisper")

    def test_its_api_name_has_no_file_extension(self):
        from core.helpers import model_name_from_path
        self.assertEqual(model_name_from_path(WHISPER_PATH), "ggml-base")


class FileNameTests(_Audio):
    """A model also answers to its file name with the extension: as people
    type it, and as a node on 2.6.1.8 lists another node's whisper.cpp model
    (ggml-base.bin), which this node used to answer 503 "not found"."""

    def test_it_transcribes_by_its_name_or_its_file_name(self):
        for name in ("ggml-base", "ggml-base.bin", "GGML-Base.BIN"):
            with self.subTest(name=name), patch("api.llamaman._ensure_model_running", REAL_ENSURE):
                self.whisper.requests.clear()
                r = self.post(fields={"model": name})
                self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
                self.assertEqual(len(self.whisper.requests), 1)

    def test_a_text_model_is_found_by_its_file_name_too(self):
        self.assertEqual(llamaman._find_model_by_name("chat-model.gguf")["path"], GGUF["path"])

    def test_found_by_its_file_name_it_is_named_exactly(self):
        # Not by the substring rule, which gives way to a cluster group.
        self.assertTrue(llamaman._names_file_exactly(WHISPER, "ggml-base.bin"))


class ListingTests(_ClusterCase):

    def setUp(self):
        super().setUp()
        self.library = [dict(GGUF), dict(WHISPER)]
        for target, value in (("api.llamaman._instance_container_alive", lambda _i: True),
                              ("api.llamaman._probe_server_ready", lambda *_a: True),
                              ("api.llamaman._llamaman_ps_entry",
                               lambda path, **_k: {"name": os.path.basename(path)})):
            p = patch(target, value)
            p.start()
            self.addCleanup(p.stop)

    def test_v1_models_lists_speech_models(self):
        ids = [m["id"] for m in self.client().get("/v1/models").get_json()["data"]]
        self.assertIn("ggml-base", ids)
        self.assertIn("chat-model", ids)

    def test_ollama_tags_leave_speech_models_out(self):
        self.nodes = [_peer("b", [dict(WHISPER, path="/models/b/ggml-small.bin", name="ggml-small")])]
        names = [m["name"] for m in self.client().get("/api/tags").get_json()["models"]]
        self.assertIn("chat-model", names)
        self.assertFalse([n for n in names if n.startswith("ggml-")], names)

    def test_ollama_ps_leaves_whisper_instances_out(self):
        with instances_lock:
            instances["a"] = {"id": "a", "status": "healthy", "model_path": GGUF["path"],
                              "port": 1, "config": {}, "container_id": "c1"}
            instances["w"] = {"id": "w", "status": "healthy", "model_path": WHISPER_PATH,
                              "port": 2, "config": {"engine": "whisper"}, "container_id": "c2"}
        names = [m["name"] for m in self.client().get("/api/ps").get_json()["models"]]
        self.assertEqual(names, ["chat-model.gguf"])

    def test_ollama_show_refuses_a_speech_model(self):
        r = self.client().post("/api/show", json={"model": "ggml-base"})
        self.assertEqual(r.status_code, 422)
        self.assertIn("speech-to-text", r.get_json()["error"])


class ClusterTests(_ClusterCase):
    """An upload for a model on another node goes there as the client sent it."""

    def setUp(self):
        super().setUp()
        self.sent = []
        for target, value in (("core.gpu.get_vendor", lambda: "cuda"),):
            p = patch(target, value)
            p.start()
            self.addCleanup(p.stop)
        self.nodes = [_with_engines(_peer("b", [dict(WHISPER)]), llamacpp=True, whisper=True)]

    def _cluster_request(self, node, method, path, **kw):
        if method == "GET":
            return Mock(status_code=200, json=Mock(return_value={}))
        self.sent.append({"node": node["node_id"], "path": path, "data": kw["data"],
                          "content_type": kw["headers"].get("Content-Type")})
        return Mock(status_code=200, headers={"Content-Type": "application/json"},
                    content=json.dumps({"text": "from b"}).encode())

    def test_a_peers_model_gets_the_upload_byte_for_byte(self):
        body, ctype = _multipart({"model": "ggml-base", "language": "en"})
        r = self.client().post("/v1/audio/transcriptions", data=body, content_type=ctype)
        self.assertEqual(r.get_json(), {"text": "from b"})
        (sent,) = self.sent
        self.assertEqual((sent["node"], sent["path"]), ("b", "/v1/audio/transcriptions"))
        self.assertEqual(sent["data"], body)
        self.assertEqual(sent["content_type"], ctype)

    def test_a_peers_model_is_found_by_its_file_name(self):
        # How a node on 2.6.1.8 lists it, tagged or not.
        for name in ("ggml-base.bin", "ggml-base.bin@b"):
            with self.subTest(name=name):
                self.sent.clear()
                body, ctype = _multipart({"model": name})
                r = self.client().post("/v1/audio/transcriptions", data=body, content_type=ctype)
                self.assertEqual(r.get_json(), {"text": "from b"}, r.get_data(as_text=True))
                self.assertEqual([s["node"] for s in self.sent], ["b"])

    def test_an_upload_for_another_node_is_read_in_memory(self):
        # Rebuilt there when its node tag comes off, from the parsed form.
        for name in ("ggml-base", "ggml-base@b"):
            with self.subTest(name=name), _NoTempFiles() as spy:
                self.sent.clear()
                body, ctype = _multipart({"model": name}, BIG_AUDIO)
                self.client().post("/v1/audio/transcriptions", data=body, content_type=ctype)
                (sent,) = self.sent
                self.assertIn(BIG_AUDIO, sent["data"])
                self.assertEqual(spy.made, [])

    def test_a_node_tag_is_taken_off_and_the_file_kept(self):
        body, ctype = _multipart({"model": "ggml-base@b"})
        self.client().post("/v1/audio/transcriptions", data=body, content_type=ctype)
        (sent,) = self.sent
        req = WRequest.from_values(input_stream=__import__("io").BytesIO(sent["data"]),
                                   content_length=len(sent["data"]), content_type=sent["content_type"],
                                   method="POST")
        self.assertEqual(req.form["model"], "ggml-base")
        self.assertEqual(req.files["file"].read(), AUDIO)
        self.assertEqual(req.files["file"].filename, "jfk.wav")


if __name__ == "__main__":
    unittest.main()
