# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""The cluster-wide model library (#150).

With "Advertise remote node models" on, every node lists the downloaded models
of every reachable node in /api/tags and /v1/models, and a request for one of
them goes to the node that has it. That node launches, wakes or evicts under
its own model limit; the node the client is connected to only forwards.

With "Advertise hosted node tag" also on, every listed model (local ones too)
is named `name@node`, and a request carrying a tag goes only to that node.
Untagged names keep working either way.

Shared-queue groups keep their own routing (api.cluster.dispatch_inference);
this only handles names that aren't a group.
"""

import json
import re
import uuid
from datetime import datetime, timezone

from flask import Response, request

from core import cluster as cl
from core.helpers import model_name_from_path, model_names_from_path
from storage import get_storage

SETTING_REMOTE = "cluster_advertise_remote_models"
SETTING_TAG = "cluster_advertise_node_tag"


# ---------------------------------------------------------------------------
# Settings and tags
# ---------------------------------------------------------------------------

def _settings() -> dict:
    try:
        return get_storage().get_settings() or {}
    except Exception:
        return {}


def advertise_remote() -> bool:
    return cl.is_cluster_enabled() and bool(_settings().get(SETTING_REMOTE))


def advertise_tag() -> bool:
    s = _settings()
    return cl.is_cluster_enabled() and bool(s.get(SETTING_REMOTE)) and bool(s.get(SETTING_TAG))


def node_tag(node_name: str) -> str:
    """A node's name as a model-name suffix: no spaces, no '@'."""
    return re.sub(r"[\s@]+", "-", (node_name or "").strip())


def self_tag() -> str:
    return node_tag(cl.get_node_id())


def tagged(name: str, tag: str) -> str:
    return f"{name}@{tag}"


def _nodes() -> list[dict]:
    try:
        return get_storage().list_nodes() or []
    except Exception:
        return []


def routable_peers() -> list[dict]:
    from api.cluster import peer_is_routable
    self_id = cl.get_node_id()
    return [n for n in _nodes() if n.get("node_id") != self_id and peer_is_routable(n)]


def split_node_tag(name: str):
    """(name without the tag, target): target is None for no tag (or one naming
    no node, which is then part of the name), "self", or the peer's node dict.
    An Ollama client may add its own ":latest" after the tag."""
    if "@" not in (name or ""):
        return name, None
    base, _, tag = name.rpartition("@")
    tag = tag.split(":")[0].strip().lower()
    if not base or not tag:
        return name, None
    if tag == self_tag().lower():
        return base, "self"
    self_id = cl.get_node_id()
    for node in _nodes():
        if node.get("node_id") != self_id and node_tag(node.get("node_name") or node.get("node_id")).lower() == tag:
            return base, node
    return name, None


# ---------------------------------------------------------------------------
# Who has a model
# ---------------------------------------------------------------------------

def _req(name: str) -> str:
    return (name or "").split(":")[0].strip().lower()


def _peer_models(node: dict) -> list[dict]:
    from core.helpers import is_later_split_part
    return [m for m in ((node.get("snapshot") or {}).get("models") or [])
            if m.get("path") and not m.get("is_mmproj") and not m.get("is_ple")
            and not m.get("archived") and not is_later_split_part(m["path"])]


def _model_answers_to(m: dict, name: str, alias_path: str) -> bool:
    """`m` (a library entry) by exactly this name: a pretty name set on it, its
    file name, or an engine's served name for it. Never a substring."""
    path = m.get("path") or ""
    if alias_path and path == alias_path:
        return True
    req = _req(name)
    if req in model_names_from_path(path):
        return True
    from core.engines import get_engine
    for engine, model_id in (m.get("engine_models") or {}).items():
        try:
            if req in get_engine(engine).served_model_names(model_id):
                return True
        except Exception:
            continue
    return False


def peer_has_model(node: dict, name: str) -> dict | None:
    from core.model_alias import resolve_to_path
    alias_path = resolve_to_path(name)
    return next((m for m in _peer_models(node) if _model_answers_to(m, name, alias_path)), None)


def local_has_model(name: str) -> dict | None:
    from api.llamaman import _library
    from core.model_alias import resolve_to_path
    alias_path = resolve_to_path(name)
    return next((m for m in _library() if _model_answers_to(m, name, alias_path)), None)


def _is_group_name(name: str) -> bool:
    """A shared-queue group answers to this name somewhere: its routing wins."""
    from api.cluster import _is_group_member, effective_group_key
    from core.state import instances, instances_lock
    req = _req(name)
    with instances_lock:
        local = [dict(i) for i in instances.values()]
    every = local + [i for n in routable_peers() for i in ((n.get("snapshot") or {}).get("instances") or [])]
    return any(_is_group_member(i.get("config"))
               and i.get("status") not in ("stopped", "stopping")
               and effective_group_key(i.get("model_path", ""), i.get("config")) == req
               for i in every)


def _rank(instances_list: list[dict], model_path: str) -> int:
    """0: an instance of it is up or loading; 1: one is asleep (waking takes no
    new slot); 2: room under the model limit; 3: it would have to evict."""
    from core import runtime_settings as rs
    from core.helpers import excluded_from_max_models
    mine = [i for i in instances_list if i.get("model_path") == model_path]
    if any(i.get("status") in ("healthy", "starting") for i in mine):
        return 0
    if any(i.get("status") == "sleeping" for i in mine):
        return 1
    limit = rs.max_models()
    used = sum(1 for i in instances_list
               if i.get("status") not in ("stopped",) and not excluded_from_max_models(i.get("config")))
    return 2 if limit <= 0 or used < limit else 3


def _engines_for(m: dict) -> set[str] | None:
    """The engines that can run a library entry when only some can (#206): the
    one engine a file is for (a .strata file), or the engines that claim a
    folder. None when every node can (a GGUF runs on llama.cpp) or when no
    engine claims the folder."""
    if m.get("engine_only"):
        return {m["engine_only"]}
    if m.get("type") == "hf" and m.get("engine_models"):
        return set(m["engine_models"])
    return None


def _peer_has_engine(node: dict, names: set[str]) -> bool:
    """Whether a peer has one of these engines, as its heartbeat says. A peer
    that doesn't say counts as having it, as before."""
    listed = ((((node.get("snapshot") or {}).get("system") or {}).get("engines") or {})
              .get("engines"))
    if not isinstance(listed, list):
        return True
    return any(isinstance(e, dict) and e.get("name") in names and e.get("available") for e in listed)


def _has_engine_here(names: set[str]) -> bool:
    from core.engines import ENGINES
    from core.gpu import get_vendor
    vendor = get_vendor()
    return any(ENGINES[n].availability(vendor)[0] for n in names if n in ENGINES)


def _able_hosts(local: dict | None, peers: list[tuple[dict, dict]]):
    """This node's entry and the peers, without the nodes that lack the engine
    a model needs. When none has it, all of them, as before: the node then
    says why it can't run it."""
    names = _engines_for(local) if local else None
    able_local = local if not names or _has_engine_here(names) else None
    able_peers = [(n, m) for n, m in peers if not (names := _engines_for(m)) or _peer_has_engine(n, names)]
    if able_local or able_peers:
        return able_local, able_peers
    return local, peers


def _hosts(name: str, local: dict | None, peers: list[tuple[dict, dict]]) -> list:
    """Hosts in the order to try: running first, then asleep, then with a free
    slot, then the rest. This node first on a tie."""
    from core.state import instances, instances_lock
    out = []
    if local:
        with instances_lock:
            mine = [dict(i) for i in instances.values()]
        out.append((_rank(mine, local["path"]), 0, "self"))
    for k, (node, m) in enumerate(peers, start=1):
        insts = (node.get("snapshot") or {}).get("instances") or []
        out.append((_rank(insts, m["path"]), k, node))
    return [h for _, _, h in sorted(out, key=lambda t: (t[0], t[1]))]


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------

def _error(status: int, message: str) -> Response:
    # In the client family's shape: Ollama's a plain string, OpenAI's nested,
    # Anthropic's typed (core/api_errors.py).
    from core.api_errors import error_payload, family_for_path
    payload = error_payload(family_for_path(request.path), message, status)
    return Response(json.dumps(payload), status=status, mimetype="application/json")


def _set_name(body: dict, name: str) -> None:
    for key in ("model", "name"):
        if isinstance(body.get(key), str) and body.get(key):
            body[key] = name


def _forward(node: dict, body: dict):
    from api.cluster import _forward_inference
    path = request.path
    qs = request.query_string.decode()
    if qs:
        path = f"{path}?{qs}"
    if request.mimetype == "multipart/form-data":
        data, content_type = _upload_as_sent(body)
        return _forward_inference(node, path, data, content_type, hops=1)
    return _forward_inference(node, path, json.dumps(body).encode(), "application/json", hops=1)


def _upload_as_sent(body: dict) -> tuple[bytes, str]:
    """A multipart upload (audio) for a peer: byte for byte as the client sent
    it, unless its model name was changed here (a node tag taken off); then
    rebuilt with the new name and the same files. The route cached the raw
    body before reading the form (api/llamaman._audio_body)."""
    if body.get("model") == request.form.get("model"):
        return request.get_data(), request.headers.get("Content-Type", "")
    from urllib3 import encode_multipart_formdata
    fields = [(k, body.get("model") if k == "model" else v) for k, v in request.form.items(multi=True)]
    for key, upload in request.files.items(multi=True):
        upload.stream.seek(0)
        fields.append((key, (upload.filename or key, upload.read(),
                             upload.mimetype or "application/octet-stream")))
    return encode_multipart_formdata(fields)


def _node_label(node: dict) -> str:
    return node.get("node_name") or node.get("node_id") or "?"


def route_model_request(model_name: str, body: dict, groups: bool = True):
    """Where a request for `model_name` is served. Returns (the name to serve
    it under here, a response or None): a response when it was forwarded or
    refused, None to handle it on this node.

    - `name@node` goes only to that node (the tag is taken off first).
    - A shared-queue group routes as before (dispatch_inference).
    - A model this node has by exactly that name is served here, unless another
      node is already running it.
    - A model only other nodes have goes to them with "Advertise remote node
      models" on. With it off, it's refused rather than served by a local file
      that merely contains the name.
    - A model only some engines run (a .strata file, a folder vLLM claims)
      goes only to nodes that have one of them, this node included (#206).
    `groups=False` (/api/show, not inference) leaves group dispatch out."""
    from api.cluster import _request_hops, dispatch_inference, peer_is_routable
    if not cl.is_cluster_enabled() or not isinstance(body, dict):
        return model_name, None
    base, target = split_node_tag(model_name)
    if base != model_name:
        _set_name(body, base)
    if _request_hops() >= 1 or target == "self":
        return base, None

    if isinstance(target, dict):
        label = _node_label(target)
        if not peer_is_routable(target):
            return base, _error(503, f"node {label} is offline or unreachable")
        resp = _forward(target, body)
        if resp is None:
            return base, _error(503, f"node {label} could not take the request for '{base}' (busy or unreachable)")
        return base, resp

    forwarded = dispatch_inference(base) if groups else None
    if forwarded is not None:
        return base, forwarded
    if _is_group_name(base):
        return base, None

    peers = [(n, m) for n in routable_peers() for m in [peer_has_model(n, base)] if m]
    if not peers:
        return base, None
    local = local_has_model(base)
    if not advertise_remote():
        if local:
            return base, None
        names = ", ".join(_node_label(n) for n, _ in peers)
        return base, _error(404, f"model '{base}' is on node {names}; turn on "
                                 f"'Advertise remote node models' to use it from this node")

    for host in _hosts(base, *_able_hosts(local, peers)):
        if host == "self":
            return base, None
        resp = _forward(host, body)
        if resp is not None:
            return base, resp
    names = ", ".join(_node_label(n) for n, _ in peers)
    return base, _error(503, f"model '{base}' is on node {names}, but none could take the request")


# ---------------------------------------------------------------------------
# Listings
# ---------------------------------------------------------------------------

def remote_models() -> list[tuple[dict, dict, str]]:
    """(node, model entry, listed name) for every model on a reachable peer."""
    if not advertise_remote():
        return []
    from core.model_alias import pretty_name_for_path
    with_tag = advertise_tag()
    out = []
    for node in routable_peers():
        tag = node_tag(_node_label(node))
        for m in _peer_models(node):
            name = pretty_name_for_path(m["path"]) or model_name_from_path(m["path"])
            out.append((node, m, tagged(name, tag) if with_tag else name))
    return out


def _epoch_iso() -> str:
    return datetime.fromtimestamp(0, tz=timezone.utc).isoformat()


def ollama_remote_entry(node: dict, m: dict, name: str) -> dict:
    family = name.split("@")[0]
    family = family.split("-")[0] if "-" in family else family
    return {
        "name": name,
        "model": name,
        "modified_at": _epoch_iso(),
        "size": int(m.get("size_bytes") or 0),
        "digest": f"sha256:{uuid.uuid5(uuid.NAMESPACE_URL, (node.get('node_id') or '') + ':' + m['path']).hex}",
        "details": {
            "parent_model": "",
            "format": m.get("type") or "gguf",
            "family": family,
            "families": [family],
            "parameter_size": "",
            "quantization_level": m.get("quant") or "",
        },
    }


def openai_remote_entry(node: dict, m: dict, name: str) -> dict:
    return {"id": name, "object": "model", "created": 0, "owned_by": _node_label(node)}
