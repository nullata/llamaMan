# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Inference engine registry.

An instance's engine is `config["engine"]`; a missing or empty value means
llama.cpp, so every instance, preset and container label written before
engines existed keeps meaning exactly what it did. llama.cpp configs are
deliberately NOT stamped with "engine": "llamacpp" - the key would land in the
container's llamaman.config label and change the llama.cpp container spec.
"""

import os

from core.engines.base import Engine
from core.engines.llamacpp import LlamaCppEngine
from core.engines.strata import StrataEngine
from core.engines.whisper import WhisperEngine

DEFAULT_ENGINE = "llamacpp"

ENGINES: dict[str, Engine] = {
    LlamaCppEngine.name: LlamaCppEngine(),
    StrataEngine.name: StrataEngine(),
    WhisperEngine.name: WhisperEngine(),
}


def engine_for_path(model_path: str | None) -> str | None:
    """The engine whose virtual model this path is, or None for a file."""
    if not model_path:
        return None
    for name, eng in ENGINES.items():
        if eng.owns_model_path(model_path):
            return name
    return None


def engine_name(config: dict | None, model_path: str | None = None) -> str:
    """The engine an instance config (or preset) runs on: the recorded one,
    else the engine owning the model path's virtual model, else the one engine
    that reads the file (a whisper.cpp model started by a request with no
    preset), else llama.cpp."""
    name = ((config or {}).get("engine") or "").strip().lower()
    if name in ENGINES:
        return name
    return engine_for_path(model_path) or file_only_engine(model_path) or DEFAULT_ENGINE


def unknown_engine_error(config_or_name: dict | str | None) -> str | None:
    """The refusal for a saved config (or preset, or engine name) naming an
    engine this node doesn't have, else None. Presets are shared through the
    database, so a newer node can save one for an engine this version lacks;
    starting it must fail, not run it on llama.cpp (#206). Missing or empty
    means llama.cpp, as everywhere."""
    raw = config_or_name.get("engine") if isinstance(config_or_name, dict) else config_or_name
    if not isinstance(raw, str) or not raw.strip() or raw.strip().lower() in ENGINES:
        return None
    return f"unknown engine '{raw.strip()}' (this node's version is too old)"


def get_engine(config_or_name: dict | str | None = None, model_path: str | None = None) -> Engine:
    if isinstance(config_or_name, str):
        return ENGINES.get(config_or_name.strip().lower(), ENGINES[DEFAULT_ENGINE])
    return ENGINES[engine_name(config_or_name, model_path)]


def describe_engines(vendor: str | None) -> list[dict]:
    return [e.describe(vendor) for e in ENGINES.values()]


def page_engines() -> list[dict]:
    """Every engine this version has, as the page shows it (labels, badges,
    form fields), sent with the page so nothing waits on a request. Whether
    an engine is available on a node still comes from /api/engines."""
    return [e.static_description() for e in ENGINES.values()]


def available_virtual_models(vendor: str | None) -> list[dict]:
    """Virtual model entries of every engine this node can launch."""
    out = []
    for eng in ENGINES.values():
        if eng.capabilities.get("virtual_models") and eng.availability(vendor)[0]:
            out.extend(eng.virtual_models())
    return out


def virtual_model_key(name: str) -> str | None:
    """The lowercase model id (what cluster groups are keyed by, see
    core.helpers.model_name_from_path) of the virtual model a request's
    `model` names by one of its engine's served names - e.g. Strata's
    "qwen3.8-flash-next-iq3_s" -> "strata/qwen-iq3_s". None when `name`
    isn't one. Uses the static catalogue, not this node's availability: the
    model may only run on a peer."""
    req = (name or "").split(":")[0].strip().lower()
    if not req:
        return None
    for eng in ENGINES.values():
        if not eng.capabilities.get("virtual_models"):
            continue
        for m in eng.virtual_models():
            if req in eng.served_model_names(m["path"]):
                return eng.display_name(m["path"]).lower()
    return None


def upstream_body(body, inst: dict | None):
    """`body` as it is forwarded to `inst`'s server: with the model name that
    server requires when its engine requires one (Strata), else unchanged.
    The client's name stays on everything llamaman records and returns."""
    if not isinstance(body, dict) or not inst:
        return body
    name = get_engine(inst.get("config"), inst.get("model_path")).upstream_model_name(
        inst.get("model_path"))
    if not name or body.get("model") == name:
        return body
    return {**body, "model": name}


def file_engine_models(path: str) -> dict:
    """{engine name: model id} for every non-default engine that can run this
    local file - tagged onto library entries so the launch form knows which
    engines to offer for it."""
    out = {}
    for name, eng in ENGINES.items():
        mid = eng.file_model_id(path)
        if mid:
            out[name] = mid
    return out


# What a model folder can hold (Engine.folder_kind). The page has a label for
# each; any other answer is not a claim.
FOLDER_KINDS = ("text", "speech-to-text", "text-to-speech")

# A folder holding this file is listed in the library whether or not an engine
# claims it, as every such folder always was.
FOLDER_MARKER = "config.json"


def model_file_types() -> dict[str, str]:
    """{glob: library type} of the model files besides GGUFs that engines may
    claim (Engine.model_files)."""
    out = {}
    for eng in ENGINES.values():
        for pattern, kind in (eng.model_files or {}).items():
            out.setdefault(pattern, kind)
    return out


def _claims(eng: Engine, path: str) -> bool:
    """Whether `eng` says it can run the local model at `path`."""
    if os.path.isdir(path):
        return eng.folder_kind(path) in FOLDER_KINDS
    return bool(eng.file_model_id(path))


def folder_markers() -> list[str]:
    """The file-name patterns that make a folder a possible model folder:
    FOLDER_MARKER, then each engine's own folder_markers."""
    out = [FOLDER_MARKER]
    for eng in ENGINES.values():
        out += [m for m in eng.folder_markers or () if m not in out]
    return out


def folder_engines(path: str) -> dict[str, str]:
    """{engine name: what it holds} for every engine that can run the model
    folder at `path`, in registry order."""
    out = {}
    for name, eng in ENGINES.items():
        kind = eng.folder_kind(path)
        if kind in FOLDER_KINDS:
            out[name] = kind
    return out


def is_companion_folder(path: str | None) -> bool:
    """A folder an engine keeps for its models that is never a model folder
    (Strata's, under MODELS_DIR/strata/)."""
    return bool(path) and any(eng.is_companion_folder(path) for eng in ENGINES.values())


def is_companion_file(path: str | None) -> bool:
    """A file an engine reads beside one of its models but that is no model
    itself (Qwen4-35B-A3B's PLE table is a GGUF llama.cpp can't run)."""
    return bool(path) and any(eng.is_companion_file(path) for eng in ENGINES.values())


def file_only_engine(path: str | None) -> str | None:
    """The engine that must run this local model because llama.cpp can't read
    it and exactly one engine claims it: a file that isn't a GGUF (Strata's
    .strata builds) or a model folder (Engine.folder_kind). None otherwise."""
    if not path or path.lower().endswith(".gguf") or path.startswith("/strata/"):
        return None
    claimed = folder_engines(path) if os.path.isdir(path) else file_engine_models(path)
    return next(iter(claimed)) if len(claimed) == 1 else None


def parse_engine(body: dict | None, model_path: str | None = None) -> tuple[str, str | None]:
    """Validate an API body's `engine` field. Returns (engine_name, error).

    Missing / empty / null means the engine owning model_path's virtual model,
    else llama.cpp (every client written before engines existed). An unknown
    name is an error rather than a silent fallback, so a typo can't launch the
    wrong backend; so is an engine that contradicts the model path."""
    # A file only one engine reads is that engine's, like a virtual model.
    owner = engine_for_path(model_path) or file_only_engine(model_path)
    raw = (body or {}).get("engine")
    if raw in (None, ""):
        return owner or DEFAULT_ENGINE, None
    if not isinstance(raw, str):
        return DEFAULT_ENGINE, "engine must be a string"
    name = raw.strip().lower()
    if not name:
        return owner or DEFAULT_ENGINE, None
    if name not in ENGINES:
        return DEFAULT_ENGINE, f"unknown engine '{raw}' (available: {', '.join(sorted(ENGINES))})"
    if model_path and (owner or DEFAULT_ENGINE) != name:
        if owner:
            return name, f"'{model_path}' is a {ENGINES[owner].label} model, not {ENGINES[name].label}"
        eng = ENGINES[name]
        if eng.capabilities.get("virtual_models"):
            if not eng.file_model_id(model_path):
                return name, (f"{eng.label} cannot run '{model_path}': it runs only its "
                              f"recommended models (download one from the {eng.label} settings)")
        # Any other engine runs only the models it claims. A path this node
        # doesn't have (a shared preset saved elsewhere) is checked again by
        # the node that launches it.
        elif os.path.exists(model_path) and not _claims(eng, model_path):
            return name, f"{eng.label} cannot run '{model_path}': {eng.model_hint()}"
    return name, None


def validate_launch(body: dict, model_path: str, vendor: str | None) -> tuple[str, dict, str | None]:
    """Everything engine-related an API launch / preset body must pass:
    a known engine that matches the model, available on this node, no fields
    the engine would ignore, valid engine options.
    Returns (engine_name, engine_options, error)."""
    name, err = parse_engine(body, model_path)
    if err:
        return name, {}, err
    eng = ENGINES[name]
    ok, reason = eng.availability(vendor)
    if not ok:
        return name, {}, reason
    err = eng.reject_unsupported_fields(body)
    if err:
        return name, {}, err
    options, err = eng.parse_options(body, model_path)
    return name, options, err


def load_timeout_for(inst_or_config: dict | None, model_path: str | None = None) -> int:
    """Seconds to wait for an instance (or a config) to become ready."""
    d = inst_or_config or {}
    config = d.get("config", d)
    return get_engine(config, model_path or d.get("model_path")).load_timeout()
