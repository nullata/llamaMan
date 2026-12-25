// Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

// -------------------------------------------------------------------------
// Engines as the page shows them (#206). Every label, badge and engine list
// comes from the engines' descriptions (core/engines/base.py
// static_description), never from a fixed name, so a new engine shows up
// without changes here. The page gets the descriptions of every engine this
// version has when it loads (window.LLAMAMAN_ENGINES, index.html); /api/engines
// adds whether each is available on a node.
//
// The lookups take the description list as their first argument so they run
// under Node in the tests; the *Of() wrappers use the page's list.
// -------------------------------------------------------------------------

// An engine's description by name; no name means the default engine
// (instances and presets from before engines were recorded).
function engineDesc(engines, name) {
  const list = engines || [];
  const key = String(name || '').trim().toLowerCase();
  if (!key) return list.find(e => e.default) || null;
  return list.find(e => e.name === key) || null;
}

function defaultEngineName(engines) {
  const d = (engines || []).find(e => e.default);
  return d ? d.name : '';
}

// An engine the page doesn't know (a peer on a newer version) shows its name.
function engineLabel(engines, name) {
  const d = engineDesc(engines, name);
  return d ? (d.label || d.name) : String(name || '');
}

// What the instance card calls the server in the container.
function engineServerLabel(engines, name) {
  const d = engineDesc(engines, name);
  return d ? (d.server_label || d.label || d.name) : String(name || '');
}

// The engines that can run a library entry: a file only one engine reads is
// that engine's; a GGUF runs on the default engine and on every engine that
// names a model for it (engine_models); a model folder runs on the engines
// that claim it (engine_models), none when no engine does.
function modelEngines(engines, m) {
  if (!m) return [];
  if (m.engine_only) return [m.engine_only];
  if (m.type !== 'gguf') return Object.keys(m.engine_models || {});
  const def = defaultEngineName(engines);
  const others = Object.keys(m.engine_models || {}).filter(n => n !== def);
  return [def, ...others].filter(Boolean);
}

// The engine the launch form shows for a picked library entry: the one
// engine that runs it, if only one does; else the preset's engine; else the
// engine already picked when it can run the entry; else the first engine
// that can (the default for a GGUF and for a folder no engine claims).
function modelLaunchEngine(engines, m, picked, presetEngine) {
  if (m && m.engine_only) return m.engine_only;
  if (presetEngine) return presetEngine;
  const def = defaultEngineName(engines);
  const runs = modelEngines(engines, m);
  if (picked && picked !== def && runs.includes(picked)) return picked;
  return runs[0] || def;
}

// What a library entry holds, for the Capability column: a model folder's
// kind as its engines said, text for a model file, '' when unknown.
const MODEL_KINDS = {
  'text': { label: 'Text', icon: 'fa-align-left' },
  'speech-to-text': { label: 'Speech to text', icon: 'fa-microphone' },
  'text-to-speech': { label: 'Text to speech', icon: 'fa-volume-high' },
};

function modelKind(m) {
  if (!m) return '';
  if (m.kind) return MODEL_KINDS[m.kind] ? m.kind : '';
  return m.type === 'gguf' || m.engine_only ? 'text' : '';
}

function modelKindInfo(kind) {
  return MODEL_KINDS[kind] || null;
}

// The engines a library entry is tagged with: the ones besides the default.
function modelEngineTags(engines, m) {
  const def = defaultEngineName(engines);
  return modelEngines(engines, m).filter(n => n !== def);
}

// The Inference Engine dropdown: the default engine first, then every other
// engine the target node or the page knows, in the node's order. nodeEngines
// is the target node's /api/engines list, null when it couldn't be reached.
// Another engine is offered once it is available on the node and its image is
// there (an older peer without image_built counts as there); while it can't
// run the selected model it is disabled with the reason. The selected engine
// always stays offered and selectable, so the form never shows a value it
// can't hold; the server re-checks on launch.
function engineOptions(pageEngines, nodeEngines, model, current) {
  const find = (list, n) => (list || []).find(e => e.name === n) || null;
  const labelOf = n => {
    const d = find(nodeEngines, n) || find(pageEngines, n);
    return d ? (d.label || n) : n;
  };
  const def = defaultEngineName(pageEngines) || defaultEngineName(nodeEngines);
  const names = [];
  const add = n => { if (n && !names.includes(n)) names.push(n); };
  add(def);
  (nodeEngines || []).forEach(e => add(e.name));
  (pageEngines || []).forEach(e => add(e.name));
  add(current);

  const shownReasons = [];
  const options = names.map(n => {
    const label = labelOf(n);
    const selected = n === current;
    if (n === def) {
      // A file only another engine reads (engine_only), or a folder other
      // engines claim: the default can't run it.
      const runs = modelEngines(pageEngines, model);
      const others = runs.length && !runs.includes(def) ? runs : [];
      const what = model && model.type === 'hf' ? 'run this folder' : 'read this file';
      return {
        value: n, label, hidden: false, disabled: others.length > 0 && !selected,
        title: others.length ? `${label} can't ${what}; it runs on ${others.map(labelOf).join(' or ')} only` : '',
      };
    }
    const info = find(nodeEngines, n);
    const desc = info || find(pageEngines, n);
    let reason = '';
    if (!info) reason = `${label} is unknown on the target node`;
    else if (!info.available) reason = info.reason || `${label} is unavailable on the target node`;
    else if (model && model.engine_only !== n && !(model.engine_models && model.engine_models[n])) {
      reason = (desc && desc.model_hint) || `${label} can't run this model`;
    }
    const ready = !!(info && info.available && info.image_built !== false);
    const hidden = !ready && !selected;
    const disabled = !!reason && !selected;
    if (disabled && !hidden) shownReasons.push(reason);
    return { value: n, label, hidden, disabled, title: reason };
  });
  return { options, title: shownReasons.join('\n') };
}

// Whether an engine reads a launch-form field: an engine without a field list
// (the default) reads the whole form, as does one the page doesn't know.
function engineReadsField(desc, key) {
  return !desc || !Array.isArray(desc.launch_fields) || desc.launch_fields.includes(key);
}

// The launch / preset body for an engine: the whole form for the default
// engine (and no "engine" key - its configs are never stamped with one);
// for an engine that lists its fields, only those plus its own options, so a
// value left in a hidden field can't trip the server's "does not support".
function engineLaunchBody(desc, body, options) {
  if (!desc || !Array.isArray(desc.launch_fields)) return body;
  const out = { engine: desc.name };
  const keep = new Set(desc.launch_fields);
  Object.keys(body || {}).forEach(k => { if (keep.has(k)) out[k] = body[k]; });
  (desc.option_keys || []).forEach(k => { if (options && k in options) out[k] = options[k]; });
  return out;
}

// Max Concurrent for an engine that serves only so many requests at once:
// {value, title}, or null when it has no cap.
function engineConcurrencyLock(desc) {
  const cap = parseInt(desc && desc.capabilities && desc.capabilities.max_concurrency, 10) || 0;
  if (cap <= 0) return null;
  const what = cap === 1 ? 'one request' : `${cap} requests`;
  return { value: cap, title: `${desc.label || desc.name} serves ${what} at a time; extra requests queue in llamaMan` };
}

function _engineEsc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

// The Docker Images card of an engine without a card of its own: its pulled
// images (rows filled in by system.js) and a row to pull another.
function engineImagesCard(rec) {
  const name = _engineEsc(rec && rec.engine);
  const label = _engineEsc((rec && (rec.label || rec.engine)) || '');
  return `<section class="img-card" data-engine-images="${name}">
  <div class="img-card-head">
    <span class="img-engine"><span class="badge badge-engine badge-engine-${name}">${label}</span></span>
    <span class="img-card-sub">pulled ${label} images</span>
  </div>
  <div class="img-table">
    <div class="img-th"><span>Image</span><span>Digest</span><span>Size</span><span>Last pulled</span><span></span></div>
    <div class="engine-pulled-list"></div>
  </div>
  <div class="img-add">
    <i class="fa-solid fa-plus"></i>
    <input class="set-input set-grow engine-pull-name" type="text" placeholder="Add an image, e.g. registry/owner/image:tag" aria-label="${label} image to pull" />
    <button class="btn btn-secondary engine-pull-btn" type="button"><i class="fa-solid fa-arrow-down"></i> Pull</button>
  </div>
</section>`;
}

// The Downloads dialog's choice for a whole-repo download: every file, or
// the files one engine picks. Empty (no choice shown) when no engine picks
// files, as with llama.cpp and Strata (#206).
function downloadEngineOptions(engines) {
  const picking = (engines || []).filter(e => e && e.name && e.picks_repo_files);
  if (!picking.length) return [];
  return [{ value: '', label: 'Every file' },
          ...picking.map(e => ({ value: e.name, label: `Files ${e.label || e.name} runs` }))];
}

// ---- in the page ----

const knownEngines = (typeof window !== 'undefined' && Array.isArray(window.LLAMAMAN_ENGINES))
  ? window.LLAMAMAN_ENGINES.slice() : [];

// Descriptions a node reported (/api/engines) for engines this page doesn't
// have, e.g. from a peer on a newer version. The page's own stay as they are.
function rememberEngines(list) {
  (list || []).forEach(e => {
    if (e && e.name && !knownEngines.some(k => k.name === e.name)) knownEngines.push(e);
  });
}

function defaultEngine() { return defaultEngineName(knownEngines); }
function engineLabelOf(name) { return engineLabel(knownEngines, name); }
function engineServerLabelOf(name) { return engineServerLabel(knownEngines, name); }

if (typeof module !== 'undefined') {
  module.exports = {
    engineDesc, defaultEngineName, engineLabel, engineServerLabel, modelEngines, modelEngineTags, engineOptions,
    modelLaunchEngine, modelKind, modelKindInfo, downloadEngineOptions,
    engineReadsField, engineLaunchBody, engineConcurrencyLock, engineImagesCard,
  };
}
