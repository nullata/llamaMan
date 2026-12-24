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
// names a model for it (engine_models). Folders run on none yet.
function modelEngines(engines, m) {
  if (!m) return [];
  if (m.engine_only) return [m.engine_only];
  if (m.type !== 'gguf') return [];
  const def = defaultEngineName(engines);
  const others = Object.keys(m.engine_models || {}).filter(n => n !== def);
  return [def, ...others].filter(Boolean);
}

// The engines a library entry is tagged with: the ones besides the default.
function modelEngineTags(engines, m) {
  const def = defaultEngineName(engines);
  return modelEngines(engines, m).filter(n => n !== def);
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
  module.exports = { engineDesc, defaultEngineName, engineLabel, engineServerLabel, modelEngines, modelEngineTags };
}
