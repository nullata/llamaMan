// Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

// -------------------------------------------------------------------------
// Inference engines in the launch form (core/engines on the server).
//
// Shared by every engine: nothing here names one (#206). What an engine needs
// comes from its description (engine_ui.js), and an engine's own form code
// (static/js/strata_ui.js for Strata) plugs in through registerEngineUi.
// Elements tagged data-engine-only="<engine>" are shown only for that
// engine; shared ones tagged data-reads="<field> ..." only for an engine that
// reads one of those fields (engineShowsGroup). The server enforces the same rules (rejects fields an engine
// doesn't read, caps Max Concurrent); this file only keeps the form honest.
// -------------------------------------------------------------------------

let launchEngine = defaultEngine();
let launchSelectedModel = null;    // library entry of the selected file
let launchEngineModel = null;      // its entry in the engine's catalogue, if it has one
let _enginesCache = {};            // nodeId -> {at, data} from /api/engines
let _enginesInflight = {};         // nodeId -> the pending /api/engines promise
const _ENGINES_TTL_MS = 15000;

function currentLaunchEngine() { return launchEngine; }

// Each engine's own launch-form code plugs in here. Every hook is optional:
//   onSelect()          the engine was just picked: fill its own section
//   onFormChange()      an engine was picked (called on every engine's code)
//   refresh()           the selected model or the target node changed
//   applyPreset(p)      fill its own fields from a preset (every engine's)
//   readLaunchForm()    the launch / preset body, when it builds its own
//   imageInput()        {enabled} when it has its own image input, not mmproj
//   gpuHint(visible)    the GPU Settings hint while it is picked
//   onGpuState(state)   GPU Settings changed: {splitMeaningful, visibleCount}
//   images(rec)         draw its own Docker Images card(s) from its
//                       /api/images entry (null: the node lists none)
//   defaultImage(info)  the image a launch runs when none is picked, when it
//                       isn't the node's /api/engines `image` (whisper.cpp:
//                       its CPU image with CPU only ticked)
const _engineUis = {};
function registerEngineUi(name, hooks) { _engineUis[name] = hooks || {}; }
function engineUi(name) { return _engineUis[name] || {}; }
function eachEngineUi(fn) { Object.values(_engineUis).forEach(fn); }
function engineUiNames() { return Object.keys(_engineUis); }
function applyEnginePresets(p) { eachEngineUi(u => u.applyPreset && u.applyPreset(p || {})); }
function refreshEngineSection() {
  const u = engineUi(launchEngine);
  if (u.refresh) u.refresh();
}
function launchEngineDesc() { return engineDesc(knownEngines, launchEngine); }

// An engine's own options (option_keys) from their fields, f-<key with dashes>.
function readEngineOptions(desc) {
  return Object.fromEntries(((desc && desc.option_keys) || []).map(key => {
    const el = document.getElementById('f-' + key.replace(/_/g, '-'));
    return [key, el ? (el.type === 'checkbox' ? el.checked : el.value) : ''];
  }));
}

// The Inference Engine dropdown, built from the target node's engines
// (engineOptions in engine_ui.js). With no model selected every ready engine
// stays selectable, so an engine with its own catalogue can be picked to
// browse and download its models first. (Click the selected model again to
// get back to that state.)
async function updateEngineSelect() {
  const sel = document.getElementById('f-engine');
  if (!sel) return;
  const fill = (nodeEngines) => {
    const { options, title } = engineOptions(knownEngines, nodeEngines, launchSelectedModel, launchEngine);
    sel.innerHTML = '';
    options.forEach(o => {
      const opt = document.createElement('option');
      opt.value = o.value;
      opt.textContent = o.label;
      opt.hidden = o.hidden;
      opt.disabled = o.disabled;
      opt.title = o.title;
      sel.appendChild(opt);
    });
    sel.value = launchEngine;
    sel.title = title;
  };
  // The page's engines until the target node answers.
  if (!sel.options.length) fill(null);
  const data = await fetchEnginesForNode(_launchNode());
  fill(data ? data.engines : null);
}

const engineSelectEl = document.getElementById('f-engine');
if (engineSelectEl) engineSelectEl.addEventListener('change', () => {
  applyEngineToLaunchForm(engineSelectEl.value, launchSelectedModel);
});
// Filled when the page loads, not only once a model is picked.
updateEngineSelect();

async function fetchEnginesForNode(nodeId, force = false) {
  const key = nodeId || 'local';
  const hit = _enginesCache[key];
  if (!force && hit && Date.now() - hit.at < _ENGINES_TTL_MS) return hit.data;
  // Concurrent callers (the engine dropdown and the Strata-models button both
  // ask on every change) share one request instead of each hitting the network.
  if (!force && _enginesInflight[key]) return _enginesInflight[key];
  const p = (async () => {
    try {
      const res = await _nf(nodeId, '/api/engines');
      if (!res || !res.ok) return hit ? hit.data : null;
      const data = await res.json();
      _enginesCache[key] = { at: Date.now(), data };
      rememberEngines(data && data.engines);
      return data;
    } catch (e) {
      return hit ? hit.data : null;
    } finally {
      if (_enginesInflight[key] === p) delete _enginesInflight[key];
    }
  })();
  _enginesInflight[key] = p;
  return p;
}

function _engineInfo(data, name) {
  return ((data && data.engines) || []).find(e => e.name === name) || null;
}

// Virtual models a peer can launch, from its heartbeat snapshot
// (snapshot.system.engines, see api/cluster.build_local_snapshot).
function engineModelsFromSnapshot(node) {
  const engines = (((node || {}).snapshot || {}).system || {}).engines;
  const out = [];
  ((engines && engines.engines) || []).forEach(e => {
    if (e.available && Array.isArray(e.models)) out.push(...e.models);
  });
  return out;
}

// Instance card helpers (used by renderInstances).
function instanceEngineBadge(inst) {
  if (!inst) return '';
  // Instances from before engines were recorded ran the default engine.
  const engine = inst.engine || defaultEngine();
  return ` <span class="badge badge-engine badge-engine-${escHtml(engine)}" title="Inference engine">${escHtml(engineLabelOf(engine))}</span>`;
}

// A link under the model name to the server's own web page (llama-server's
// web UI, Strata's web app), on the port its container publishes. The host
// is the one this page was opened on, or a peer's advertise host.
function instanceWebUiLink(inst) {
  const w = inst && inst.web_ui;
  if (!w || !['healthy', 'sleeping'].includes(inst.status)) return '';
  let host = window.location.hostname;
  if (inst._remote) {
    const node = ((window.clusterState || {}).nodes || []).find(n => n.node_id === inst._node_id);
    try { host = new URL(node.advertise_url).hostname; } catch (e) { return ''; }
  }
  const url = `http://${host.includes(':') ? `[${host}]` : host}:${w.port}${w.path || '/'}`;
  return `<div class="meta inst-web-ui"><a href="${escHtml(url)}" target="_blank" rel="noopener">${escHtml(url)}</a></div>`;
}

function instanceServerLabel(inst) {
  return engineServerLabelOf(inst && inst.engine);
}

function instanceLoadStageLine(inst) {
  const st = inst && inst.status === 'starting' ? inst.load_stage : null;
  if (!st) return '';
  const pct = (st.percent != null) ? Math.max(0, Math.min(100, st.percent)) : null;
  const bar = pct != null
    ? `<div class="load-stage-bar"><div style="width:${pct}%"></div></div>
       <span class="load-stage-pct">${pct}%</span>`
    : '';
  const failed = st.stage === 'setup failed';
  return `<div class="meta load-stage-line${failed ? ' text-danger' : ''}">
    <span class="load-stage-name">${escHtml(st.stage)}</span>${bar}
    ${st.detail ? `<span class="load-stage-detail">${escHtml(st.detail)}</span>` : ''}
  </div>`;
}

// -------------------------------------------------------------------------
// Launch form
// -------------------------------------------------------------------------

function applyEngineToLaunchForm(engine, model) {
  launchEngine = engine || defaultEngine();
  if (model !== undefined) launchSelectedModel = model || null;
  launchEngineModel = null;          // resolved from its catalogue by the engine's own section
  updateEngineSelect();
  document.querySelectorAll('[data-engine-only]').forEach(el => {
    el.hidden = el.dataset.engineOnly !== launchEngine;
  });
  document.querySelectorAll('[data-reads]').forEach(el => {
    el.hidden = !engineShowsGroup(launchEngineDesc(), el.dataset.reads);
  });
  updateEngineModelsButton();

  // An engine that serves only so many requests at once: the server forces
  // the gate to that and queues the rest in llamaman.
  const mc = document.getElementById('f-max-concurrent');
  const lock = engineConcurrencyLock(launchEngineDesc());
  if (mc) {
    if (lock) { mc.value = lock.value; mc.disabled = true; mc.title = lock.title; }
    else { mc.disabled = false; mc.title = ''; }
  }
  document.getElementById('f-ctx-size')?.removeAttribute('list');
  const ui = engineUi(launchEngine);
  if (ui.onSelect) ui.onSelect();
  else refreshThinkingLevels();
  eachEngineUi(u => u.onFormChange && u.onFormChange());
  if (typeof populateLaunchImageSelect === 'function') populateLaunchImageSelect();
  // Shared sections whose state depends on which engine it is.
  if (typeof updateMmprojState === 'function') updateMmprojState();
  if (typeof updateGpuSettingsState === 'function') updateGpuSettingsState();
  if (typeof updateModelSettingsState === 'function') updateModelSettingsState();
}

// The Thinking dropdown (core/thinking.py) offers the model's own levels when
// its catalogue entry names them (Qwen4-35B-A3B: no Medium, an X-High), else
// the usual three. A level the model doesn't have becomes High.
const THINKING_LEVELS = ['low', 'medium', 'high'];
const THINKING_LABELS = { '': 'Pass through (default)', off: 'Off', low: 'Low', medium: 'Medium', high: 'High', xhigh: 'X-High' };

function setThinkingLevel(value) {
  const sel = document.getElementById('f-thinking-override');
  if (!sel) return;
  const v = typeof value === 'string' ? value.trim().toLowerCase() : '';
  sel.dataset.want = v in THINKING_LABELS ? v : '';
  refreshThinkingLevels();
}

function refreshThinkingLevels() {
  const sel = document.getElementById('f-thinking-override');
  if (!sel) return;
  const want = sel.dataset.want !== undefined ? sel.dataset.want : sel.value;
  const desc = launchEngineDesc();
  const catalogue = !!(desc && desc.capabilities && desc.capabilities.virtual_models);
  const values = ['', 'off', ...((catalogue && launchEngineModel?.thinking_levels) || THINKING_LEVELS)];
  // A catalogue model not read from the catalogue yet: keep the wanted level as it is.
  const pending = catalogue && !launchEngineModel;
  if (pending && !values.includes(want)) values.push(want);
  sel.innerHTML = values.map(v => `<option value="${escHtml(v)}">${escHtml(THINKING_LABELS[v] || v)}</option>`).join('');
  sel.value = values.includes(want) ? want : 'high';
  if (pending) sel.dataset.want = want;
  else delete sel.dataset.want;
}

const thinkingSelect = document.getElementById('f-thinking-override');
if (thinkingSelect) thinkingSelect.addEventListener('change', () => { delete thinkingSelect.dataset.want; });

// The launch form's image dropdown for a non-llama.cpp engine: its images on
// the target node (engineImageChoices: the default first, then the node's
// own and the pulled ones). A pick left on the default follows it when the
// default changes (whisper.cpp: to its CPU image with CPU only ticked);
// data-auto-image keeps which one that is.
async function populateEngineImageSelect() {
  const sel = document.getElementById('f-image');
  if (!sel) return;
  const engine = launchEngine;
  const data = await fetchEnginesForNode(_launchNode());
  const info = _engineInfo(data, engine);
  const own = engineUi(engine).defaultImage;
  const def = (own && own(info)) || (info && info.image) || '';
  let rec = null;
  try {
    const res = await _nf(_launchNode(), '/api/images');
    if (res && res.ok) rec = ((await res.json()).engine_images || []).find(i => i.engine === engine) || null;
  } catch (e) { /* ignore */ }
  if (engine !== launchEngine) return;     // another engine was picked meanwhile
  const prev = sel.value;
  const prevAuto = sel.dataset.autoImage;
  sel.innerHTML = '';
  sel.dataset.autoImage = def;
  const choices = engineImageChoices(def, rec);
  choices.forEach(c => {
    const opt = document.createElement('option');
    opt.value = c.name;
    opt.textContent = c.label;
    sel.appendChild(opt);
  });
  const keep = prev && prev !== prevAuto && choices.some(c => c.name === prev);
  sel.value = keep ? prev : def;
}

// -------------------------------------------------------------------------
// Recommended models: an engine whose description lists some (whisper.cpp)
// gets a Models button beside the engine picker and a list of them, each
// downloadable into the target node's models folder
// (POST /api/engines/<engine>/download). A downloaded one appears in the
// library as an ordinary file.
// -------------------------------------------------------------------------

function _recommendedOf(name) {
  return ((engineDesc(knownEngines, name) || {}).recommended) || [];
}

async function updateEngineModelsButton() {
  const btn = document.getElementById('btn-engine-models-open');
  if (!btn) return;
  const engine = launchEngine;
  if (!_recommendedOf(engine).length) { btn.hidden = true; return; }
  const info = _engineInfo(await fetchEnginesForNode(_launchNode()), engine);
  if (engine !== launchEngine) return;
  btn.hidden = !(info && info.available);
  btn.title = `The models ${engineLabelOf(engine)} recommends, ready to download`;
}

const _ENGINE_MODEL_STATE = {
  downloaded: () => '<span class="badge badge-ok">downloaded</span>',
  failed: () => '<span class="badge badge-warn">failed - retry it in Downloads</span>',
  download: r => `<button type="button" class="btn btn-secondary btn-sm btn-engine-model-download" data-model="${escHtml(r.id)}">
    <i class="fa-solid fa-download"></i> Download</button>`,
};

async function renderEngineModelsList(force = true) {
  const list = document.getElementById('engine-models-list');
  if (!list) return;
  const engine = list.dataset.engine;
  const info = _engineInfo(await fetchEnginesForNode(_launchNode(), force), engine);
  if (!info) { list.innerHTML = '<p class="text-meta">Could not reach the target node.</p>'; return; }
  if (!info.available) {
    list.innerHTML = `<p class="text-meta">${escHtml(info.reason || `${engineLabelOf(engine)} is unavailable on the target node.`)}</p>`;
    return;
  }
  const rows = recommendedModelRows(info.recommended || _recommendedOf(engine));
  list.innerHTML = rows.map(r => `
    <div class="engine-model-row">
      <div class="engine-model-main">
        <div class="name">${escHtml(r.label)}</div>
        <div class="engine-model-badges"><span class="badge" title="Download size">${escHtml(r.size)}</span></div>
        <span class="path">${escHtml(r.id)}</span>
      </div>
      <div class="engine-model-action">${(_ENGINE_MODEL_STATE[r.state]
        || (() => `<span class="badge badge-warn">${escHtml(r.state)} - see Downloads</span>`))(r)}</div>
    </div>`).join('') || '<p class="text-meta">No recommended models.</p>';
  list.querySelectorAll('.btn-engine-model-download').forEach(btn => {
    btn.addEventListener('click', () => downloadEngineModel(engine, btn.dataset.model, btn));
  });
}

async function downloadEngineModel(engine, modelId, btn) {
  if (btn) btn.disabled = true;
  try {
    const res = await _nf(_launchNode(), `/api/engines/${encodeURIComponent(engine)}/download`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model: modelId }),
    });
    const data = await readApiResponse(res);
    if (!res.ok) { toast(`Download failed: ${data.error}`, 'error'); return; }
    toast(`Downloading ${modelId}`, 'success');
    if (typeof pollDownloads === 'function') pollDownloads();
    // Show it where it's tracked: the Downloads section of the Models page.
    closeEngineModelsModal();
    if (typeof gotoView === 'function') gotoView('models');
    const body = document.querySelector('.collapsible-body[data-section="lib-downloads"]');
    if (body && body.classList.contains('hidden') && typeof toggleSection === 'function') toggleSection('lib-downloads');
    setTimeout(() => document.getElementById('lib-downloads-section')?.scrollIntoView({ behavior: 'smooth' }), 400);
  } catch (e) {
    toast('Error starting download: ' + e.message, 'error');
  } finally {
    renderEngineModelsList(true);
  }
}

function openEngineModelsModal() {
  // The list replaces the launcher on screen; the target node it lists for
  // stays the launcher's.
  const engine = launchEngine;
  if (typeof closeLauncher === 'function') closeLauncher();
  const title = document.getElementById('engine-models-title');
  if (title) title.textContent = `${engineLabelOf(engine)} models`;
  const list = document.getElementById('engine-models-list');
  if (list) { list.dataset.engine = engine; list.innerHTML = ''; }
  document.getElementById('engine-models-modal')?.classList.add('open');
  renderEngineModelsList(true);
}

function closeEngineModelsModal() {
  document.getElementById('engine-models-modal')?.classList.remove('open');
}

document.getElementById('btn-engine-models-open')?.addEventListener('click', openEngineModelsModal);
document.getElementById('btn-close-engine-models')?.addEventListener('click', closeEngineModelsModal);
const _engineModelsModal = document.getElementById('engine-models-modal');
if (_engineModelsModal) _engineModelsModal.addEventListener('click', (e) => {
  if (e.target === _engineModelsModal) closeEngineModelsModal();
});
