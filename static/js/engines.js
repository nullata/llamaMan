// Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

// -------------------------------------------------------------------------
// Inference engines in the launch form (core/engines on the server).
//
// A model's engine comes from its library entry: files are llama.cpp, the
// virtual strata/... entries are Strata. Elements tagged
// data-engine-only="<engine>" are shown only for that engine, so the
// llama.cpp-only fields disappear for Strata and the Strata section appears.
// The server enforces the same rules (rejects llama.cpp-only fields, forces
// Max Concurrent to 1); this file only keeps the form honest.
// -------------------------------------------------------------------------

let launchEngine = 'llamacpp';
let launchSelectedModel = null;    // library entry of the selected file
let launchEngineModel = null;      // its entry in the engine's catalogue (Strata)
let _enginesCache = {};            // nodeId -> {at, data} from /api/engines
let _enginesInflight = {};         // nodeId -> the pending /api/engines promise
const _ENGINES_TTL_MS = 15000;

function currentLaunchEngine() { return launchEngine; }

function engineForModel(m) {
  return 'llamacpp';
}

// The Inference Engine dropdown: Strata only for a file Strata can run
// (engine_models.strata, a downloaded recommended model) on a node that can
// run Strata and has its image.
async function updateEngineSelect() {
  updateStrataModelsButton();
  const sel = document.getElementById('f-engine');
  if (!sel) return;
  sel.value = launchEngine;
  // A file only another engine reads (a .strata build): llama.cpp is not an option.
  const llamaOpt = sel.querySelector('option[value="llamacpp"]');
  const only = launchSelectedModel && launchSelectedModel.engine_only;
  if (llamaOpt) {
    llamaOpt.disabled = !!only && launchEngine !== 'llamacpp';
    llamaOpt.title = only ? 'llama.cpp can\'t read this file; it runs on Strata only' : '';
  }
  const opt = sel.querySelector('option[value="strata"]');
  if (!opt) return;
  // Not offered at all until the target node has the Strata image (an older
  // peer without image_built counts as built).
  const info = _engineInfo(await fetchEnginesForNode(_launchNode()), 'strata');
  opt.hidden = !strataReady(info) && launchEngine !== 'strata';
  const m = launchSelectedModel;
  let reason = '';
  // With no model selected Strata stays selectable: the catalogue's Models
  // button then opens freely, so you can browse and download Strata models
  // without one already in the library. (Click the selected model again to
  // get back to this state.)
  if (!info) reason = 'Strata is unknown on the target node';
  else if (!info.available) reason = info.reason || 'Strata is unavailable on the target node';
  else if (m && !(m.engine_models && m.engine_models.strata)) reason = 'Strata runs only its recommended models - click the selected model to deselect it, then pick Strata and open its Models list';
  // Keep the current engine selectable even if it became unavailable, so the
  // form never shows a value it can't hold; the server re-checks on launch.
  opt.disabled = !!reason && launchEngine !== 'strata';
  opt.title = reason;
  sel.title = reason && launchEngine !== 'strata' ? reason : '';
}

const engineSelectEl = document.getElementById('f-engine');
if (engineSelectEl) engineSelectEl.addEventListener('change', () => {
  applyEngineToLaunchForm(engineSelectEl.value, launchSelectedModel);
});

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
  // Instances from before engines were recorded ran llama.cpp.
  const engine = inst.engine || 'llamacpp';
  const label = engine === 'llamacpp' ? 'llama.cpp' : engine === 'strata' ? 'Strata' : engine;
  return ` <span class="badge badge-engine badge-engine-${escHtml(engine)}" title="Inference engine">${escHtml(label)}</span>`;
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
  return (inst && inst.engine === 'strata') ? 'Strata' : 'llama-server';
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
  launchEngine = engine || 'llamacpp';
  if (model !== undefined) launchSelectedModel = model || null;
  launchEngineModel = null;          // resolved from the catalogue in refreshStrataSection
  updateEngineSelect();
  document.querySelectorAll('[data-engine-only]').forEach(el => {
    el.hidden = el.dataset.engineOnly !== launchEngine;
  });

  const mc = document.getElementById('f-max-concurrent');
  const ctx = document.getElementById('f-ctx-size');
  if (launchEngine === 'strata') {
    // Strata serves one request at a time; the server forces the gate to 1
    // and queues the rest in llamaman.
    if (mc) { mc.value = 1; mc.disabled = true; mc.title = 'Strata serves one request at a time; extra requests queue in llamaMan'; }
    if (ctx) ctx.setAttribute('list', 'strata-context-options');
    refreshStrataSection();
  } else {
    if (mc) { mc.disabled = false; mc.title = ''; }
    if (ctx) ctx.removeAttribute('list');
    refreshThinkingLevels();
  }
  if (typeof populateLaunchImageSelect === 'function') populateLaunchImageSelect();
  // Sections shared by both engines whose state depends on which one it is.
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
  const values = ['', 'off', ...((launchEngine === 'strata' && launchEngineModel?.thinking_levels) || THINKING_LEVELS)];
  // A Strata model not read from the catalogue yet: keep the wanted level as it is.
  const pending = launchEngine === 'strata' && !launchEngineModel;
  if (pending && !values.includes(want)) values.push(want);
  sel.innerHTML = values.map(v => `<option value="${escHtml(v)}">${escHtml(THINKING_LABELS[v] || v)}</option>`).join('');
  sel.value = values.includes(want) ? want : 'high';
  if (pending) sel.dataset.want = want;
  else delete sel.dataset.want;
}

const thinkingSelect = document.getElementById('f-thinking-override');
if (thinkingSelect) thinkingSelect.addEventListener('change', () => { delete thinkingSelect.dataset.want; });

const strataVisionSelect = document.getElementById('f-strata-vision');
if (strataVisionSelect) strataVisionSelect.addEventListener('change', () => {
  if (typeof updateMmprojState === 'function') updateMmprojState();
});

// The launch form's image dropdown for a non-llama.cpp engine: its images on
// the target node (Strata: the default first, then the built and pulled ones).
async function populateEngineImageSelect() {
  const sel = document.getElementById('f-image');
  if (!sel) return;
  const data = await fetchEnginesForNode(_launchNode());
  const info = _engineInfo(data, launchEngine);
  const prev = sel.value;
  sel.innerHTML = '';
  const def = (info && info.image) || '';
  if (!def) return;
  let rec = null;
  try {
    const res = await _nf(_launchNode(), '/api/images');
    if (res && res.ok) rec = ((await res.json()).engine_images || []).find(i => i.engine === launchEngine) || null;
  } catch (e) { /* ignore */ }
  const local = new Map();
  if (rec) {
    if (rec.present) local.set(rec.name, true);
    (rec.pulled || []).forEach(p => local.set(p.name, !!p.present));
  }
  const names = [def, ...[...local.keys()].filter(n => n !== def && local.get(n))];
  names.forEach(name => {
    const opt = document.createElement('option');
    opt.value = name;
    const missing = rec && !local.get(name) && !(name === rec.name && rec.present);
    opt.textContent = name + (name === def ? '  (default)' : '') + (missing ? '  (not on this node)' : '');
    sel.appendChild(opt);
  });
  sel.value = names.includes(prev) ? prev : def;
}

function _parseMemoryLimitGb(text) {
  const m = /^\s*(\d+(?:\.\d+)?)\s*([kmgt]?)b?\s*$/i.exec(text || '');
  if (!m) return null;
  const n = parseFloat(m[1]);
  const unit = (m[2] || '').toLowerCase();
  const div = { '': 1024 ** 3, k: 1024 ** 2, m: 1024, g: 1, t: 1 / 1024 }[unit];
  return n / div;
}

async function refreshStrataSection() {
  if (launchEngine !== 'strata') return;
  const data = await fetchEnginesForNode(_launchNode());
  const info = _engineInfo(data, 'strata') || {};
  const modelId = launchSelectedModel && launchSelectedModel.engine_models
    ? launchSelectedModel.engine_models.strata : null;
  launchEngineModel = (info.models || []).find(x => x.name === modelId) || null;
  const m = launchEngineModel || {};

  const summary = document.getElementById('strata-model-summary');
  if (summary) {
    const parts = [];
    if (m.title) parts.push(m.title);
    if (m.size_display) parts.push(`${m.size_display} download`);
    if (m.ram_gb) parts.push(`needs ~${m.ram_gb} GB RAM`);
    if (m.experimental) parts.push('experimental');
    summary.textContent = parts.join(' · ');
  }

  // An own-path family (Qwen3.6, Inkling-2-Mini): its own context limit and requests at once;
  // low-RAM and the layer split are Flash-Next settings it doesn't use, and so is KV
  // but for Qwen4-35B-A3B.
  const own = !!m.own_path;
  const dl = document.getElementById('strata-context-options');
  if (dl) {
    dl.innerHTML = '';
    (info.context_choices || []).filter(v => !own || v <= (m.max_context || v)).forEach(v => {
      const opt = document.createElement('option');
      opt.value = v;
      dl.appendChild(opt);
    });
  }
  // An older peer's entry has no kv_choices.
  const kvChoices = m.kv_choices || (own ? [] : ['int8', 'q4_0', 'k8v4']);
  const kvSel = document.getElementById('f-strata-kv');
  const kvGroup = kvSel?.closest('.form-group');
  if (kvGroup) {
    kvGroup.style.display = kvChoices.length ? '' : 'none';
    [...kvSel.options].forEach(o => { o.hidden = o.disabled = !!o.value && !kvChoices.includes(o.value); });
    if (kvSel.selectedOptions[0]?.disabled) kvSel.value = '';
  }
  ['f-strata-low-ram', 'f-strata-layer-split', 'f-strata-route-tail-skip'].forEach(id => {
    const group = document.getElementById(id)?.closest('.form-group');
    if (group) group.style.display = own ? 'none' : '';
  });
  const parallelInput = document.getElementById('f-strata-parallel');
  const parallelGroup = parallelInput?.closest('.form-group');
  if (parallelGroup) parallelGroup.style.display = own && (m.parallel_max || 8) > 1 ? '' : 'none';
  // A family's setup choices (Qwen4-35B-A3B: MTP, Loop; Ling-3.2-Air:
  // thinking, MTP, memory tier): one select each, filled from the model.
  const opts = m.options || {};
  document.querySelectorAll('[data-strata-opt]').forEach(g => {
    const spec = opts[g.dataset.strataOpt];
    g.style.display = spec ? '' : 'none';
    const sel = g.querySelector('select');
    if (!spec || !sel) return;
    const keep = sel.dataset.want !== undefined ? sel.dataset.want : sel.value;
    const words = { '': 'Image default', off: 'Off', on: 'On', auto: 'Auto' };
    sel.innerHTML = spec.values.map(v => `<option value="${escHtml(v)}">${escHtml(words[v] || v)}</option>`).join('');
    sel.value = spec.values.includes(keep) ? keep : spec.default;
    delete sel.dataset.want;
  });
  // Qwen3.6: up to 8 requests at once; Inkling-2-Mini: up to 64.
  if (parallelInput) parallelInput.max = String(m.parallel_max || 8);
  refreshThinkingLevels();
  const ctx = document.getElementById('f-ctx-size');
  if (ctx && !ctx.value) ctx.value = 32768;

  const vision = document.getElementById('f-strata-vision');
  if (vision) {
    const noVision = m.vision === false;
    [...vision.options].forEach(o => { if (o.value !== 'no') o.disabled = noVision; });
    if (noVision) vision.value = 'no';
  }

  updateStrataWarnings();
}


// Strata's caveats, each under the Container & Proxy field it is about.
function updateStrataWarnings() {
  const show = (id, text) => {
    const ul = document.getElementById(id);
    if (ul) ul.innerHTML = (launchEngine === 'strata' && text)
      ? `<li><i class="fa-solid fa-triangle-exclamation"></i> ${escHtml(text)}</li>` : '';
  };
  const memText = document.getElementById('f-memory-limit')?.value.trim();
  const memGb = memText ? _parseMemoryLimitGb(memText) : null;
  show('strata-memory-warning', !memText ? ''
    : (memGb != null && memGb < 64)
      ? `Below ~64 GB: Strata loads 32-62 GB and may be OOM-killed. A memory limit also forces Low-RAM mode on.`
      : 'A memory limit forces Strata\'s Low-RAM mode on (images before 0.2 cannot see container limits).');
  const idle = parseInt(document.getElementById('f-idle-timeout')?.value, 10) || 0;
  show('strata-idle-warning', idle > 0
    ? 'A cold start loads 32-62 GB and takes minutes; the request that wakes it waits that long.' : '');
}

function applyStrataPresetToLaunchForm(p) {
  if (!p) return;
  const v = document.getElementById('f-strata-vision');
  if (v) v.value = ['no', 'yes', 'cpu'].includes(p.strata_vision) ? p.strata_vision : 'no';
  const kv = document.getElementById('f-strata-kv');
  if (kv) kv.value = ['', 'int8', 'q4_0', 'k8v4'].includes(p.strata_kv || '') ? (p.strata_kv || '') : '';
  const lr = document.getElementById('f-strata-low-ram');
  if (lr) lr.value = ['auto', 'on', 'off'].includes(p.strata_low_ram) ? p.strata_low_ram : 'auto';
  const ls = document.getElementById('f-strata-layer-split');
  if (ls) ls.value = p.strata_layer_split || '';
  const par = document.getElementById('f-strata-parallel');
  if (par) par.value = p.strata_parallel || 1;
  // Setup choices: kept as wanted values, applied when the model's options fill the selects.
  for (const key of ['strata_mtp', 'strata_loop', 'strata_thinking', 'strata_tier']) {
    const sel = document.getElementById('f-' + key.replace(/_/g, '-'));
    if (!sel) continue;
    sel.dataset.want = p[key] || '';
    if (p[key] && [...sel.options].some(o => o.value === p[key])) sel.value = p[key];
  }
  const rts = document.getElementById('f-strata-route-tail-skip');
  if (rts) rts.value = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'].includes(String(p.strata_route_tail_skip ?? '')) ? String(p.strata_route_tail_skip) : '0';
  for (const [id, key] of [['f-strata-watchdog-s', 'strata_watchdog_s'], ['f-strata-watchdog-io-s', 'strata_watchdog_io_s'],
                           ['f-strata-conv-cache-mib', 'strata_conv_cache_mib'], ['f-strata-conv-cache-slots', 'strata_conv_cache_slots']]) {
    const el = document.getElementById(id);
    if (el) el.value = p[key] ?? '';
  }
  if (typeof updateMmprojState === 'function') updateMmprojState();
  if (launchEngine === 'strata') {
    const mc = document.getElementById('f-max-concurrent');
    if (mc) mc.value = 1;
  }
}

// The launch / preset body for a Strata model: only the fields Strata reads
// (core/engines/strata.py launch_fields). The hidden llama.cpp fields are
// never sent, so a value left over from another model can't trip the
// server's "does not support" check.
function readStrataLaunchForm() {
  const ctxSizeRaw = document.getElementById('f-ctx-size').value.trim();
  if (!ctxSizeRaw) throw new Error('Context size is required');
  const ctxSize = parseInt(ctxSizeRaw, 10);
  if (!Number.isInteger(ctxSize) || ctxSize <= 0) throw new Error('Context size must be a positive integer');
  const val = id => document.getElementById(id);
  const parallel = launchEngineModel?.own_path ? (parseInt(val('f-strata-parallel')?.value, 10) || 1) : 1;
  const body = {
    engine: 'strata',
    ctx_size: ctxSize,
    gpu_devices: val('f-gpu-devices').value.trim(),
    idle_timeout_min: parseInt(val('f-idle-timeout').value) || 0,
    max_concurrent: parallel,
    max_queue_depth: parseInt(val('f-max-queue-depth').value) || 200,
    share_queue: val('f-share-queue').checked,
    share_queue_group: val('f-share-queue-group')?.value.trim() || '',
    share_queue_fallback: val('f-share-queue-fallback')?.checked || false,
    auto_restart_on_crash: val('f-auto-restart').checked,
    exclude_from_max_models: val('f-exclude-max-models').checked,
    proxy_sampling_override_enabled: val('f-proxy-sampling-override-enabled').checked,
    proxy_sampling_temperature: parseFloat(val('f-proxy-sampling-temperature').value),
    proxy_sampling_top_k: parseInt(val('f-proxy-sampling-top-k').value, 10),
    proxy_sampling_top_p: parseFloat(val('f-proxy-sampling-top-p').value),
    proxy_sampling_presence_penalty: parseFloat(val('f-proxy-sampling-presence-penalty').value),
    proxy_sampling_repeat_penalty: parseFloat(val('f-proxy-sampling-repeat-penalty').value),
    loop_detect_enabled: val('f-loop-detect-enabled')?.checked || false,
    thinking_override: val('f-thinking-override')?.value || '',
    // Blank token limits are null (inactive), not 0 - 0 means "no thinking"
    // to llama.cpp. Empty number inputs report valueAsNumber === NaN.
    thinking_budget_tokens_override: (() => { const v = parseInt(val('f-thinking-budget-override')?.value, 10); return Number.isInteger(v) && v > 0 ? v : null; })(),
    max_tokens_override: (() => { const v = parseInt(val('f-max-tokens-override')?.value, 10); return Number.isInteger(v) && v > 0 ? v : null; })(),
    token_limit_mode: val('f-token-limit-mode')?.value || 'fill',
    loop_detect_min_chunk_chars: parseInt(val('f-loop-detect-min-chunk-chars')?.value, 10) || 200,
    loop_detect_min_repetitions: parseInt(val('f-loop-detect-min-repetitions')?.value, 10) || 3,
    loop_detect_max_buffer_chars: parseInt(val('f-loop-detect-max-buffer-chars')?.value, 10) || 8192,
    loop_detect_scan_every_n_tokens: parseInt(val('f-loop-detect-scan-every-n-tokens')?.value, 10) || 64,
    loop_detect_scan_interval_s: parseInt(val('f-loop-detect-scan-interval-s')?.value, 10) || 10,
    strata_vision: val('f-strata-vision').value,
    strata_kv: val('f-strata-kv').value,
    strata_low_ram: val('f-strata-low-ram').value,
    strata_layer_split: val('f-strata-layer-split')?.value.trim() || '',
    strata_watchdog_s: val('f-strata-watchdog-s')?.value.trim() || '',
    strata_watchdog_io_s: val('f-strata-watchdog-io-s')?.value.trim() || '',
    strata_conv_cache_mib: val('f-strata-conv-cache-mib')?.value.trim() || '',
    strata_conv_cache_slots: val('f-strata-conv-cache-slots')?.value.trim() || '',
    strata_route_tail_skip: launchEngineModel?.own_path ? '' : (val('f-strata-route-tail-skip')?.value || '0'),
    strata_parallel: parallel,
    ...Object.fromEntries(Object.keys(launchEngineModel?.options || {})
      .map(key => [key, val('f-' + key.replace(/_/g, '-'))?.value || ''])),
    pdf_input_enabled: val('f-pdf-input-enabled')?.checked || false,
    pdf_extract_text_first: val('f-pdf-extract-text-first')?.checked || false,
    pdf_dpi: parseInt(val('f-pdf-dpi')?.value, 10) || 200,
    pdf_max_pages: parseInt(val('f-pdf-max-pages')?.value, 10) || 20,
  };
  if (typeof validateProxySamplingBody === 'function') validateProxySamplingBody(body);
  const memoryLimit = val('f-memory-limit').value.trim();
  if (memoryLimit) body.memory_limit = memoryLimit;
  const image = val('f-image')?.value;
  if (image) body.image = image;
  return body;
}

// -------------------------------------------------------------------------
// Strata models modal: the catalogue, each downloadable into the target
// node's models folder (POST /api/engines/strata/download). Downloaded
// models appear in the library as ordinary files.
// -------------------------------------------------------------------------

function _strataModelStatus(m) {
  if (m.local_shards) return '<span class="badge badge-ok">downloaded</span>';
  const d = m.download;
  if (d && (d.status === 'downloading' || d.status === 'paused')) {
    return `<span class="badge badge-warn">${escHtml(d.status)} - see Downloads</span>`;
  }
  if (d && d.status === 'failed') {
    return '<span class="badge badge-warn">failed - retry it in Downloads</span>';
  }
  return `<button type="button" class="btn btn-secondary btn-sm btn-strata-model-download" data-model="${escHtml(m.name)}">
    <i class="fa-solid fa-download"></i> Download</button>`;
}

async function renderStrataModelsList(force = true) {
  const list = document.getElementById('strata-models-list');
  if (!list) return;
  const info = _engineInfo(await fetchEnginesForNode(_launchNode(), force), 'strata');
  if (!info) { list.innerHTML = '<p class="text-meta">Could not reach the target node.</p>'; return; }
  if (!info.available) {
    list.innerHTML = `<p class="text-meta">${escHtml(info.reason || 'Strata is unavailable on the target node.')}</p>`;
    return;
  }
  const src = info.catalogue || {};
  const source = src.source === 'image'
    ? '<p class="text-meta">Model list read from the installed Strata image.</p>'
    : `<p class="text-meta">Built-in model list${src.error ? ` (${escHtml(src.error)})` : ''}.</p>`;
  list.innerHTML = source + (info.models || []).map(m => `
    <div class="strata-model-row" data-search="${escHtml(`${m.title || ''} ${m.name || ''}`.toLowerCase())}">
      <div class="strata-model-main">
        <div class="name">${escHtml(m.title || m.name)}</div>
        <div class="strata-model-badges">
          <span class="badge" title="Download size">${escHtml(m.size_display || '')}</span>
          ${m.ram_gb ? `<span class="badge" title="System RAM Strata needs">~${m.ram_gb} GB RAM</span>` : ''}
          ${m.vision ? '<span class="badge" title="Has an image encoder">images</span>' : ''}
          ${m.experimental ? '<span class="badge badge-warn">experimental</span>' : ''}
        </div>
        <span class="path">${escHtml(m.name)}</span>
      </div>
      <div class="strata-model-action">${_strataModelStatus(m)}</div>
    </div>`).join('');
  list.querySelectorAll('.btn-strata-model-download').forEach(btn => {
    btn.addEventListener('click', () => downloadStrataModel(btn.dataset.model, btn));
  });
  filterStrataModels();
}

// Client-side filter over the rendered rows; every word must match.
function filterStrataModels() {
  const list = document.getElementById('strata-models-list');
  const input = document.getElementById('strata-models-search');
  if (!list) return;
  const words = (input?.value || '').toLowerCase().trim().split(/\s+/).filter(Boolean);
  let shown = 0;
  list.querySelectorAll('.strata-model-row').forEach(row => {
    const hit = words.every(w => (row.dataset.search || '').includes(w));
    row.hidden = !hit;
    if (hit) shown++;
  });
  let empty = list.querySelector('.strata-models-empty');
  if (!empty) {
    empty = document.createElement('p');
    empty.className = 'text-meta strata-models-empty';
    empty.textContent = 'No Strata models match.';
    list.appendChild(empty);
  }
  empty.hidden = shown > 0 || !list.querySelector('.strata-model-row');
}
document.getElementById('strata-models-search')?.addEventListener('input', filterStrataModels);

async function downloadStrataModel(modelId, btn) {
  if (btn) btn.disabled = true;
  try {
    const res = await _nf(_launchNode(), '/api/engines/strata/download', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model: modelId }),
    });
    const data = await readApiResponse(res);
    if (res.ok) {
      toast(`Downloading ${modelId}`, 'success');
      if (typeof pollDownloads === 'function') pollDownloads();
      // Show it where it's tracked: the Downloads section of the Models page.
      closeStrataModelsModal();
      if (typeof gotoView === 'function') gotoView('models');
      const body = document.querySelector('.collapsible-body[data-section="lib-downloads"]');
      if (body && body.classList.contains('hidden') && typeof toggleSection === 'function') toggleSection('lib-downloads');
      setTimeout(() => document.getElementById('lib-downloads-section')?.scrollIntoView({ behavior: 'smooth' }), 400);
      return;
    } else {
      toast(`Download failed: ${data.error}`, 'error');
    }
  } catch (e) {
    toast('Error starting download: ' + e.message, 'error');
  } finally {
    renderStrataModelsList(true);
  }
}

function openStrataModelsModal() {
  // The catalogue replaces the launcher on screen; the target node it lists
  // for stays the launcher's.
  if (typeof closeLauncher === 'function') closeLauncher();
  const search = document.getElementById('strata-models-search');
  if (search) search.value = '';
  document.getElementById('strata-models-modal')?.classList.add('open');
  renderStrataModelsList(true);
  setTimeout(() => search?.focus(), 50);
}

function closeStrataModelsModal() {
  document.getElementById('strata-models-modal')?.classList.remove('open');
}

// Strata is offered only on a node that can run it and has its image built
// (an older peer without image_built counts as built).
function strataReady(info) {
  return !!(info && info.available && info.image_built !== false);
}

// The button beside the Inference Engine dropdown: only while Strata is the
// selected engine and the target node is Strata-ready.
async function updateStrataModelsButton() {
  const btn = document.getElementById('btn-strata-models-open');
  if (!btn) return;
  const ready = strataReady(_engineInfo(await fetchEnginesForNode(_launchNode()), 'strata'));
  btn.hidden = !(ready && launchEngine === 'strata');
}

document.getElementById('btn-strata-models-open')?.addEventListener('click', openStrataModelsModal);
updateStrataModelsButton();
document.getElementById('btn-close-strata-models')?.addEventListener('click', closeStrataModelsModal);
const _strataModelsModal = document.getElementById('strata-models-modal');
if (_strataModelsModal) _strataModelsModal.addEventListener('click', (e) => {
  if (e.target === _strataModelsModal) closeStrataModelsModal();
});

['f-memory-limit', 'f-idle-timeout'].forEach(id => {
  const el = document.getElementById(id);
  if (el) el.addEventListener('input', updateStrataWarnings);
});
