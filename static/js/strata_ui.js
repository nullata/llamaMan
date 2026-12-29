// Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

// -------------------------------------------------------------------------
// Strata's own launch-form code (core/engines/strata.py on the server): its
// section of the form, its warnings, its preset fields, the body it sends,
// and its recommended-models catalogue. It plugs into the shared form code
// (static/js/engines.js) through registerEngineUi at the bottom, so that
// code never names an engine (#206).
// -------------------------------------------------------------------------

const strataVisionSelect = document.getElementById('f-strata-vision');
if (strataVisionSelect) strataVisionSelect.addEventListener('change', () => {
  if (typeof updateMmprojState === 'function') updateMmprojState();
});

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
    // Each model's own part of the menu (Flash-Next up to 512K, Muse-Glimmer up to 1M);
    // an older peer's entry has none.
    (m.context_choices || info.context_choices || []).filter(v => !own || v <= (m.max_context || v)).forEach(v => {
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
  // A preset from before #176 may hold Qwen4-35B-A3B's level as strata_effort.
  if (!p.thinking_override && p.strata_effort) setThinkingLevel(p.strata_effort);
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

// A build whose download takes a choice: DeepSeek-V4.1-Flash's Engram
// table comes in more than one format, and setup uses whichever is there.
function _strataEngramPicker(m) {
  const formats = (m.engrams || []);
  if (formats.length < 2) return '';
  return `<select class="strata-engram" title="Engram table format" aria-label="Engram format for ${escHtml(m.name)}">
    ${formats.map(e => `<option value="${escHtml(e.id)}">Engram ${escHtml(String(e.id).toUpperCase())} (~${Math.round(e.download_gb)} GB)</option>`).join('')}
  </select>`;
}

function _strataModelStatus(m) {
  if (m.local_shards) return '<span class="badge badge-ok">downloaded</span>';
  const d = m.download;
  if (d && (d.status === 'downloading' || d.status === 'paused')) {
    return `<span class="badge badge-warn">${escHtml(d.status)} - see Downloads</span>`;
  }
  if (d && d.status === 'failed') {
    return '<span class="badge badge-warn">failed - retry it in Downloads</span>';
  }
  return `${_strataEngramPicker(m)}<button type="button" class="btn btn-secondary btn-sm btn-strata-model-download" data-model="${escHtml(m.name)}">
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
    btn.addEventListener('click', () => downloadStrataModel(
      btn.dataset.model, btn, btn.closest('.strata-model-action')?.querySelector('.strata-engram')?.value || ''));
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

async function downloadStrataModel(modelId, btn, engram = '') {
  if (btn) btn.disabled = true;
  try {
    const res = await _nf(_launchNode(), '/api/engines/strata/download', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(engram ? { model: modelId, engram } : { model: modelId }),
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


// -------------------------------------------------------------------------
// Strata's cards in the Docker Images tab (static/js/system.js draws the
// rest): its pulled images, the image built from its repository, its unused
// data, and its auto-update setting.
// -------------------------------------------------------------------------

// Strata's images: the ones pulled for it (same rows as llama.cpp's) and the
// one built on the node from its repository (core/strata_build.py) for the
// node's GPU generations, with the downloaded and built commits and the build
// state. The section is hidden without STRATA_ENABLED.
let _strataBuildInterval = null;

function renderStrataImages(img) {
  const section = document.getElementById('strata-images-section');
  if (section) section.hidden = !img;
  const local = document.getElementById('strata-local-section');
  if (local) local.hidden = !img;
  if (!img) return;
  const pulledBox = document.getElementById('strata-pulled-list');
  if (pulledBox) {
    pulledBox.innerHTML = (img.pulled || []).map(p => imageRowHtml(p, 'strata', p.name === img.default_image)).join('')
      || '<div class="list-empty-state">No pulled Strata images - add one below, or build one from the repository.</div>';
    bindImageRowButtons(pulledBox);
  }
  const set = (id, html) => { const el = document.getElementById(id); if (el) el.innerHTML = html; };
  const short = sha => `<code>${escHtml((sha || '').slice(0, 7))}</code>`;
  const when = t => escHtml(t ? new Date(t * 1000).toLocaleString() : '');
  const repo = img.repo || {};
  set('strata-image-name', escHtml(img.name));
  set('strata-image-badge', (img.present && img.name === img.default_image ? '<span class="badge badge-info">default</span> ' : '')
    + (img.present
      ? '<span class="badge badge-ok">local</span>'
      : '<span class="badge badge-warn">not built</span>'));
  set('strata-image-size', escHtml(img.size_mb ? `${img.size_mb} MB` : ''));
  const link = `<a href="${escHtml(img.source)}" target="_blank" rel="noopener">${escHtml(repo.repo || img.source)}</a>`;
  set('strata-image-source', repo.present
    ? `${link} ${repo.sha ? short(repo.sha) + ' · ' + when(repo.fetched_at) : ''}`
    : `${link} · not downloaded`);
  set('strata-image-built', img.built_sha
    ? `${short(img.built_sha)} · ${when(img.built_at)}`
      + (img.built_archs ? ` · CUDA ${escHtml(img.built_archs.replace(/;/g, ', '))}` : ' · all GPU generations')
    : (img.present ? 'outside llamaMan' : '-'));
  const del = document.getElementById('btn-strata-build-delete');
  if (del) del.hidden = !(img.present || repo.present);
  // The repository builds a CUDA image only: AMD nodes pull one instead. Older
  // nodes don't send build_supported (counts as supported).
  const buildBtn = document.getElementById('btn-strata-build');
  if (buildBtn) buildBtn.hidden = img.build_supported === false;
  const card = document.querySelector('.strata-image-card');
  if (card) card.hidden = img.build_supported === false && !(img.present || repo.present);
  const auto = document.getElementById('s-strata-auto-update');
  if (auto) auto.checked = !!img.auto_update_enabled;
  const interval = document.getElementById('s-strata-update-interval');
  if (interval) interval.value = img.auto_update_interval_hours ?? 24;
  showStrataBuildState(img.build || {});
}

function showStrataBuildState(state) {
  const el = document.getElementById('strata-build-status');
  const btn = document.getElementById('btn-strata-build');
  const active = state.status === 'fetching' || state.status === 'building';
  if (btn) btn.disabled = active;
  const del = document.getElementById('btn-strata-build-delete');
  if (del) del.disabled = active;
  if (el) {
    let text = '';
    if (active) text = `${state.status === 'fetching' ? 'Downloading' : 'Building'}: ${state.message || ''}`;
    else if (state.status === 'error') text = `Last update failed: ${state.message}`;
    else if (state.status === 'done' && state.message) text = state.message;
    el.hidden = !text;
    el.textContent = text;
  }
  if (active && !_strataBuildInterval) {
    _strataBuildInterval = setInterval(pollStrataBuild, 3000);
  }
}

// A reply from the images node, which may be a peer on an older llamaMan: a
// 404/405 there is its HTML error page, not JSON - say what it means.
async function imagesNodeJson(res) {
  if (res && (res.status === 404 || res.status === 405)
      && !(res.headers.get('content-type') || '').includes('application/json')) {
    const name = (typeof nodeNameById === 'function' && nodeNameById(getImagesNode())) || 'This node';
    return { error: `${name} runs an older llamaMan without this feature - update it to use this` };
  }
  return readApiResponse(res);
}

async function pollStrataBuild() {
  try {
    const res = await nodeFetch(getImagesNode(), '/api/images/strata/status');
    if (!res || !res.ok) return;
    const state = await imagesNodeJson(res);
    showStrataBuildState(state);
    if (state.status === 'fetching' || state.status === 'building') return;
    clearInterval(_strataBuildInterval);
    _strataBuildInterval = null;
    if (state.status === 'done') toast(state.message || 'Strata image updated', 'success');
    else if (state.status === 'error') toast(`Strata update failed: ${state.message}`, 'error');
    await loadImages();
  } catch (e) { /* ignore */ }
}

async function startStrataBuild() {
  const ok = await showConfirm('Build Strata image',
    'Download the latest Strata repository (if newer) and build the image on this node? This can take a long time.');
  if (!ok) return;
  try {
    const res = await nodeFetch(getImagesNode(), '/api/images/strata/build', { method: 'POST' });
    const data = await imagesNodeJson(res);
    if (!res.ok) {
      toast(`Strata build failed: ${data.error}`, 'error');
      return;
    }
    toast('Strata update started', 'info');
    showStrataBuildState({ status: 'fetching', message: 'Checking for updates' });
  } catch (e) {
    toast('Error starting Strata build: ' + e.message, 'error');
  }
}

async function deleteStrataBuild() {
  const ok = await showConfirm('Delete built Strata image',
    'Delete the image built from the repository and the downloaded repository on this node? Pulled Strata images are kept.');
  if (!ok) return;
  try {
    const res = await nodeFetch(getImagesNode(), '/api/images/strata/build', { method: 'DELETE' });
    const data = await imagesNodeJson(res);
    if (!res.ok) {
      toast(`Delete failed: ${data.error}`, 'error');
      return;
    }
    toast('Built Strata image and repository deleted', 'success');
    await loadImages();
  } catch (e) {
    toast('Error deleting the Strata build: ' + e.message, 'error');
  }
}

function strataCleanupBytes(n) {
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let i = 0;
  n = Number(n) || 0;
  while (n >= 1024 && i < units.length - 1) { n /= 1024; i++; }
  return `${n.toFixed(i === 0 ? 0 : 1)} ${units[i]}`;
}

function showStrataCleanupPlan(plan) {
  const el = document.getElementById('strata-cleanup-status');
  const apply = document.getElementById('btn-strata-cleanup-apply');
  const items = plan.items || [];
  if (apply) {
    apply.hidden = plan.applied || !items.length;
    const label = document.getElementById('strata-cleanup-apply-label');
    if (label) label.textContent = `Remove ${strataCleanupBytes(plan.bytes)}`;
  }
  if (!el) return;
  let html;
  if (plan.applied) {
    html = `Removed ${strataCleanupBytes(plan.bytes)}` + (plan.tags.length ? ` (${plan.tags.map(escHtml).join(', ')})` : '') + '.';
  } else if (!items.length) {
    html = 'Nothing to remove: every Strata setup on this node belongs to a model in the library.';
  } else {
    html = `${items.length} item${items.length === 1 ? '' : 's'}, ${strataCleanupBytes(plan.bytes)}`
      + (plan.tags.length ? ` for ${plan.tags.map(escHtml).join(', ')}` : '') + ':<ul>'
      + items.map(i => `<li><code>${escHtml(i.path)}</code> ${strataCleanupBytes(i.bytes)}</li>`).join('') + '</ul>';
  }
  if ((plan.errors || []).length) {
    html += '<br>Could not remove:<ul>' + plan.errors.map(e => `<li>${escHtml(e)}</li>`).join('') + '</ul>';
  }
  el.innerHTML = html;
  el.hidden = false;
}

async function strataCleanup(apply) {
  const scan = document.getElementById('btn-strata-cleanup-scan');
  const applyBtn = document.getElementById('btn-strata-cleanup-apply');
  if (apply) {
    const ok = await showConfirm('Remove unused Strata data',
      'Delete the listed Strata packs, run configs and shared files on this node? A model downloaded again later is prepared again from scratch.');
    if (!ok) return;
  }
  [scan, applyBtn].forEach(b => { if (b) b.disabled = true; });
  try {
    const res = await nodeFetch(getImagesNode(), '/api/engines/strata/cleanup', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ apply }),
    });
    const data = await imagesNodeJson(res);
    if (!res.ok) {
      toast(`Strata data: ${data.error}`, 'error');
      return;
    }
    showStrataCleanupPlan(data);
    if (apply) toast(`Removed ${strataCleanupBytes(data.bytes)} of Strata data`, (data.errors || []).length ? 'error' : 'success');
  } catch (e) {
    toast('Error checking Strata data: ' + e.message, 'error');
  } finally {
    [scan, applyBtn].forEach(b => { if (b) b.disabled = false; });
  }
}

async function saveStrataImageSettings() {
  const auto = document.getElementById('s-strata-auto-update');
  const interval = document.getElementById('s-strata-update-interval');
  if (!auto || !interval) return;
  try {
    const res = await nodeFetch(getImagesNode(), '/api/images/settings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        strata_auto_update_enabled: auto.checked,
        strata_auto_update_interval_hours: parseInt(interval.value) || 24,
      }),
    });
    if (!res || !res.ok) toast('Could not save the auto-update setting', 'error');
  } catch (e) {
    toast('Error saving Strata image settings: ' + e.message, 'error');
  }
}

const btnStrataBuild = document.getElementById('btn-strata-build');
if (btnStrataBuild) btnStrataBuild.addEventListener('click', startStrataBuild);
const btnStrataBuildDelete = document.getElementById('btn-strata-build-delete');
if (btnStrataBuildDelete) btnStrataBuildDelete.addEventListener('click', deleteStrataBuild);
const btnStrataCleanupScan = document.getElementById('btn-strata-cleanup-scan');
if (btnStrataCleanupScan) btnStrataCleanupScan.addEventListener('click', () => strataCleanup(false));
const btnStrataCleanupApply = document.getElementById('btn-strata-cleanup-apply');
if (btnStrataCleanupApply) btnStrataCleanupApply.addEventListener('click', () => strataCleanup(true));
const btnSaveStrataImageSettings = document.getElementById('btn-save-strata-image-settings');
if (btnSaveStrataImageSettings) btnSaveStrataImageSettings.addEventListener('click', saveStrataImageSettings);

// Strata's own add row.
const btnStrataPullByName = document.getElementById('btn-strata-pull-by-name');
if (btnStrataPullByName) btnStrataPullByName.addEventListener('click', () => {
  const input = document.getElementById('strata-pull-name');
  const name = input ? input.value.trim() : '';
  if (!name) { toast('Enter an image name first', 'error'); return; }
  triggerImagePull(name, 'strata');
  if (input) input.value = '';
});
document.getElementById('strata-pull-name')?.addEventListener('keydown', (e) => {
  if (e.key === 'Enter') {
    e.preventDefault();
    document.getElementById('btn-strata-pull-by-name')?.click();
  }
});

// Strata's part of the shared launch form (static/js/engines.js).
registerEngineUi('strata', {
  onSelect() {
    document.getElementById('f-ctx-size')?.setAttribute('list', 'strata-context-options');
    refreshStrataSection();
  },
  onFormChange: updateStrataModelsButton,
  refresh: refreshStrataSection,
  applyPreset: applyStrataPresetToLaunchForm,
  readLaunchForm: readStrataLaunchForm,
  // Strata has no mmproj: its Image Input select is the gate.
  imageInput() {
    return { enabled: (document.getElementById('f-strata-vision')?.value || 'no') !== 'no' };
  },
  // Layer Split is its only placement knob, and only across 2+ GPUs.
  onGpuState({ splitMeaningful }) {
    const lsInput = document.getElementById('f-strata-layer-split');
    const lsGroup = document.getElementById('f-strata-layer-split-group');
    if (lsInput) lsInput.disabled = !splitMeaningful;
    if (lsGroup) lsGroup.classList.toggle('gpu-field-disabled', !splitMeaningful);
  },
  gpuHint(visibleCount) {
    if (visibleCount === 0) return 'No GPUs detected on the target node.';
    return visibleCount === 1 ? 'Strata places the model on this GPU and RAM itself.' : '';
  },
  // Its own cards in the Docker Images tab.
  images: renderStrataImages,
});
