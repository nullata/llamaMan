// Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

// -------------------------------------------------------------------------
// Model metadata & GPU layer suggestion state
// -------------------------------------------------------------------------
let currentModelMeta = null;  // last fetched GGUF architecture metadata
let _gpuCache = {};           // nodeId -> cached GPU info array
let _gpuVendorCache = {};     // nodeId -> vendor string ("cuda"|"rocm"|"intel"|null)
let _gpuCacheTs = {};         // nodeId -> timestamp of last cache fill
let _suggestionTimer = null;  // debounce handle
let _loadedPreset = null;     // last preset loaded into the form (for per-node hardware)
let _loadedPresetPath = null;

// Cluster-aware helpers (cluster.js loads after this file, so resolve at call time).
function _launchNode() {
  return (typeof getLaunchNode === 'function') ? getLaunchNode() : null;
}
function _nf(nodeId, path, opts) {
  return (typeof nodeFetch === 'function') ? nodeFetch(nodeId, path, opts) : apiFetch(path, opts);
}

// Approximate effective bits-per-weight for common GGUF quant types
const QUANT_BITS = {
  'F32': 32, 'F16': 16, 'BF16': 16,
  'Q8_0': 8,
  'Q6_K': 6.5,
  'Q5_K_M': 5.5, 'Q5_K_S': 5.5, 'Q5_K_L': 5.5, 'Q5_K': 5.5,
  'Q5_0': 5.0,   'Q5_1': 5.3,
  'Q4_K_M': 4.5, 'Q4_K_S': 4.25, 'Q4_K': 4.5,
  'Q4_0': 4.0,   'Q4_1': 4.3,
  'Q3_K_L': 3.6, 'Q3_K_M': 3.35, 'Q3_K_S': 3.0, 'Q3_K': 3.35,
  'Q2_K': 2.6,
  'IQ4_XS': 4.25, 'IQ4_NL': 4.5,
  'IQ3_XS': 3.3,  'IQ3_XXS': 3.06,
  'IQ2_XS': 2.31, 'IQ2_XXS': 2.06, 'IQ2_S': 2.5,
  'IQ1_S': 1.56,  'IQ1_M': 1.75,
};

async function fetchGpuInfoCached(nodeId) {
  const key = nodeId || 'local';
  const now = Date.now();
  if (_gpuCache[key] && now - (_gpuCacheTs[key] || 0) < 15000) return _gpuCache[key];
  try {
    const res = await _nf(nodeId, '/api/gpu-info');
    if (res && res.ok) {
      const data = await res.json();
      _gpuCache[key] = data.gpus || [];
      _gpuVendorCache[key] = data.vendor || null;
      _gpuCacheTs[key] = now;
    }
  } catch (e) { /* ignore */ }
  return _gpuCache[key] || [];
}

// Vendor is populated by fetchGpuInfoCached above; this helper just reads the
// side-cache so callers don't need to await. Returns null if we haven't polled
// yet - callers should decide how to behave in that transient state (we err on
// the side of "enable everything" so the section isn't locked open on load).
function cachedGpuVendor(nodeId) {
  const key = nodeId || 'local';
  return _gpuVendorCache[key] || null;
}

/**
 * Estimate max transformer layers that fit in gpuFreeMb of VRAM.
 *
 * formula:
 *   layer_size    = params_per_layer * bits_per_weight / 8
 *   kv_per_layer  = 2 * n_kv_heads * head_dim * ctx_len * 2  (fp16)
 *   budget        = vram_free - overhead - non_layer_weights
 *   max_layers    = floor(budget / (layer_size + kv_per_layer))
 *
 * Dividing by (layer_size + kv_per_layer) avoids the circular dependency that
 * arises when subtracting total KV cache upfront: only GPU-resident layers'
 * KV cache actually lives in VRAM, so KV is a per-layer cost, not a fixed one.
 */
function calcMaxGpuLayers(meta, gpuFreeMb, ctxSize) {
  const { block_count, embedding_length, feed_forward_length, head_count, head_count_kv, quant } = meta;
  if (!block_count || !embedding_length || !feed_forward_length || !head_count) return null;

  const nKvHeads = head_count_kv || head_count;
  const headDim = Math.floor(embedding_length / head_count);
  const vocabSize = meta.vocab_size || 32000;
  const bitsPerWeight = QUANT_BITS[quant] ?? 4.5;

  // Per-layer weight params: Q + K + V + O attention projections + SwiGLU FFN (gate/up/down) + layer norms
  const attnParams = 2 * embedding_length * embedding_length
                   + 2 * nKvHeads * headDim * embedding_length;
  const ffnParams  = 3 * embedding_length * feed_forward_length;
  const normParams = 4 * embedding_length;  // negligible but included
  const layerSizeBytes = (attnParams + ffnParams + normParams) * bitsPerWeight / 8;

  // Non-layer weights: token embeddings + lm_head, assumed fp16
  const nonLayerBytes = 2 * vocabSize * embedding_length * 2;

  // KV cache per layer (fp16): only GPU-resident layers consume GPU VRAM,
  // so treat it as a per-layer cost alongside weight bytes (avoids circular dependency).
  const kvPerLayerBytes = 2 * nKvHeads * headDim * ctxSize * 2;

  // CUDA context + llama.cpp buffer overhead
  const OVERHEAD_BYTES = 512 * 1024 * 1024;

  // budget = vram_free - fixed costs; then divide by per-layer cost (weights + kv)
  const budget = gpuFreeMb * 1048576 - OVERHEAD_BYTES - nonLayerBytes;
  if (budget <= 0) return 0;
  return Math.max(0, Math.min(Math.floor(budget / (layerSizeBytes + kvPerLayerBytes)), block_count));
}

async function updateGpuLayersSuggestion() {
  const el = document.getElementById('gpu-layers-suggestion');
  if (!el) return;
  if (!currentModelMeta || !currentModelMeta.block_count) {
    el.textContent = '';
    el.classList.remove('text-success');
    return;
  }

  const ctxSize = parseInt(document.getElementById('f-ctx-size').value) || 4096;
  const gpuDevicesRaw = (document.getElementById('f-gpu-devices').value || '').trim();
  const gpus = await fetchGpuInfoCached(_launchNode());
  if (!gpus.length) {
    el.textContent = '';
    el.classList.remove('text-success');
    return;
  }

  // Determine which GPUs are active: the instance's own GPU Devices, else
  // the node's "GPUs instances may use" (excluded GPUs never reach the
  // container, so their VRAM can't hold layers - #196).
  let activeGpus;
  if (gpuDevicesRaw) {
    const indices = gpuDevicesRaw.split(',').map(s => parseInt(s.trim())).filter(n => !isNaN(n));
    activeGpus = gpus.filter(g => indices.includes(g.index));
  } else {
    activeGpus = gpus.filter(g => !g.excluded);
  }
  if (!activeGpus.length) {
    el.textContent = '';
    el.classList.remove('text-success');
    return;
  }

  // For multi-GPU: llama.cpp distributes layers, so sum free VRAM
  const totalFreeMb = activeGpus.reduce((s, g) => s + g.memory_free_mb, 0);
  const maxLayers = calcMaxGpuLayers(currentModelMeta, totalFreeMb, ctxSize);
  if (maxLayers === null) {
    el.textContent = '';
    el.classList.remove('text-success');
    return;
  }

  const freeGb = (totalFreeMb / 1024).toFixed(1);
  const allFit = maxLayers >= currentModelMeta.block_count;
  const gpuLabel = activeGpus.length === 1
    ? `GPU ${activeGpus[0].index}`
    : `${activeGpus.length} GPUs`;

  el.textContent = `Suggested ≤${maxLayers} layers (${gpuLabel}, ${freeGb} GB free)${allFit ? ' - full offload fits' : ''}`;
  el.classList.toggle('text-success', allFit);
}

function scheduleSuggestionUpdate() {
  clearTimeout(_suggestionTimer);
  _suggestionTimer = setTimeout(updateGpuLayersSuggestion, 300);
}

// -------------------------------------------------------------------------
// Model metadata (favorites, notes) - stored in presets
// -------------------------------------------------------------------------
let allPresets = {};  // model_path -> preset object (loaded once, kept in sync)

async function loadAllPresets() {
  try {
    const res = await apiFetch('/api/presets');
    if (res && res.ok) allPresets = await res.json();
  } catch (e) { /* ignore */ }
}

function isModelFavorited(modelPath) {
  return !!(allPresets[modelPath] && allPresets[modelPath].favorite);
}

function getModelNote(modelPath) {
  return (allPresets[modelPath] && allPresets[modelPath].note) || '';
}

async function toggleFavorite(modelPath) {
  const newVal = !isModelFavorited(modelPath);
  if (!allPresets[modelPath]) allPresets[modelPath] = {};
  allPresets[modelPath].favorite = newVal;
  try {
    await apiFetch(`/api/presets${encodePathForUrl(modelPath)}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ favorite: newVal }),
    });
  } catch (e) { /* ignore */ }
  return newVal;
}

function getModelPrettyName(modelPath) {
  return (allPresets[modelPath] && allPresets[modelPath].pretty_name) || '';
}

// Unlike note/favorite this can be rejected server-side (uniqueness, clashes
// with a filename or cluster queue group), so it reports failure and reverts
// the local copy instead of silently swallowing the error.
async function saveModelPrettyName(modelPath, prettyName) {
  const previous = getModelPrettyName(modelPath);
  if (previous === prettyName) return true;
  try {
    const res = await apiFetch(`/api/presets${encodePathForUrl(modelPath)}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ pretty_name: prettyName }),
    });
    if (!res.ok) {
      let msg = 'Could not save display name';
      try { msg = (await res.json()).error || msg; } catch (e) { /* keep default */ }
      toast(msg, 'error');
      const field = document.getElementById('f-pretty-name');
      if (field) field.value = previous;
      return false;
    }
  } catch (e) {
    toast('Could not save display name', 'error');
    return false;
  }
  if (!allPresets[modelPath]) allPresets[modelPath] = {};
  allPresets[modelPath].pretty_name = prettyName;
  renderModels();
  return true;
}

async function saveModelNote(modelPath, note) {
  if (!allPresets[modelPath]) allPresets[modelPath] = {};
  allPresets[modelPath].note = note;
  try {
    await apiFetch(`/api/presets${encodePathForUrl(modelPath)}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ note }),
    });
  } catch (e) { /* ignore */ }
}

// -------------------------------------------------------------------------
// Model Library
// -------------------------------------------------------------------------
async function loadModels() {
  const list = document.getElementById('model-list');
  try {
    await loadAllPresets();
    const res = await apiFetch('/api/models');
    allModels = await res.json();
    renderModels();
    populateSpecDraftModelOptions();
    populateMmprojModelOptions();
  } catch (e) {
    list.innerHTML = '<div id="model-empty">Error loading models</div>';
  }
}

// Build the present (launchable) and ghost (available on other nodes) model
// lists for the current launch Target node. Outside cluster mode this is just
// the local models with no ghosts.
// Multipart GGUFs (name-00001-of-00003.gguf ...) are one model: llama.cpp
// loads them from the first part. List them once, at the first part's path,
// with the parts' total size; `_parts` holds every part's path.
const SHARD_RE = /^(.*)-(\d{5})-of-(\d{5})\.gguf$/i;

function _fmtModelSize(bytes) {
  if (!bytes) return '0 B';
  const u = ['B', 'KB', 'MB', 'GB', 'TB'];
  let i = 0; let n = bytes;
  while (n >= 1024 && i < u.length - 1) { n /= 1024; i++; }
  return `${n.toFixed(i >= 3 ? 1 : 0)} ${u[i]}`;
}

function collapseShards(models) {
  const groups = new Map();
  const out = [];
  (models || []).forEach(m => {
    const file = (m.path || '').split('/').pop();
    const mm = SHARD_RE.exec(file);
    if (!mm) { out.push(m); return; }
    const key = `${m.path.slice(0, m.path.length - file.length)}${mm[1]}|${mm[3]}`;
    let g = groups.get(key);
    if (!g) {
      g = { parts: [], total: parseInt(mm[3], 10), first: null, base: m };
      groups.set(key, g);
      out.push(g);
    }
    g.parts.push(m);
    if (mm[2] === '00001') g.first = m;
  });
  return out.map(x => {
    if (!x.parts) return x;
    const lead = x.first || x.parts.slice().sort((a, b) => a.path.localeCompare(b.path))[0];
    const size = x.parts.reduce((s, p) => s + (p.size_bytes || 0), 0);
    return {
      ...lead,
      name: lead.name.replace(/-\d{5}-of-\d{5}$/i, ''),
      size_bytes: size,
      size_display: _fmtModelSize(size),
      _parts: x.parts.map(p => p.path).sort(),
      _partsTotal: x.total,
      _incomplete: x.parts.length < x.total || !x.first,
    };
  });
}

function _modelSets() {
  const sets = _rawModelSets();
  return { present: collapseShards(sets.present), ghost: collapseShards(sets.ghost) };
}

function _rawModelSets() {
  const cs = window.clusterState;
  if (!(cs && cs.enabled)) return { present: allModels, ghost: [] };

  const target = _launchNode();
  const targetNode = (cs.nodes || []).find(n => n.node_id === target);
  const present = (target === cs.self_id)
    ? allModels
    : ((targetNode && targetNode.snapshot && targetNode.snapshot.models) || []);

  // An archived model isn't launchable here, so it doesn't hide a peer's copy.
  const presentKeys = new Set(present.filter(m => !m.archived).map(m => m.name.toLowerCase()));
  const ghostMap = {};
  (cs.nodes || []).forEach(n => {
    if (n.node_id === target) return;
    ((n.snapshot && n.snapshot.models) || []).forEach(m => {
      if (m.archived) return;   // restored on its own node, never pulled from it
      const key = m.name.toLowerCase();
      if (presentKeys.has(key)) return;
      if (!ghostMap[key]) ghostMap[key] = { ...m, _onNodes: [] };
      ghostMap[key]._onNodes.push(n.node_name);
    });
  });
  return { present, ghost: Object.values(ghostMap) };
}

// -------------------------------------------------------------------------
// mmproj pairing (core/mmproj_pairing.py)
// -------------------------------------------------------------------------
// Names that more than one file shares; their source repo is shown.
function duplicateNames(models) {
  const seen = new Set();
  const dupes = new Set();
  models.forEach(m => {
    const key = m.name.toLowerCase();
    (seen.has(key) ? dupes : seen).add(key);
  });
  return dupes;
}

// Move each paired projector to just below the first listed model it serves.
function groupProjectors(models) {
  const listed = new Set(models.filter(m => !m.is_mmproj).map(m => m.path));
  const under = {};
  const rest = [];
  models.forEach(m => {
    const owner = m.is_mmproj && models.find(x => listed.has(x.path) && (m.paired_models || []).includes(x.path));
    if (owner) (under[owner.path] = under[owner.path] || []).push(m);
    else rest.push(m);
  });
  return rest.flatMap(m => [m, ...(under[m.path] || [])]);
}

function mmprojPairHtml(proj, models) {
  const option = (value, label, selected) =>
    `<option value="${escHtml(value)}"${selected ? ' selected' : ''}>${escHtml(label)}</option>`;
  const auto = proj.pairing === 'auto'
    ? (proj.paired_models.length ? 'Automatic (same repository)' : 'Automatic (no match)')
    : 'Automatic';
  const targets = models
    .filter(m => m.type === 'gguf' && !m.is_mmproj && !m.is_ple && !m.archived && !m.engine_only)
    .sort((a, b) => a.name.localeCompare(b.name));
  return `<label class="mmproj-pair">Pair with
    <select>
      ${option('', auto, proj.pairing === 'auto')}
      ${option('none', 'No model', proj.pairing === 'none')}
      ${targets.map(m => option(m.path, m.repo_id ? `${m.name} (${m.repo_id})` : m.name,
                                proj.pair_target === m.path)).join('')}
    </select></label>`;
}

async function saveMmprojPair(path, choice) {
  try {
    // A peer node's files are paired through that node, which lists them.
    const res = await _nf(_launchNode(), `/api/presets${encodePathForUrl(path)}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mmproj_pair: choice }),
    });
    if (!res || !res.ok) throw new Error('save failed');
  } catch (e) {
    toast('Could not save the pairing', 'error');
  }
  // A peer's list comes from its cluster snapshot, which it has just republished.
  if (typeof loadClusterNodes === 'function') await loadClusterNodes();
  await loadModels();
}

// The launcher's library (left pane): models grouped by source repository.
// A repository with several quants is one expandable row; projectors aren't
// listed (they aren't launched - a vision model shows an eye, and its paired
// projector fills in on select); archived models are on the Models page.
const _expandedRepos = new Set();

function _libGroupKey(m) {
  return m.repo_id ? `repo:${m.repo_id}` : `file:${m.path}`;
}

function _libRowHtml(m, opts = {}) {
  const fav = isModelFavorited(m.path);
  const pretty = getModelPrettyName(m.path);
  const vision = (m.mmproj_paths || []).length
    ? '<i class="fa-solid fa-eye lm-vision" title="Has a paired vision projector"></i>' : '';
  const engineTags = modelEngineTags(knownEngines, m)
    .map(n => `<span class="lm-engine">${escHtml(engineLabelOf(n))}</span>`).join('');
  const parts = m._parts ? `<span class="lm-parts" title="${escHtml(m._parts.map(p => p.split('/').pop()).join('\n'))}">${m._parts.length} parts${m._incomplete ? ' · incomplete' : ''}</span>` : '';
  const title = opts.child
    ? `<span class="lm-quant">${escHtml(m.quant || m.name)}</span>${pretty ? `<span class="lm-sub">${escHtml(pretty)}</span>` : ''}`
    : `<span class="lm-name">${escHtml(pretty || m.name)}</span>${m.quant ? `<span class="lm-quant-pill">${escHtml(m.quant)}</span>` : ''}`;
  return `<div class="model-item lm-row${opts.child ? ' lm-child' : ''}${m.path === selectedModelPath ? ' selected' : ''}" data-path="${escHtml(m.path)}" role="button" tabindex="0">
    <button type="button" class="lm-star${fav ? ' is-on' : ''}" data-star="${escHtml(m.path)}" title="Toggle favorite" aria-label="Toggle favorite"><i class="fa-${fav ? 'solid' : 'regular'} fa-star"></i></button>
    <span class="lm-main">${title}</span>
    <span class="lm-meta">${vision}${engineTags}${parts}<span class="lm-size">${escHtml(m.size_display || '')}</span></span>
  </div>`;
}

function renderModels() {
  // The Models page lists the same data (library.js).
  if (typeof renderLibrary === 'function') renderLibrary();
  const list = document.getElementById('model-list');
  if (!list) return;
  const query = (document.getElementById('model-search')?.value || '').toLowerCase().trim();
  const words = query ? query.split(/\s+/) : [];
  const matches = (m) => !words.length || words.every(w =>
    `${m.name} ${getModelPrettyName(m.path)} ${m.path} ${m.quant || ''} ${m.repo_id || ''}`.toLowerCase().includes(w));

  const { present, ghost } = _modelSets();
  const launchable = present.filter(m => !m.archived && !m.is_mmproj && !m.is_ple);
  const shown = launchable.filter(matches);

  // Group by repository; groups and their quants sort favorites first.
  const groups = new Map();
  shown.forEach(m => {
    const k = _libGroupKey(m);
    if (!groups.has(k)) groups.set(k, []);
    groups.get(k).push(m);
  });
  const favFirst = (a, b) => (isModelFavorited(a.path) ? 0 : 1) - (isModelFavorited(b.path) ? 0 : 1);
  const ordered = [...groups.values()].map(ms => ms.sort((a, b) => favFirst(a, b)
    || (a.size_bytes || 0) - (b.size_bytes || 0)));
  ordered.sort((a, b) => (a.some(m => isModelFavorited(m.path)) ? 0 : 1) - (b.some(m => isModelFavorited(m.path)) ? 0 : 1)
    || (a[0].repo_id || a[0].name).localeCompare(b[0].repo_id || b[0].name));

  const ghostShown = ghost.filter(m => !m.is_mmproj && !m.is_ple && matches(m)).sort((a, b) => a.name.localeCompare(b.name));
  if (!ordered.length && !ghostShown.length) {
    list.innerHTML = `<div id="model-empty">${launchable.length || ghost.length ? 'No matches' : 'No models yet - download one from the Models page'}</div>`;
    return;
  }

  let html = ordered.map(ms => {
    if (ms.length === 1) return _libRowHtml(ms[0]);
    const key = _libGroupKey(ms[0]);
    const open = words.length > 0 || _expandedRepos.has(key) || ms.some(m => m.path === selectedModelPath);
    const repoName = (ms[0].repo_id || '').split('/').pop().replace(/-GGUF$/i, '');
    const owner = (ms[0].repo_id || '').split('/')[0];
    const vision = ms.some(m => (m.mmproj_paths || []).length)
      ? '<i class="fa-solid fa-eye lm-vision" title="Has a paired vision projector"></i>' : '';
    const fav = ms.some(m => isModelFavorited(m.path));
    return `<div class="lm-group${open ? ' is-open' : ''}">
      <button type="button" class="lm-group-head" data-group="${escHtml(key)}" aria-expanded="${open}">
        <i class="fa-solid fa-chevron-right lm-chev"></i>
        <span class="lm-main"><span class="lm-name">${escHtml(repoName)}</span><span class="lm-sub">${escHtml(owner)}</span></span>
        <span class="lm-meta">${fav ? '<i class="fa-solid fa-star lm-fav"></i>' : ''}${vision}<span class="lm-count">${ms.length} quants</span></span>
      </button>
      <div class="lm-children">${ms.map(m => _libRowHtml(m, { child: true })).join('')}</div>
    </div>`;
  }).join('');

  if (ghostShown.length) {
    const targetName = (typeof nodeNameById === 'function' && nodeNameById(_launchNode())) || 'this node';
    html += `<div class="lm-divider">On other nodes</div>` + ghostShown.map(m => `
      <div class="lm-row lm-ghost">
        <span class="lm-star"><i class="fa-solid fa-server"></i></span>
        <span class="lm-main"><span class="lm-name">${escHtml(m.name)}</span><span class="lm-sub">on ${escHtml((m._onNodes || []).join(', '))}</span></span>
        <span class="lm-meta"><span class="lm-size">${escHtml(m.size_display || '')}</span>
          <button type="button" class="ic-btn lm-ghost-dl" data-ghost="${escHtml(m.path)}" title="Download to ${escHtml(targetName)}" aria-label="Download to ${escHtml(targetName)}"><i class="fa-solid fa-download"></i></button></span>
      </div>`).join('');
  }
  list.innerHTML = html;
}

// One delegated handler for the launcher list (rows are re-rendered often).
(function bindLauncherList() {
  const list = document.getElementById('model-list');
  if (!list) return;
  list.addEventListener('click', async (e) => {
    const star = e.target.closest('[data-star]');
    if (star) {
      e.stopPropagation();
      await toggleFavorite(star.dataset.star);
      renderModels();
      updateLaunchFormStar();
      return;
    }
    const dl = e.target.closest('[data-ghost]');
    if (dl) {
      const m = (_modelSets().ghost || []).find(x => x.path === dl.dataset.ghost);
      if (m) ghostDownload(m);
      return;
    }
    const head = e.target.closest('.lm-group-head');
    if (head) {
      const key = head.dataset.group;
      if (_expandedRepos.has(key)) _expandedRepos.delete(key); else _expandedRepos.add(key);
      head.parentElement.classList.toggle('is-open');
      head.setAttribute('aria-expanded', head.parentElement.classList.contains('is-open'));
      return;
    }
    const row = e.target.closest('.model-item[data-path]');
    if (!row || e.detail > 1) return;  // a double-click must not select then deselect
    const m = (_modelSets().present || []).find(x => x.path === row.dataset.path);
    if (!m) return;
    // Clicking the live selection again clears it.
    const fieldPath = document.getElementById('f-model-path')?.value.trim();
    if (selectedModelPath === m.path && fieldPath === m.path && row.classList.contains('selected')) {
      deselectModel();
      return;
    }
    selectModel(m, row);
  });
  list.addEventListener('keydown', (e) => {
    if ((e.key === 'Enter' || e.key === ' ') && e.target.matches('.model-item[data-path]')) {
      e.preventDefault();
      e.target.click();
    }
  });
})();

// One-click: download a model that exists elsewhere onto the current Target
// node. Falls back to the download modal when the source has no known repo id.
async function ghostDownload(m) {
  const target = _launchNode();
  const targetName = (typeof nodeNameById === 'function' && nodeNameById(target)) || 'node';
  if (!m.repo_id) {
    if (typeof openDownloadModal === 'function') {
      openDownloadModal();
      const dn = document.getElementById('d-node');
      if (dn) dn.value = target;
      const repo = document.getElementById('d-repo-id');
      if (repo) repo.focus();
    }
    toast('No source repo recorded  fill in the download form', 'info');
    return;
  }
  const filename = (m.type === 'gguf' && m.path) ? m.path.split('/').pop() : '';
  try {
    const res = await _nf(target, '/api/downloads', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ repo_id: m.repo_id, filename }),
    });
    const data = await res.json();
    if (res.ok) {
      toast(`Downloading ${m.name} to ${targetName}`, 'success');
      if (typeof pollDownloads === 'function') pollDownloads();
    } else {
      toast(`Download failed: ${data.error}`, 'error');
    }
  } catch (e) {
    toast('Error starting download: ' + e.message, 'error');
  }
}

// Apply a preset dict to every field in the launch form.
//
// Two entry points: selectModel (when the user picks a model in the sidebar
// and its stored preset loads) and the Import Preset button in the launch
// modal. Extracting this out of selectModel means Import re-uses the exact
// same field-by-field application - defaults, legacy-value coercions, and
// dependent-state refreshes - rather than a divergent second copy that would
// silently rot as preset fields are added.
//
// Every field defaults to the value llama.cpp itself uses when the flag is
// absent, so a preset saved before a given field existed lands on the same
// zero-value behavior after this runs. Assumes `p` is a preset-shaped dict
// (same shape stored on disk / returned by /api/presets/<path>).
function applyPresetToLaunchForm(p) {
  if (!p || typeof p !== 'object') return;
  // Shared (cluster-wide) fields
  const ctxField = document.getElementById('f-ctx-size');
  if (p.ctx_size != null && ctxField) ctxField.value = p.ctx_size;
  document.getElementById('f-extra').value = p.extra_args || '';
  document.getElementById('f-spec-enabled').checked = !!p.spec_enabled;
  const specTypeSel = document.getElementById('f-spec-type');
  specTypeSel.value = p.spec_type || 'draft-mtp';
  if (!specTypeSel.value) specTypeSel.value = 'draft-mtp';  // preset names a type we don't offer
  document.getElementById('f-spec-draft-model').value = p.spec_draft_model || '';
  document.getElementById('f-spec-draft-n-max').value = p.spec_draft_n_max ?? '';
  // Advanced spec-decoding fields: null / undefined -> blank input, which
  // readLaunchForm will translate back to "don't send the key" so the
  // server preserves llama-server's own defaults.
  const nMinEl = document.getElementById('f-spec-draft-n-min');
  if (nMinEl) nMinEl.value = p.spec_draft_n_min ?? '';
  const pSplitEl = document.getElementById('f-spec-draft-p-split');
  if (pSplitEl) pSplitEl.value = p.spec_draft_p_split ?? '';
  const pMinEl = document.getElementById('f-spec-draft-p-min');
  if (pMinEl) pMinEl.value = p.spec_draft_p_min ?? '';
  document.getElementById('f-mmproj-enabled').checked = !!p.mmproj_enabled;
  document.getElementById('f-mmproj-path').value = p.mmproj_path || '';
  const pleEl = document.getElementById('f-ple-path');
  if (pleEl) pleEl.value = p.ple_path || '';
  // Offload defaults TRUE (llama.cpp's default): only an explicit
  // false unchecks it. undefined/null/missing (presets saved before
  // this field) must land checked, or the next save would write
  // mmproj_offload:false and silently disable GPU offload.
  const moEl = document.getElementById('f-mmproj-offload');
  if (moEl) moEl.checked = p.mmproj_offload !== false;
  const pdfIn = document.getElementById('f-pdf-input-enabled');
  if (pdfIn) pdfIn.checked = !!p.pdf_input_enabled;
  const pdfText = document.getElementById('f-pdf-extract-text-first');
  if (pdfText) pdfText.checked = !!p.pdf_extract_text_first;
  const pdfDpi = document.getElementById('f-pdf-dpi');
  if (pdfDpi) pdfDpi.value = p.pdf_dpi || 200;
  const pdfMax = document.getElementById('f-pdf-max-pages');
  if (pdfMax) pdfMax.value = p.pdf_max_pages || 20;
  document.getElementById('f-idle-timeout').value = p.idle_timeout_min || 0;
  document.getElementById('f-max-concurrent').value = p.max_concurrent || 0;
  document.getElementById('f-max-queue-depth').value = p.max_queue_depth || 200;
  document.getElementById('f-share-queue').checked = !!p.share_queue;
  const _gIn = document.getElementById('f-share-queue-group');
  if (_gIn) _gIn.value = p.share_queue_group || '';
  const _fbIn = document.getElementById('f-share-queue-fallback');
  if (_fbIn) _fbIn.checked = !!p.share_queue_fallback;
  if (typeof updateShareQueueClusterRow === 'function') updateShareQueueClusterRow();
  document.getElementById('f-auto-restart').checked = !!p.auto_restart_on_crash;
  document.getElementById('f-embedding-model').checked = !!p.embedding_model;
  // Presets saved before the toggle existed: Embedding Model was what excluded
  // a model from the cap, so it turns both on.
  document.getElementById('f-exclude-max-models').checked =
    'exclude_from_max_models' in p ? !!p.exclude_from_max_models : !!p.embedding_model;
  // Default on: presets saved before the toggle existed keep the web UI.
  const webuiEl = document.getElementById('f-webui-enabled');
  if (webuiEl) webuiEl.checked = p.webui_enabled !== false;
  document.getElementById('f-proxy-sampling-override-enabled').checked = !!p.proxy_sampling_override_enabled;
  document.getElementById('f-proxy-sampling-temperature').value = p.proxy_sampling_temperature ?? 0.8;
  document.getElementById('f-proxy-sampling-top-k').value = p.proxy_sampling_top_k ?? 40;
  document.getElementById('f-proxy-sampling-top-p').value = p.proxy_sampling_top_p ?? 0.95;
  document.getElementById('f-proxy-sampling-presence-penalty').value = p.proxy_sampling_presence_penalty ?? 0.0;
  document.getElementById('f-proxy-sampling-repeat-penalty').value = p.proxy_sampling_repeat_penalty ?? 0.0;
  // Flash Attention + KV cache types are shared across nodes (behavior
  // knobs, not topology) - restore them here alongside other shared fields.
  // flash_attn is llama.cpp's tri-state ('on'|'off'|'auto'); legacy presets
  // stored a bool, so coerce true -> 'on' / false -> 'off' and fall back to
  // 'auto' for anything else (missing, null, unknown string).
  const flashAttnEl = document.getElementById('f-flash-attn');
  if (flashAttnEl) {
    let fa = p.flash_attn;
    if (fa === true) fa = 'on';
    else if (fa === false) fa = 'off';
    else if (typeof fa === 'string') fa = fa.trim().toLowerCase();
    if (fa !== 'on' && fa !== 'off' && fa !== 'auto') fa = 'auto';
    flashAttnEl.value = fa;
  }
  const ctkEl = document.getElementById('f-cache-type-k');
  if (ctkEl) ctkEl.value = p.cache_type_k || 'f16';
  const ctvEl = document.getElementById('f-cache-type-v');
  if (ctvEl) ctvEl.value = p.cache_type_v || 'f16';
  // Reasoning format is a shared behavior knob (same tier as flash_attn /
  // cache types). Coerce unknown / missing to 'auto' so a preset saved
  // before this field existed lands on llama.cpp's own default.
  const rfEl = document.getElementById('f-reasoning-format');
  if (rfEl) {
    let rf = (typeof p.reasoning_format === 'string') ? p.reasoning_format.trim().toLowerCase() : '';
    if (!['auto', 'none', 'deepseek', 'deepseek-legacy'].includes(rf)) rf = 'auto';
    rfEl.value = rf;
  }
  // Thinking override (#142): '' passes the request's own choice through.
  // A preset from before #176 may hold Qwen4-35B-A3B's level as strata_effort.
  setThinkingLevel(p.thinking_override || p.strata_effort);
  // Token limit overrides: null/absent means inactive, so blank the input.
  const tbEl = document.getElementById('f-thinking-budget-override');
  if (tbEl) tbEl.value = (Number.isInteger(p.thinking_budget_tokens_override) && p.thinking_budget_tokens_override > 0) ? p.thinking_budget_tokens_override : '';
  const mtEl = document.getElementById('f-max-tokens-override');
  if (mtEl) mtEl.value = (Number.isInteger(p.max_tokens_override) && p.max_tokens_override > 0) ? p.max_tokens_override : '';
  const tlmEl = document.getElementById('f-token-limit-mode');
  if (tlmEl) tlmEl.value = p.token_limit_mode === 'cap' ? 'cap' : 'fill';
  // Load mode is a shared behavior knob (same tier as flash_attn /
  // reasoning_format). Coerce unknown / missing to 'auto' so a preset
  // saved before this field existed lands on llama.cpp's own default.
  const lmEl = document.getElementById('f-load-mode');
  if (lmEl) {
    let lm = (typeof p.load_mode === 'string') ? p.load_mode.trim().toLowerCase() : '';
    if (!['auto', 'none', 'mmap', 'mlock', 'mmap+mlock', 'dio'].includes(lm)) lm = 'auto';
    lmEl.value = lm;
  }
  // KV Unified: auto (no flag) unless the preset chose on or off.
  const kvuEl = document.getElementById('f-kv-unified');
  if (kvuEl) {
    const kvu = (typeof p.kv_unified === 'string') ? p.kv_unified.trim().toLowerCase() : '';
    kvuEl.value = ['on', 'off'].includes(kvu) ? kvu : 'auto';
  }
  const loopEl = document.getElementById('f-loop-count');
  if (loopEl) loopEl.value = p.loop_count || '';
  // Anti-Loop: DRY sampler + output loop detection. Both shared behavior
  // knobs; a preset saved before this feature has no keys, so we fall
  // back to disabled + llama.cpp/detector defaults exactly.
  const dryEnEl = document.getElementById('f-dry-enabled');
  if (dryEnEl) dryEnEl.checked = !!p.dry_enabled;
  const dryMulEl = document.getElementById('f-dry-multiplier');
  if (dryMulEl) dryMulEl.value = p.dry_multiplier ?? 0.8;
  const dryBaseEl = document.getElementById('f-dry-base');
  if (dryBaseEl) dryBaseEl.value = p.dry_base ?? 1.75;
  const dryAlEl = document.getElementById('f-dry-allowed-length');
  if (dryAlEl) dryAlEl.value = p.dry_allowed_length ?? 2;
  const dryPnEl = document.getElementById('f-dry-penalty-last-n');
  if (dryPnEl) dryPnEl.value = (p.dry_penalty_last_n == null) ? '' : p.dry_penalty_last_n;
  const ldEnEl = document.getElementById('f-loop-detect-enabled');
  if (ldEnEl) ldEnEl.checked = !!p.loop_detect_enabled;
  const ldChunkEl = document.getElementById('f-loop-detect-min-chunk-chars');
  if (ldChunkEl) ldChunkEl.value = p.loop_detect_min_chunk_chars ?? 200;
  const ldRepEl = document.getElementById('f-loop-detect-min-repetitions');
  if (ldRepEl) ldRepEl.value = p.loop_detect_min_repetitions ?? 3;
  const ldBufEl = document.getElementById('f-loop-detect-max-buffer-chars');
  if (ldBufEl) ldBufEl.value = p.loop_detect_max_buffer_chars ?? 8192;
  const ldTokEl = document.getElementById('f-loop-detect-scan-every-n-tokens');
  if (ldTokEl) ldTokEl.value = p.loop_detect_scan_every_n_tokens ?? 64;
  const ldIntEl = document.getElementById('f-loop-detect-scan-interval-s');
  if (ldIntEl) ldIntEl.value = p.loop_detect_scan_interval_s ?? 10;
  if (typeof updateAntiLoopState === 'function') updateAntiLoopState();
  document.getElementById('f-note').value = p.note || '';
  // Per-node hardware (base, overlaid with the selected node's override)
  applyPresetHardwareForNode(p, _launchNode());
  // Strata's fields first: updateMmprojState reads Image Input
  // (f-strata-vision) and clears the PDF toggles when it is off, so it must
  // see the preset's value, not the form's default.
  if (typeof applyStrataPresetToLaunchForm === 'function') applyStrataPresetToLaunchForm(p);
  if (typeof updateProxySamplingOverrideState === 'function') updateProxySamplingOverrideState();
  if (typeof updateSpecState === 'function') updateSpecState();
  if (typeof updateMmprojState === 'function') updateMmprojState();
  if (typeof updateGpuSettingsState === 'function') updateGpuSettingsState();
  if (typeof updateModelSettingsState === 'function') updateModelSettingsState();
}

let _selectSeq = 0;  // guards selectModel's awaits against a newer select/deselect

async function selectModel(model, el) {
  const seq = ++_selectSeq;
  document.querySelectorAll('.model-item').forEach(x => x.classList.remove('selected'));
  el.classList.add('selected');
  selectedModelPath = model.path;
  clearPrefilledMmproj();
  populateMmprojModelOptions();
  const pleEl = document.getElementById('f-ple-path');
  if (pleEl) pleEl.value = '';   // per model; a preset or the pairing refills it
  populatePleTableOptions();
  document.getElementById('f-loop-count').value = '';  // per model; a preset refills it
  document.getElementById('f-model-path').value = model.path;
  document.getElementById('f-note').value = getModelNote(model.path);
  const prettyField = document.getElementById('f-pretty-name');
  if (prettyField) prettyField.value = getModelPrettyName(model.path);
  updateLaunchFormRepoInfo(model);
  updateLaunchFormStar();
  const ctxField = document.getElementById('f-ctx-size');
  // No view jump here: the library is its own view now, and being yanked to
  // Launch on every click would make the list unusable. The form is filled
  // regardless (its DOM stays live), and the Configure / Quick Launch buttons
  // in the library header act on the selection.
  if (typeof updateQuickLaunchVisibility === 'function') updateQuickLaunchVisibility();
  updatePortSuggestion();
  if (ctxField) ctxField.value = '';
  // llama.cpp until the model's preset says otherwise; the Inference Engine
  // dropdown offers the engines this file can run on. Exception: the user
  // deliberately picked Strata (e.g. from the catalogue flow with nothing
  // selected) and this file can run on it - keep Strata instead of flipping.
  if (typeof applyEngineToLaunchForm === 'function') {
    const keepStrata = currentLaunchEngine() === 'strata'
      && !!(model.engine_models && model.engine_models.strata);
    // A file llama.cpp can't read (a .strata build) has one engine only.
    applyEngineToLaunchForm(model.engine_only || (keepStrata ? 'strata' : 'llamacpp'), model);
    if (typeof applyStrataPresetToLaunchForm === 'function') applyStrataPresetToLaunchForm({});
  }
  // Load preset if one exists
  _loadedPreset = null;
  _loadedPresetPath = null;
  try {
    const res = await apiFetch(`/api/presets${encodePathForUrl(model.path)}`);
    if (seq !== _selectSeq) return;  // a newer select/deselect superseded this one
    if (res.ok) {
      const p = await res.json();
      _loadedPreset = p;
      _loadedPresetPath = model.path;
      // The preset remembers the engine: show its fields before filling them.
      const presetEngine = model.engine_only || p.engine || 'llamacpp';
      if (typeof applyEngineToLaunchForm === 'function' && presetEngine !== currentLaunchEngine()) {
        applyEngineToLaunchForm(presetEngine, model);
      }
      applyPresetToLaunchForm(p);
      toast('Preset loaded', 'info');
    }
  } catch (e) { /* no preset, use defaults */ }
  if (seq !== _selectSeq) return;  // a newer select/deselect superseded this one
  prefillMmproj(model);
  prefillPleTable(model);
  if (typeof refreshStrataSection === 'function') refreshStrataSection();
  if (typeof updateQuickLaunchVisibility === 'function') updateQuickLaunchVisibility();
  // Detect layer count for model
  await updateGpuLayersTotal(model.path);
}

// Clicking the already-selected model clears the selection: the sidebar
// highlight goes away and the launch form returns to its no-model state
// (resetLaunchForm is the same path used when the Target node changes).
// With nothing selected the Inference Engine picker is free again - e.g.
// pick Strata and open its Models catalogue without first having a Strata
// model in the library.
function deselectModel() {
  _selectSeq++;  // supersede any in-flight selectModel fetch for this model
  document.querySelectorAll('.model-item').forEach(x => x.classList.remove('selected'));
  resetLaunchForm();
}

// Suggestions for the drafter field (MTP or DFlash): the GGUFs on the target node.
function populateSpecDraftModelOptions() {
  const dl = document.getElementById('spec-draft-model-options');
  if (!dl) return;
  const { present } = _modelSets();
  dl.innerHTML = '';
  present.filter(m => m.type === 'gguf' && !m.archived).forEach(m => {
    const opt = document.createElement('option');
    opt.value = m.path;
    opt.textContent = m.name;
    dl.appendChild(opt);
  });
}

// Suggestions for the MMPROJ field: the GGUFs on the target node, those paired
// with the selected model first, then other projectors.
function populateMmprojModelOptions() {
  const dl = document.getElementById('mmproj-model-options');
  if (!dl) return;
  const { present } = _modelSets();
  const selected = present.find(m => m.path === selectedModelPath);
  const paired = (selected && selected.mmproj_paths) || [];
  const rank = (m) => paired.includes(m.path) ? 0 : (m.is_mmproj ? 1 : 2);
  dl.innerHTML = '';
  present.filter(m => m.type === 'gguf' && !m.archived)
    .sort((a, b) => rank(a) - rank(b))
    .forEach(m => {
      const opt = document.createElement('option');
      opt.value = m.path;
      const from = m.repo_id ? ` (${m.repo_id})` : '';
      opt.textContent = `${rank(m) === 0 ? 'Paired: ' : ''}${m.name}${from}`;
      dl.appendChild(opt);
    });
}

// Suggestions for the PLE Table field: the PLE tables on the target node, the
// selected model's paired one first.
function populatePleTableOptions() {
  const dl = document.getElementById('ple-table-options');
  if (!dl) return;
  const { present } = _modelSets();
  const selected = present.find(m => m.path === selectedModelPath);
  const paired = (selected && selected.ple_path) || '';
  dl.innerHTML = '';
  present.filter(m => m.is_ple && !m.archived)
    .sort((a, b) => (a.path === paired ? 0 : 1) - (b.path === paired ? 0 : 1))
    .forEach(m => {
      const opt = document.createElement('option');
      opt.value = m.path;
      opt.textContent = `${m.path === paired ? 'Paired: ' : ''}${m.name}${m.repo_id ? ` (${m.repo_id})` : ''}`;
      dl.appendChild(opt);
    });
}

// A model missing a part gets its paired table (core/ple_pairing.py), unless
// its preset has its own choice - "" included, so a cleared field stays clear.
function prefillPleTable(model) {
  const input = document.getElementById('f-ple-path');
  if (!input || !model.ple_path) return;
  if (_loadedPresetPath === model.path && _loadedPreset && 'ple_path' in _loadedPreset
      && _loadedPreset.ple_path !== null) return;
  input.value = model.ple_path;
}

// The path prefillMmproj last wrote, so it doesn't follow the user to the next model.
let _prefilledMmproj = '';

function clearPrefilledMmproj() {
  const input = document.getElementById('f-mmproj-path');
  if (input && _prefilledMmproj && input.value === _prefilledMmproj) input.value = '';
  _prefilledMmproj = '';
}

// Exactly one paired projector: fill it in (image input stays as it was). A
// preset with its own path wins.
function prefillMmproj(model) {
  const input = document.getElementById('f-mmproj-path');
  const paired = model.mmproj_paths || [];
  if (!input || paired.length !== 1) return;
  if (_loadedPresetPath === model.path && _loadedPreset && _loadedPreset.mmproj_path) return;
  input.value = _prefilledMmproj = paired[0];
}

// Populate the launch Docker-image dropdown from the target node's images,
// preserving the current pick and defaulting to that node's configured image.
async function populateLaunchImageSelect() {
  const sel = document.getElementById('f-image');
  if (!sel) return;
  if (typeof currentLaunchEngine === 'function' && currentLaunchEngine() !== 'llamacpp') {
    await populateEngineImageSelect();
    return;
  }
  const want = sel.value;  // preserve an explicit pick across refreshes
  try {
    const res = await _nf(_launchNode(), '/api/images');
    if (!res || !res.ok) return;
    const data = await res.json();
    const imgs = data.images || [];
    sel.innerHTML = '';
    imgs.forEach(img => {
      const opt = document.createElement('option');
      opt.value = img.name;
      const tags = [];
      if (img.name === data.current_image) tags.push('default');
      if (!img.present) tags.push('not pulled');
      opt.textContent = img.name + (tags.length ? `  (${tags.join(', ')})` : '');
      sel.appendChild(opt);
    });
    if (imgs.some(i => i.name === want)) sel.value = want;
    else if (data.current_image) sel.value = data.current_image;
  } catch (e) { /* ignore */ }
}

// Fill the hardware fields from a preset's base, overlaid with one node's
// override block (cluster mode). The shared fields are handled by the caller.
function applyPresetHardwareForNode(p, nodeId) {
  if (!p) return;
  const ov = (nodeId && p.node_overrides && p.node_overrides[nodeId]) || {};
  const val = (k) => (ov[k] !== undefined && ov[k] !== null) ? ov[k] : p[k];
  const layers = val('n_gpu_layers');
  if (layers != null) document.getElementById('f-gpu-layers').value = layers;
  const moeLayers = val('n_cpu_moe_layers');
  const moeEl = document.getElementById('f-n-cpu-moe');
  if (moeEl) moeEl.value = (moeLayers != null) ? moeLayers : 0;
  document.getElementById('f-threads').value = val('threads') || '';
  const tbEl = document.getElementById('f-threads-batch');
  if (tbEl) tbEl.value = val('threads_batch') || '';
  document.getElementById('f-memory-limit').value = val('memory_limit') || '';
  document.getElementById('f-parallel').value = val('parallel') || '';
  const bEl = document.getElementById('f-batch-size');
  if (bEl) bEl.value = val('batch_size') || '';
  const ubEl = document.getElementById('f-ubatch-size');
  if (ubEl) ubEl.value = val('ubatch_size') || '';
  document.getElementById('f-gpu-devices').value = val('gpu_devices') || '';
  // Backfill an empty split_mode (pre-feature presets, or a preset saved
  // before the dropdown had a real 'none' option) to 'layer' - that's
  // llama.cpp's default when no --split-mode flag is passed, so the
  // effective behavior is unchanged.
  const splitModeEl = document.getElementById('f-split-mode');
  if (splitModeEl) splitModeEl.value = val('split_mode') || 'layer';
  const tensorSplitEl = document.getElementById('f-tensor-split');
  if (tensorSplitEl) tensorSplitEl.value = val('tensor_split') || '';
  if (typeof updateGpuSettingsState === 'function') updateGpuSettingsState();
}

// Reset the launch form to a "no model selected" state. Used when switching
// the Target node: the new node's model library and presets are independent,
// so carrying over the previous node's fields (model path, ctx_size, share
// queue, sampling overrides, ...) is misleading - the user almost always has
// to pick a model on the new node anyway. We preserve only the node and image
// selects (the image select is repopulated by onLaunchNodeChanged immediately
// after). form.reset() clears values to their HTML defaults and unchecks
// checkboxes; we then clear the JS-side cached preset/model state so the next
// model selection starts clean.
function resetLaunchForm() {
  const form = document.getElementById('launch-form');
  if (!form) return;
  const node = document.getElementById('f-node')?.value;
  form.reset();
  if (node) {
    const sel = document.getElementById('f-node');
    if (sel) sel.value = node;
  }
  selectedModelPath = null;
  _loadedPreset = null;
  _loadedPresetPath = null;
  currentModelMeta = null;
  if (typeof applyEngineToLaunchForm === 'function') applyEngineToLaunchForm('llamacpp', null);
  // form.reset() doesn't fire change events, so the share-queue cluster row
  // (which hides + clears its inputs on toggle-off) needs a manual nudge.
  if (typeof updateShareQueueClusterRow === 'function') updateShareQueueClusterRow();
  if (typeof updateLaunchFormRepoInfo === 'function') updateLaunchFormRepoInfo(null);
  if (typeof updateLaunchFormStar === 'function') updateLaunchFormStar();
  const total = document.getElementById('gpu-layers-total');
  if (total) total.textContent = '';
  const sugg = document.getElementById('gpu-layers-suggestion');
  if (sugg) { sugg.textContent = ''; sugg.classList.remove('text-success'); }
  if (typeof updateProxySamplingOverrideState === 'function') updateProxySamplingOverrideState();
  if (typeof updateSpecState === 'function') updateSpecState();
  if (typeof updateMmprojState === 'function') updateMmprojState();
  const tsHint = document.getElementById('f-tensor-split-hint');
  if (tsHint) tsHint.textContent = '';
  if (typeof updateGpuSettingsState === 'function') updateGpuSettingsState();
  if (typeof updateModelSettingsState === 'function') updateModelSettingsState();
  if (typeof updateQuickLaunchVisibility === 'function') updateQuickLaunchVisibility();
}

// Called when the launch Target node changes. Different node = different model
// library and (effectively) a fresh launch, so the form is reset; the user
// picks a model on the new node and its preset re-populates as normal.
async function onLaunchNodeChanged() {
  resetLaunchForm();
  renderModels();
  populateSpecDraftModelOptions();
  populateMmprojModelOptions();
  populateLaunchImageSelect();
  updatePortSuggestion();
}

function updateLaunchFormRepoInfo(model) {
  // The launcher's title names the model being configured.
  const title = document.getElementById('launcher-title');
  if (title) title.textContent = model ? (getModelPrettyName(model.path) || model.name || 'Launch instance') : 'Launch instance';
  const el = document.getElementById('f-repo-info');
  if (!el) return;
  if (model && model.repo_id) {
    const repoId = escHtml(model.repo_id);
    el.innerHTML = `<i class="fa-solid fa-cube" style="margin-right:4px"></i><a href="https://huggingface.co/${encodeURI(model.repo_id)}" target="_blank" rel="noopener" title="${repoId}">${repoId}</a>`;
    el.hidden = false;
  } else {
    el.innerHTML = '';
    el.hidden = true;
  }
  // The update button only means anything for a model we know the origin of.
  const btn = document.getElementById('f-update-check');
  if (btn) btn.hidden = !(model && model.repo_id);
  // Render this model's own state - never carry the previous model's over.
  syncUpdateButton(_launchNode(), model ? model.path : '');
}

// -------------------------------------------------------------------------
// Model updates (repos are sometimes republished under the same filenames)
// -------------------------------------------------------------------------
// Button state is never held globally: a hash runs on a server against one
// model and must keep running when you select another. Selecting a model
// renders whatever that model's state is - idle, mid-hash, or a finished
// verdict - so clicking away and back picks the story back up.
//
// Keyed by node AND path, because the file lives on - and is hashed by - the
// node that owns it, and the same path can exist on several nodes. Every
// request goes through _nf(), which is a direct local call for this node and
// routes via /api/cluster/nodes/<id>/proxy for a peer; without it a check on a
// remote model asks THIS node about a path it doesn't have ("model file does
// not exist"). NUL separates the two key parts - the one byte a path can't hold.
const _updateState = {};          // key -> {label, action, armed, busy}
const _hashJobs = {};             // key -> {nodeId, path, ...server job state}
let _hashPollTimer = null;

function currentModelPath() {
  const el = document.getElementById('f-model-path');
  return el ? el.value.trim() : '';
}

function updateKey(nodeId, modelPath) {
  return `${nodeId || 'local'}\u0000${modelPath}`;
}

function currentUpdateKey() {
  return updateKey(_launchNode(), currentModelPath());
}

function setUpdateState(key, state) {
  if (!key) return;
  _updateState[key] = state;
  if (key === currentUpdateKey()) renderUpdateButton();
}

// Paint the button from the selected model's state. The only place that writes
// to the DOM, so a stale async response for another model can never leak in.
function renderUpdateButton() {
  const btn = document.getElementById('f-update-check');
  const label = document.getElementById('f-update-label');
  if (!btn || !label) return;
  const st = (currentModelPath() && _updateState[currentUpdateKey()])
    || { label: 'Check for updates' };
  label.textContent = st.label;
  btn.disabled = !!st.busy;
  btn.classList.toggle('update-available', !!st.armed);
}

function hashProgressLabel(job) {
  const pct = job.total_bytes ? Math.floor((job.hashed_bytes / job.total_bytes) * 100) : 0;
  return `Hashing… ${pct}%`;
}

// One timer for every in-flight hash, on any node, independent of what's
// selected. Each job carries the node that owns it so polling asks that node.
function ensureHashPolling() {
  if (_hashPollTimer) return;
  _hashPollTimer = setInterval(async () => {
    const active = Object.keys(_hashJobs).filter(k => _hashJobs[k].status === 'hashing');
    if (!active.length) { clearInterval(_hashPollTimer); _hashPollTimer = null; return; }
    for (const key of active) {
      const { nodeId, path } = _hashJobs[key];
      let job;
      try {
        const res = await _nf(nodeId, `/api/models/verify-hash?path=${encodeURIComponent(path)}`);
        job = await res.json();
        if (!res.ok) throw new Error(job.error || 'verify failed');
      } catch (e) {
        _hashJobs[key] = { nodeId, path, status: 'error', error: e.message };
        setUpdateState(key, { label: 'Verify hash', action: 'verify', armed: true });
        continue;
      }
      _hashJobs[key] = { ...job, nodeId, path };
      if (job.status === 'hashing') {
        setUpdateState(key, { label: hashProgressLabel(job), busy: true });
      } else if (job.status === 'done') {
        // Hash is stamped now, so the ordinary check is exact and instant.
        setUpdateState(key, { label: 'Checking…', busy: true });
        checkModelUpdate(nodeId, path, { quiet: key !== currentUpdateKey() });
      } else if (job.status === 'error') {
        setUpdateState(key, { label: 'Verify hash', action: 'verify', armed: true });
        if (key === currentUpdateKey()) toast(`Verify failed: ${job.error || ''}`, 'error');
      }
    }
  }, 700);
}

// Bring the button in line with a newly selected model, including rejoining a
// hash still running for it (jobs live on their node and outlive the page).
async function syncUpdateButton(nodeId, modelPath) {
  renderUpdateButton();
  if (!modelPath) return;
  const key = updateKey(nodeId, modelPath);
  try {
    const res = await _nf(nodeId, `/api/models/verify-hash?path=${encodeURIComponent(modelPath)}`);
    if (!res.ok) return;
    const job = await res.json();
    if (job.status === 'none') return;
    _hashJobs[key] = { ...job, nodeId, path: modelPath };
    if (job.status === 'hashing') {
      setUpdateState(key, { label: hashProgressLabel(job), busy: true });
      ensureHashPolling();
    }
  } catch (e) { /* leave the button idle */ }
}

async function checkModelUpdate(nodeId, modelPath, opts) {
  const quiet = !!(opts && opts.quiet);
  const key = updateKey(nodeId, modelPath);
  setUpdateState(key, { label: 'Checking…', busy: true });
  let data;
  try {
    const res = await _nf(nodeId, '/api/models/update-check', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path: modelPath }),
    });
    data = await res.json();
    if (!res.ok) throw new Error(data.error || 'check failed');
  } catch (e) {
    if (!quiet) toast(`Update check failed: ${e.message}`, 'error');
    setUpdateState(key, { label: 'Check for updates' });
    return;
  }

  if (data.status === 'up_to_date') {
    setUpdateState(key, { label: 'Up to date' });
    if (!quiet) toast('This model matches the published file', 'success');
  } else if (data.status === 'update_available') {
    // Arm the same button for the re-pull rather than adding a second control.
    setUpdateState(key, { label: 'Update available', action: 'repull', armed: true });
    if (!quiet) toast(data.detail || 'The repo has republished this model', 'info');
  } else if (data.status === 'unverified') {
    // No recorded hash. Hashing the local file answers this exactly, without
    // downloading anything - far cheaper than re-pulling to find out.
    setUpdateState(key, { label: 'Verify hash', action: 'verify', armed: true });
    if (!quiet) toast(data.detail || 'No hash recorded for this model', 'info');
  } else {
    setUpdateState(key, { label: 'Check for updates' });
    if (!quiet) toast(data.detail || 'Could not determine update status', 'error');
  }
}

async function verifyModelHash(nodeId, modelPath) {
  const key = updateKey(nodeId, modelPath);
  setUpdateState(key, { label: 'Hashing… 0%', busy: true });
  try {
    const res = await _nf(nodeId, '/api/models/verify-hash', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path: modelPath }),
    });
    const job = await res.json();
    if (!res.ok) throw new Error(job.error || 'verify failed');
    _hashJobs[key] = { ...job, nodeId, path: modelPath };
    ensureHashPolling();
  } catch (e) {
    toast(`Verify failed: ${e.message}`, 'error');
    setUpdateState(key, { label: 'Verify hash', action: 'verify', armed: true });
  }
}

async function repullModel(nodeId, modelPath) {
  const ok = await showConfirm(
    'Update Model',
    `Re-pull this model from its source repo?\n\n${modelPath}\n\n` +
    'It downloads to a staging folder first and only replaces the current ' +
    'file once the download finishes, so a failed pull leaves your model intact.');
  if (!ok) return;

  try {
    const res = await _nf(nodeId, '/api/models/update', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path: modelPath }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'update failed');
    toast('Update started - track it in Downloads', 'success');
    // Any prior verdict is stale the moment a re-pull starts.
    const key = updateKey(nodeId, modelPath);
    delete _hashJobs[key];
    setUpdateState(key, { label: 'Check for updates' });
    if (typeof loadDownloads === 'function') loadDownloads();
  } catch (e) {
    toast(`Update failed: ${e.message}`, 'error');
  }
}

function updateLaunchFormStar() {
  const btn = document.getElementById('f-favorite');
  if (!btn) return;
  const modelPath = document.getElementById('f-model-path').value.trim();
  btn.hidden = !modelPath;
  const fav = modelPath ? isModelFavorited(modelPath) : false;
  btn.classList.toggle('active', fav);
  btn.querySelector('i').className = fav ? 'fa-solid fa-star' : 'fa-regular fa-star';
}

async function deleteModel(model) {
  // The server refuses this too (409); catching it here just avoids making the
  // user walk through a confirm dialog for something that can't succeed.
  const job = _hashJobs[updateKey(_launchNode(), model.path)];
  if (job && job.status === 'hashing') {
    toast('This model is being hashed right now - wait for it to finish', 'error');
    return;
  }
  const ok = await showConfirm('Delete Model', `Delete "${model.name}" (${model.size_display}) from disk?\n\n${model.path}\n\nThis cannot be undone.`);
  if (!ok) return;
  try {
    const res = await _nf(_launchNode(), '/api/models/delete', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path: model.path }),
    });
    const data = await res.json();
    if (res.ok) {
      toast('Model deleted', 'info');
      if (selectedModelPath === model.path) selectedModelPath = null;
      await loadModels();
    } else {
      toast(`Cannot delete: ${data.error}`, 'error');
    }
  } catch (e) {
    toast('Error deleting model: ' + e.message, 'error');
  }
}

async function updateGpuLayersTotal(modelPath) {
  const label = document.getElementById('gpu-layers-total');
  const suggEl = document.getElementById('gpu-layers-suggestion');
  label.textContent = '';
  currentModelMeta = null;
  showDecisionModel(null);
  showLoopCount(null);
  if (suggEl) {
    suggEl.textContent = '';
    suggEl.classList.remove('text-success');
  }
  if (!modelPath || !modelPath.toLowerCase().endsWith('.gguf')) return;
  try {
    const res = await _nf(_launchNode(), `/api/model-layers?path=${encodeURIComponent(modelPath)}`);
    const data = await res.json();
    if (data.layers && data.layers > 0) {
      label.textContent = `/ ${data.layers}`;
    }
    currentModelMeta = data;
    showDecisionModel(data);
    showLoopCount(data);
    await updateGpuLayersSuggestion();
  } catch (e) { /* ignore */ }
}

// Loop Count only exists for looped models (core/loop_count.py).
function showLoopCount(meta) {
  const group = document.getElementById('loop-count-group');
  if (!group) return;
  group.hidden = !(meta && meta.loop_key);
  document.getElementById('f-loop-count').placeholder = group.hidden ? '' : `(model default ${meta.loop_count})`;
}

// A decision model (GGUF <arch>.decision.type) answers typed questions on
// /v1/systemone instead of generating text. Without a preset, the form gets
// the settings it needs: kept out of the max-models cap and no chat web UI.
// Most types answer each question in its own slot (sharing the input), so 8
// slots; an encoder (BERT-style) one needs each whole question in one
// micro-batch. Clef asks all the questions in one prompt and reads them from
// one pass: one slot, and the whole request in one micro-batch.
function showDecisionModel(meta, force = false) {
  const hint = document.getElementById('f-decision-hint');
  const type = meta && meta.decision_type;
  if (hint) {
    hint.hidden = !type;
    hint.textContent = type
      ? `Decision model (${type}): answers typed questions on /v1/systemone, no text generation.`
      : '';
  }
  if (!type || (_loadedPreset && !force)) return;
  const set = (id, v) => { const el = document.getElementById(id); if (el) el.value = v; };
  const check = (id, on) => { const el = document.getElementById(id); if (el) el.checked = on; };
  check('f-exclude-max-models', true);
  check('f-webui-enabled', false);
  check('f-embedding-model', false);
  const joint = type === 'clef';
  set('f-parallel', joint ? 1 : 8);
  if (meta.non_causal || joint) {
    const ctxEl = document.getElementById('f-ctx-size');
    // Clef's GGUF carries its Qwen base's context length (far past what it
    // was trained on, and a micro-batch that size needs a huge buffer): its
    // own default is 16384 tokens per request.
    const own = joint ? Math.min(meta.context_length || 16384, 16384) : meta.context_length;
    const ctx = parseInt(ctxEl?.value, 10) || own || 8192;
    if (ctxEl && !ctxEl.value) ctxEl.value = ctx;
    set('f-batch-size', ctx);
    set('f-ubatch-size', ctx);
  }
}

// Clear Preset: the form back to the defaults for the selected model - what
// it shows for a model with no preset, recommended settings included (e.g. a
// decision model's). Nothing is saved; the engine, display name and note
// stay (they're not launch settings).
function clearPresetForm() {
  const modelPath = document.getElementById('f-model-path').value.trim();
  if (!modelPath) { toast('Select a model first', 'error'); return; }
  const note = document.getElementById('f-note').value;
  applyPresetToLaunchForm({ note });
  const ctxField = document.getElementById('f-ctx-size');
  if (ctxField) ctxField.value = '';
  document.getElementById('f-gpu-layers').value = -1;
  if (typeof applyStrataPresetToLaunchForm === 'function') applyStrataPresetToLaunchForm({});
  if (typeof updateProxySamplingOverrideState === 'function') updateProxySamplingOverrideState();
  if (typeof updateSpecState === 'function') updateSpecState();
  if (typeof updateMmprojState === 'function') updateMmprojState();
  if (typeof updateModelSettingsState === 'function') updateModelSettingsState();
  showDecisionModel(currentModelMeta, true);
  if (typeof updateGpuLayersSuggestion === 'function') updateGpuLayersSuggestion();
  toast('Form reset to defaults (not saved)', 'info');
}

const clearPresetBtn = document.getElementById('btn-clear-preset');
if (clearPresetBtn) clearPresetBtn.addEventListener('click', clearPresetForm);

// Detect layers when model path is changed manually
const modelPathField = document.getElementById('f-model-path');
if (modelPathField) {
  modelPathField.addEventListener('change', function() {
    updateGpuLayersTotal(this.value.trim());
  });
  // The star/repo controls now live in the page header and are hidden until a
  // model is known, so typing a path by hand has to reveal them too - not just
  // picking one from the library.
  modelPathField.addEventListener('input', function() {
    if (typeof updateLaunchFormStar === 'function') updateLaunchFormStar();
  });
}

// Re-compute suggestion when context size or GPU device selection changes
const ctxSizeField = document.getElementById('f-ctx-size');
if (ctxSizeField) ctxSizeField.addEventListener('input', scheduleSuggestionUpdate);

const gpuDevicesField = document.getElementById('f-gpu-devices');
if (gpuDevicesField) gpuDevicesField.addEventListener('input', scheduleSuggestionUpdate);

// Launch form star toggle
const launchStarBtn = document.getElementById('f-favorite');
if (launchStarBtn) launchStarBtn.addEventListener('click', async () => {
  const modelPath = document.getElementById('f-model-path').value.trim();
  if (!modelPath) { toast('Select a model first', 'error'); return; }
  await toggleFavorite(modelPath);
  updateLaunchFormStar();
  renderModels();
});

// Launch form note auto-save on blur
const noteField = document.getElementById('f-note');
if (noteField) noteField.addEventListener('blur', () => {
  const modelPath = document.getElementById('f-model-path').value.trim();
  if (modelPath) saveModelNote(modelPath, noteField.value.trim());
});

// Update button: first click checks, second click (once armed) re-pulls.
const updateBtn = document.getElementById('f-update-check');
if (updateBtn) updateBtn.addEventListener('click', () => {
  const modelPath = document.getElementById('f-model-path').value.trim();
  if (!modelPath) { toast('Select a model first', 'error'); return; }
  // The model lives on the launch target node - that's the node that must do
  // the hashing, the HEAD request and any re-pull.
  const nodeId = _launchNode();
  const action = (_updateState[updateKey(nodeId, modelPath)] || {}).action;
  if (action === 'repull') repullModel(nodeId, modelPath);
  else if (action === 'verify') verifyModelHash(nodeId, modelPath);
  else checkModelUpdate(nodeId, modelPath);
});

// Launch form display-name auto-save on blur
const prettyNameField = document.getElementById('f-pretty-name');
if (prettyNameField) prettyNameField.addEventListener('blur', () => {
  const modelPath = document.getElementById('f-model-path').value.trim();
  if (modelPath) saveModelPrettyName(modelPath, prettyNameField.value.trim());
});
