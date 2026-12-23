// Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

// -------------------------------------------------------------------------
// Boot - event wiring, intervals, initial loads
// -------------------------------------------------------------------------
// Rescan (launcher library and Models page): spin while scanning, then say
// what was found, so the click visibly does something.
async function rescanModels(btn) {
  if (btn && btn.classList.contains('is-busy')) return;
  if (btn) { btn.classList.add('is-busy'); btn.disabled = true; }
  const started = Date.now();
  try {
    await loadModels();
    // Keep the spin visible long enough to register on a fast scan.
    const left = 500 - (Date.now() - started);
    if (left > 0) await new Promise(r => setTimeout(r, left));
    const n = (typeof _modelSets === 'function') ? (_modelSets().present || []).length : (allModels || []).length;
    toast(`Library rescanned - ${n} model${n === 1 ? '' : 's'}`, 'success');
  } catch (e) {
    toast('Rescan failed: ' + e.message, 'error');
  } finally {
    if (btn) { btn.classList.remove('is-busy'); btn.disabled = false; }
  }
}
const refreshModelsBtn = document.getElementById('btn-refresh-models');
if (refreshModelsBtn) refreshModelsBtn.addEventListener('click', () => rescanModels(refreshModelsBtn));


const modelSearch = document.getElementById('model-search');
if (modelSearch) modelSearch.addEventListener('input', renderModels);

const refreshGpuBtn = document.getElementById('btn-refresh-gpu');
if (refreshGpuBtn) refreshGpuBtn.addEventListener('click', loadGpuInfo);

const refreshSystemBtn = document.getElementById('btn-refresh-system');
if (refreshSystemBtn) refreshSystemBtn.addEventListener('click', loadSystemInfo);

// Instance list refresh (every 5s, includes status from background poller)
setInterval(pollInstances, 5000);

// Container resource usage (CPU/memory) refresh (every 3s)
setInterval(pollContainerStats, 3000);

// Download status refresh (every 3s)
setInterval(pollDownloads, 3000);

// System info refresh (every 10s)
setInterval(loadSystemInfo, 10000);

// GPU VRAM refresh (every 10s)
setInterval(loadGpuInfo, 10000);

// Storage health / degraded banner (every 10s). Runs in cluster mode too.
setInterval(loadStorageStatus, 10000);

// Cleanup metadata refresh (every 60s)
setInterval(refreshCleanupLastRan, 60000);

// Cluster registry refresh (every 5s; drives per-node System/GPU cards and
// the Cluster tab. No-op rendering when clustering is disabled.)
if (typeof loadClusterNodes === 'function') {
  setInterval(loadClusterNodes, 5000);
}

// Initial load
loadModels();
if (typeof loadClusterNodes === 'function') loadClusterNodes();
loadSystemInfo();
loadGpuInfo();
loadStorageStatus();
pollInstances().then(() => { updatePortSuggestion(); pollContainerStats(); });

const params = new URLSearchParams(window.location.search);
const presetModelPath = params.get('model_path');
if (presetModelPath && modelPathField) {
  modelPathField.value = presetModelPath;
  if (typeof gotoView === 'function') gotoView('launch');
  updateGpuLayersTotal(presetModelPath);
}

pollDownloads();
loadSettings();
loadApiKeys();
loadImages();
if (typeof populateLaunchImageSelect === 'function') populateLaunchImageSelect();

// Cluster grouping fields (alias + fallback) under "Queue sharing".
// Only meaningful when share-queue is on; revealed AND cleared on the toggle so
// the launch form stays uncluttered AND a stale alias typed before the toggle
// was flipped off can't sneak through on submit. The backend re-enforces this
// invariant too (launch_instance + preset save force-empty when share_queue
// is false), so the UI gating is defense in depth, not the only check.
function updateShareQueueClusterRow() {
  const t = document.getElementById('f-share-queue');
  const row = document.getElementById('f-share-queue-cluster');
  if (!t || !row) return;
  const on = t.checked;
  row.hidden = !on;
  const fallbackPair = document.getElementById('f-share-queue-fallback-pair');
  if (fallbackPair) fallbackPair.hidden = !on;
  const groupIn = document.getElementById('f-share-queue-group');
  const fbIn = document.getElementById('f-share-queue-fallback');
  if (groupIn) {
    groupIn.disabled = !on;
    if (!on) groupIn.value = '';
  }
  if (fbIn) {
    fbIn.disabled = !on;
    if (!on) fbIn.checked = false;
  }
}
const shareQueueToggle = document.getElementById('f-share-queue');
if (shareQueueToggle) shareQueueToggle.addEventListener('change', updateShareQueueClusterRow);
updateShareQueueClusterRow();

// Node selector changes (cluster mode): refetch the per-node data on switch.
const imagesNodeSel = document.getElementById('images-node');
if (imagesNodeSel) imagesNodeSel.addEventListener('change', loadImages);
const launchNodeSel = document.getElementById('f-node');
if (launchNodeSel) launchNodeSel.addEventListener('change', () => {
  if (typeof onLaunchNodeChanged === 'function') onLaunchNodeChanged();
  else updatePortSuggestion();
});
const downloadNodeSel = document.getElementById('d-node');
if (downloadNodeSel) downloadNodeSel.addEventListener('change', refreshDownloadDiskSpace);

// Info-tip placement: a tooltip opens centered above its icon. When that would
// cross an edge it is anchored on the icon's right (or left) edge, and when it
// doesn't fit above it opens below (infoTipPlacement, info_tip_place.js). The
// width used sideways has to match the CSS max-width in style.css -
// .info-tip::after is 240px, .info-tip-wide bumps that to 360px.
//
// The left bound isn't the viewport edge - it's the right edge of any
// left-side layout column that visually holds content the tooltip would
// otherwise overlap. On this page that's `.rail` (the primary nav), which is
// a fixed-width flex column, so a tooltip on a leftmost field extends
// into the rail area and sits on top of nav items there. We resolve
// this once per invocation (getBoundingClientRect is fast and the layout
// might have shifted between opens - sidebar can collapse, etc).
function updateInfoTipClipping(tip) {
  const rect = tip.getBoundingClientRect();
  const width = tip.classList.contains('info-tip-wide') ? 360 : 240;
  // The tooltip is laid out while hidden, so its height can be read before it
  // shows; 0 (stay above) when the browser can't tell.
  const height = parseFloat(getComputedStyle(tip, '::after').height) || 0;
  const bounds = { left: 0, right: window.innerWidth, top: 0, bottom: window.innerHeight };
  const sidebar = document.querySelector('.rail');
  if (sidebar) {
    const sr = sidebar.getBoundingClientRect();
    // Only treat the sidebar as an obstacle when the tip itself is to the
    // right of it - a tip that's inside the sidebar (there shouldn't be any,
    // but be defensive) shouldn't get force-anchored based on its own container.
    if (sr.right > bounds.left && rect.left >= sr.right) bounds.left = sr.right;
  }
  // Clipping ancestors (e.g. the launcher pane's scrolling body) cut the
  // tooltip at their own edges, not the viewport's, so narrow the bounds to
  // every ancestor that doesn't let overflow show.
  for (let el = tip.parentElement; el && el !== document.body; el = el.parentElement) {
    const cs = getComputedStyle(el);
    if (cs.overflowX === 'visible' && cs.overflowY === 'visible') continue;
    const r = el.getBoundingClientRect();
    if (r.left > bounds.left) bounds.left = r.left;
    if (r.right < bounds.right) bounds.right = r.right;
    if (r.top > bounds.top) bounds.top = r.top;
    if (r.bottom < bounds.bottom) bounds.bottom = r.bottom;
  }
  const place = infoTipPlacement(rect, { width, height }, bounds);
  tip.classList.toggle('clip-right', place.horizontal === 'right');
  tip.classList.toggle('clip-left', place.horizontal === 'left');
  tip.classList.toggle('tip-below', place.below);
}
document.addEventListener('mouseover', (e) => {
  const tip = e.target.closest && e.target.closest('.info-tip');
  if (tip) updateInfoTipClipping(tip);
});
document.addEventListener('focusin', (e) => {
  const tip = e.target.closest && e.target.closest('.info-tip');
  if (tip) updateInfoTipClipping(tip);
});
