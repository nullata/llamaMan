// Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

// -------------------------------------------------------------------------
// Download Modal
// -------------------------------------------------------------------------
async function refreshDownloadDiskSpace() {
  try {
    const node = (typeof getDownloadNode === 'function') ? getDownloadNode() : null;
    const res = await nodeFetch(node, '/api/disk-space');
    const data = await res.json();
    if (data.free_gb != null) {
      document.getElementById('dl-disk-space').textContent =
        `${data.free_gb} GB free / ${data.total_gb} GB total`;
    }
  } catch (e) { /* ignore */ }
}

// Shown only when an engine picks the files a whole-repo download fetches
// (engine_ui.js downloadEngineOptions, #206).
function fillDownloadEngineChoice() {
  const row = document.getElementById('d-engine-row');
  const sel = document.getElementById('d-engine');
  if (!row || !sel || typeof downloadEngineOptions !== 'function') return;
  const opts = downloadEngineOptions(knownEngines);
  const keep = sel.value;
  sel.innerHTML = opts.map(o => `<option value="${escHtml(o.value)}">${escHtml(o.label)}</option>`).join('');
  if (opts.some(o => o.value === keep)) sel.value = keep;
  row.hidden = !opts.length;
}

async function openDownloadModal() {
  if (typeof loadHuggingFaceTokens === 'function') {
    await loadHuggingFaceTokens();
  }
  fillDownloadEngineChoice();
  document.getElementById('download-modal').classList.add('open');
  document.getElementById('d-repo-id').focus();
  refreshDownloadDiskSpace();
}

function closeDownloadModal() {
  document.getElementById('download-modal').classList.remove('open');
  document.getElementById('dl-form-status').textContent = '';
}

// The launcher library's download button: close the launcher and go to the
// Models page, where the new download shows up, then open the form.
const btnOpenDownload = document.getElementById('btn-open-download');
if (btnOpenDownload) btnOpenDownload.addEventListener('click', () => {
  if (typeof closeLauncher === 'function') closeLauncher();
  if (typeof gotoView === 'function') gotoView('models');
  openDownloadModal();
});

const btnCloseDownload = document.getElementById('btn-close-download');
if (btnCloseDownload) btnCloseDownload.addEventListener('click', closeDownloadModal);

const downloadModalEl = document.getElementById('download-modal');
if (downloadModalEl) downloadModalEl.addEventListener('click', (e) => {
  if (e.target === downloadModalEl) closeDownloadModal();
});

const downloadForm = document.getElementById('download-form');
if (downloadForm) downloadForm.addEventListener('submit', async (e) => {
  e.preventDefault();
  const btn = document.getElementById('btn-start-download');
  const status = document.getElementById('dl-form-status');
  btn.disabled = true;
  status.textContent = 'Starting…';

  const body = {
    repo_id:  document.getElementById('d-repo-id').value.trim(),
    filename: document.getElementById('d-filename').value.trim(),
    hf_token_id: document.getElementById('d-token-id').value.trim(),
    speed_limit_mbps: parseFloat(document.getElementById('d-speed-limit').value) || 0,
  };
  const engineSel = document.getElementById('d-engine');
  if (engineSel && engineSel.value && !body.filename) body.engine = engineSel.value;

  try {
    const res = await nodeFetch(getDownloadNode(), '/api/downloads', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    if (res.ok) {
      const dest = (typeof nodeNameById === 'function' && isClusterActive())
        ? ` on ${nodeNameById(getDownloadNode()) || 'node'}` : '';
      toast(`Download started: ${body.repo_id}${dest}`, 'success');
      if ((data.missing_shards || []).length) {
        toast(`Not in the repo: ${data.missing_shards.join(', ')}. The model needs it beside it or passed with --ple.`, 'info');
      }
      closeDownloadModal();
      document.getElementById('download-form').reset();
      await pollDownloads();
      // Make sure the Downloads section on the Models page is expanded.
      // (Not named `body`: a block-scoped `body` here shadowed the request
      // body above, so the toast threw before the form could close.)
      const section = document.querySelector('.collapsible-body[data-section="lib-downloads"]');
      if (section && section.classList.contains('hidden') && typeof toggleSection === 'function') toggleSection('lib-downloads');
    } else {
      toast(`Download failed: ${data.error}`, 'error');
      status.textContent = '';
    }
  } catch (err) {
    toast('Error: ' + err.message, 'error');
    status.textContent = '';
  } finally {
    btn.disabled = false;
  }
});

// -------------------------------------------------------------------------
// Downloads panel
// -------------------------------------------------------------------------
async function pollDownloads() {
  try {
    const res = await apiFetch('/api/downloads', pollOpts());
    const list = await res.json();
    const prevDownloads = downloads;
    const map = {};
    const cs = window.clusterState;
    const selfName = (cs && cs.selfName) || null;
    const selfId = (cs && cs.self_id) || null;
    list.forEach(d => {
      const prev = prevDownloads[d.id];
      const item = prev ? { ...d, hasNotified: prev.hasNotified } : d;
      item._node_name = selfName; item._node_id = selfId; item._node_online = true;
      map[d.id] = item;
    });
    // In cluster mode, merge peer downloads so the list is global. They're managed
    // on their owning node, which we drive via the cluster proxy (see nodeFetch).
    if (cs && cs.enabled) {
      (cs.nodes || []).forEach(n => {
        if (n.node_id === cs.self_id) return;
        ((n.snapshot || {}).downloads || []).forEach(d => {
          map[d.id] = { ...d, _remote: true, _node_name: n.node_name, _node_id: n.node_id, _node_online: n.online };
        });
      });
    }
    // Model archive moves (static/js/archive.js) show in this panel too.
    if (typeof mergeArchiveJobs === 'function') await mergeArchiveJobs(map);
    downloads = map;
    settleDownloadActions();
    renderDownloads();
  } catch (e) { /* ignore */ }
}

// -------------------------------------------------------------------------
// Rendering: every .dl-list on the page (the Models page lists everything;
// the dashboard's has data-active-only and lists transfers in flight).
// Model archive moves (archive.js) are listed with the downloads.
// -------------------------------------------------------------------------
const DL_ACTIVE = ['downloading', 'queued', 'moving', 'paused'];
const dlIsActive = (d) => DL_ACTIVE.includes(d.status);
const DL_STATUS_LABEL = {
  downloading: 'Downloading', queued: 'Queued', moving: 'Moving', paused: 'Paused',
  completed: 'Done', failed: 'Failed', cancelled: 'Cancelled',
};

function dlBytes(n) {
  if (!n) return '0 B';
  const u = ['B', 'KB', 'MB', 'GB', 'TB'];
  let i = 0;
  while (n >= 1024 && i < u.length - 1) { n /= 1024; i++; }
  return `${n.toFixed(i >= 3 ? 1 : 0)} ${u[i]}`;
}

function dlEta(remaining, speed) {
  if (!speed || speed <= 0 || remaining <= 0) return '';
  const s = Math.round(remaining / speed);
  if (s < 60) return `${s}s left`;
  if (s < 3600) return `${Math.round(s / 60)} min left`;
  return `${(s / 3600).toFixed(1)} h left`;
}

// {pct, text} for the progress line, or null when there is nothing to show.
function dlProgress(dl) {
  const p = dl._archive
    ? { bytes_done: dl.bytes_done, bytes_total: dl.bytes_total, speed: dl.status === 'moving' ? dl.speed : 0 }
    : dl.progress;
  if (!p || !p.bytes_total) {
    if (dl._archive && dl.method === 'rename' && dl.status === 'completed') return { pct: 100, text: `${dlBytes(dl.bytes_total)} · moved instantly (same disk)` };
    return null;
  }
  const pct = Math.min(100, Math.round((p.bytes_done / p.bytes_total) * 100));
  const bits = [`${dlBytes(p.bytes_done)} / ${dlBytes(p.bytes_total)}`];
  if (p.speed > 0) bits.push(`${dlBytes(p.speed)}/s`, dlEta(p.bytes_total - p.bytes_done, p.speed));
  if (p.files > 1) bits.push(`file ${Math.min(p.files_done + 1, p.files)} of ${p.files}`);
  return { pct, text: bits.filter(Boolean).join(' · '), parts: p.parts };
}

// The bar: one fill, or for a multipart download one segment per file, each
// as wide as its share of the total and filled with its own progress.
function dlMeterHtml(prog) {
  const parts = prog.parts || [];
  if (parts.length < 2) {
    return `<div class="meter-track"><div class="meter-fill" style="width:${prog.pct}%"></div></div>`;
  }
  const sized = parts.every(([, size]) => size > 0);
  return `<div class="meter-track is-segmented">${parts.map(([done, size], i) => {
    const pct = size > 0 ? Math.min(100, Math.round(done * 100 / size)) : 0;
    const tip = `File ${i + 1} of ${parts.length}: ${dlBytes(done)}${size ? ` / ${dlBytes(size)} · ${pct}%` : ''}`;
    return `<div class="meter-seg" style="flex-grow:${sized ? size : 1}" title="${escHtml(tip)}"><div class="meter-fill" style="width:${pct}%"></div></div>`;
  }).join('')}</div>`;
}

// Row actions in flight, by download id. As on instance cards, the button
// spins until the download reaches the state the action leads to - a peer's
// row only changes once its next snapshot arrives.
const _pendingDlActions = new Map();
const PENDING_DL_MAX_MS = 5 * 60 * 1000;
const DL_ACTION_DONE = {
  pause: ['paused', 'completed', 'failed', 'cancelled'],
  resume: ['downloading', 'completed', 'failed', 'cancelled'],
  // Not "failed": a retry starts there, and a peer still reports it until
  // its next snapshot.
  retry: ['downloading', 'completed', 'cancelled'],
  cancel: ['cancelled', 'completed', 'failed'],
};

async function runDownloadAction(btn, fn) {
  const { id, act } = btn.dataset;
  if (_pendingDlActions.has(id)) return;
  const cls = [...btn.classList].filter(c => c !== 'ic-btn').join(' ');
  _pendingDlActions.set(id, { act, cls, title: btn.title, started: Date.now() });
  renderDownloads();
  let ok = false;
  try {
    ok = await fn();
  } finally {
    if (!ok) _pendingDlActions.delete(id);
    settleDownloadActions();
    renderDownloads();
  }
}

function settleDownloadActions() {
  _pendingDlActions.forEach((p, id) => {
    const dl = downloads[id];
    const st = dl && dl.status;
    const done = !dl
      || Date.now() - p.started > PENDING_DL_MAX_MS
      || (DL_ACTION_DONE[p.act] || []).includes(st);
    if (done) _pendingDlActions.delete(id);
  });
}

function downloadRowHtml(dl) {
  const st = dl.status;
  const archive = !!dl._archive;
  const icon = st === 'downloading' || st === 'moving' ? '<span class="spinner"></span>'
    : st === 'paused' ? '<i class="fa-solid fa-pause"></i>'
    : st === 'queued' ? '<i class="fa-regular fa-clock"></i>'
    : st === 'completed' ? '<i class="fa-solid fa-circle-check"></i>'
    : st === 'failed' ? '<i class="fa-solid fa-circle-exclamation"></i>'
    : '<i class="fa-solid fa-ban"></i>';
  const name = archive
    ? `${dl.kind === 'archive' ? 'Archive' : 'Restore'}: ${dl.name || ''}`
    : (dl.filename || (dl.repo_id || '').split('/').pop() || 'download');
  const sub = archive ? `${dl.src_base || ''} → ${dl.dst_base || ''}` : (dl.repo_id || '');
  const clusterActive = (typeof isClusterActive === 'function') && isClusterActive();
  const node = clusterActive && dl._node_name
    ? `<span class="node-badge"><i class="fa-solid fa-server"></i> ${escHtml(dl._node_name)}</span>` : '';
  const prog = dlProgress(dl);
  const err = dl.error ? `<div class="dl-row-error">${escHtml(dl.error)}</div>` : '';
  const progHtml = prog && st !== 'completed' && st !== 'cancelled'
    ? `<div class="dl-row-progress">${dlMeterHtml(prog)}
         <span class="dl-row-pct">${prog.pct}%</span></div><div class="dl-row-meta">${escHtml(prog.text)}</div>`
    : (prog ? `<div class="dl-row-meta">${escHtml(prog.text)}</div>` : '');

  const nodeAttr = dl._node_id ? ` data-node="${escHtml(dl._node_id)}"` : '';
  const btn = (act, icn, title, cls = '') =>
    `<button type="button" class="ic-btn ${cls}" data-act="${act}" data-id="${escHtml(String(dl.id))}"${nodeAttr} title="${title}" aria-label="${title}"><i class="fa-solid ${icn}"></i></button>`;
  let actions = '';
  if (dl._remote && dl._node_online === false) {
    actions = `<span class="ic-offline"><i class="fa-solid fa-plug-circle-xmark"></i> ${escHtml(dl._node_name || 'peer')} offline</span>`;
  } else if (archive) {
    actions = `<div class="ic-actions">${(st === 'queued' || st === 'moving')
      ? btn('arch-cancel', 'fa-ban', 'Cancel the move', 'ic-btn-danger')
      : btn('arch-remove', 'fa-trash', 'Remove from the list', 'ic-btn-danger')}</div>`;
  } else {
    const b = [];
    const pending = _pendingDlActions.get(String(dl.id));
    if (pending) {
      b.push(`<button type="button" class="ic-btn ${pending.cls} is-pending" disabled title="${escHtml(pending.title)}" aria-label="${escHtml(pending.title)}"><i class="fa-solid fa-spinner"></i></button>`);
    } else {
    if (st === 'downloading') b.push(btn('pause', 'fa-pause', 'Pause'), btn('cancel', 'fa-ban', 'Cancel', 'ic-btn-danger'));
    if (st === 'paused') b.push(btn('resume', 'fa-play', 'Resume', 'ic-btn-primary'), btn('cancel', 'fa-ban', 'Cancel', 'ic-btn-danger'));
    if (st === 'completed') {
      const path = dl.filename ? `${dl.dest_path}/${dl.filename}` : dl.dest_path;
      b.push(`<button type="button" class="ic-btn ic-btn-primary" data-act="use" data-path="${escHtml(path || '')}"${nodeAttr} title="Open in the launcher" aria-label="Open in the launcher"><i class="fa-solid fa-rocket"></i></button>`);
    }
    if (st === 'failed') b.push(btn('retry', 'fa-rotate-right', 'Retry', 'ic-btn-primary'));
    if (['failed', 'cancelled', 'completed'].includes(st)) b.push(btn('remove', 'fa-trash', 'Remove from the list', 'ic-btn-danger'));
    }
    actions = `<div class="ic-actions">${b.join('')}</div>`;
  }

  return `<div class="dl-row is-${escHtml(st)}${archive ? ' is-archive' : ''}">
    <div class="dl-row-icon">${icon}</div>
    <div class="dl-row-main">
      <div class="dl-row-title"><span class="dl-row-name" title="${escHtml(sub)}">${escHtml(name)}</span>${node}</div>
      <div class="dl-row-sub">${escHtml(sub)}</div>
      ${progHtml}${err}
    </div>
    <span class="dl-row-status">${DL_STATUS_LABEL[st] || escHtml(st)}</span>
    ${actions}
  </div>`;
}

function _dlSummaryChips(list) {
  return list.slice(0, 5).map(d => {
    const prog = dlProgress(d);
    const name = d._archive ? (d.name || '') : (d.filename || (d.repo_id || '').split('/').pop());
    return `<span class="sum-chip"><span class="sum-name">${escHtml(name)}</span>${prog ? ` ${prog.pct}%` : ` <span class="sum-k">${DL_STATUS_LABEL[d.status] || d.status}</span>`}</span>`;
  }).join('') + (list.length > 5 ? `<span class="sum-more">+${list.length - 5}</span>` : '');
}

function renderDownloads() {
  const all = Object.values(downloads);
  all.sort((a, b) => (dlIsActive(b) ? 1 : 0) - (dlIsActive(a) ? 1 : 0) || (b.started_at || 0) - (a.started_at || 0));
  const active = all.filter(dlIsActive);

  document.querySelectorAll('.dl-list').forEach(box => {
    const list = box.dataset.activeOnly ? active : all;
    // Patched in place, not rebuilt, so spinners keep turning across polls.
    const tpl = document.createElement('div');
    tpl.innerHTML = list.map(downloadRowHtml).join('')
      || '<div class="log-empty"><i class="fa-solid fa-download"></i><span>No downloads yet.</span></div>';
    morphChildren(box, tpl);
  });

  const libSection = document.getElementById('lib-downloads-section');
  if (libSection) libSection.hidden = all.length === 0;
  const dashSection = document.getElementById('dash-downloads-section');
  if (dashSection) dashSection.hidden = active.length === 0;
  const meta = active.length ? `${active.length} active` + (all.length > active.length ? ` · ${all.length} total` : '') : `${all.length}`;
  const libMeta = document.getElementById('lib-downloads-meta');
  if (libMeta) libMeta.textContent = all.length ? meta : '';
  const dashMeta = document.getElementById('dash-downloads-meta');
  if (dashMeta) dashMeta.textContent = active.length ? `${active.length} active` : '';
  const libSum = document.getElementById('lib-downloads-summary');
  if (libSum) libSum.innerHTML = _dlSummaryChips(active.length ? active : all);
  const dashSum = document.getElementById('dash-downloads-summary');
  if (dashSum) dashSum.innerHTML = _dlSummaryChips(active);

  // Refresh the model list when a download has just completed.
  all.forEach(dl => {
    if (dl.status === 'completed' && !dl._archive && !dl.hasNotified) {
      dl.hasNotified = true;
      loadModels();
    }
  });
}

// One delegated handler for every download row's buttons (data-node routes
// the call to the owning node, if remote).
document.addEventListener('click', async (e) => {
  const btn = e.target.closest('.dl-list [data-act]');
  if (!btn) return;
  const { act, id, node } = btn.dataset;
  if (act === 'pause') runDownloadAction(btn, () => pauseDownload(id, node));
  else if (act === 'resume') runDownloadAction(btn, () => resumeDownload(id, node));
  else if (act === 'cancel') runDownloadAction(btn, () => cancelDownload(id, node));
  else if (act === 'retry') runDownloadAction(btn, () => retryDownload(id, node));
  else if (act === 'remove') runDownloadAction(btn, () => removeDownload(id, node));
  else if (act === 'use' && typeof openInstanceConfig === 'function') openInstanceConfig(btn.dataset.path, node);
  else if (act === 'arch-cancel' || act === 'arch-remove') {
    const item = downloads[id] || {};
    const job = item.job_id;
    if (!job) return;
    const jobNode = item._remote ? node : undefined;   // a peer's move goes through the cluster proxy
    if (act === 'arch-cancel') {
      const ok = await showConfirm('Cancel move', 'Stop this move? The model stays where it was and the partial copy is deleted.');
      if (ok) await _archiveJobAction(job, 'Move cancelled', jobNode);
    } else {
      await _archiveJobAction(job, 'Removed from the list', jobNode);
    }
  }
});

// Route to the owning node when clustering is active; a direct local call for
// self/single-node. nodeFetch / nodeSuffix live in cluster.js (always loaded).
function dlNodeFetch(nodeId, path, opts) {
  return (typeof nodeFetch === 'function') ? nodeFetch(nodeId, path, opts) : apiFetch(path, opts);
}
function dlNodeLabel(nodeId) {
  return (typeof nodeSuffix === 'function') ? nodeSuffix(nodeId) : '';
}

async function cancelDownload(id, nodeId) {
  try {
    const res = await dlNodeFetch(nodeId, `/api/downloads/${id}`, { method: 'DELETE' });
    if (res.ok) {
      toast('Download cancelled' + dlNodeLabel(nodeId), 'info');
      await pollDownloads();
      return true;
    } else {
      toast('Failed to cancel download', 'error');
    }
  } catch (e) {
    toast('Error: ' + e.message, 'error');
  }
  return false;
}

async function pauseDownload(id, nodeId) {
  try {
    const res = await dlNodeFetch(nodeId, `/api/downloads/${id}/pause`, { method: 'POST' });
    if (res.ok) {
      toast('Download paused' + dlNodeLabel(nodeId), 'info');
      await pollDownloads();
      return true;
    } else {
      const data = await readApiResponse(res);
      toast(`Failed to pause: ${data.error}`, 'error');
    }
  } catch (e) {
    toast('Error: ' + e.message, 'error');
  }
  return false;
}

async function resumeDownload(id, nodeId) {
  try {
    const res = await dlNodeFetch(nodeId, `/api/downloads/${id}/resume`, { method: 'POST' });
    if (res.ok) {
      toast('Download resumed' + dlNodeLabel(nodeId), 'success');
      await pollDownloads();
      return true;
    } else {
      const data = await readApiResponse(res);
      toast(`Failed to resume: ${data.error}`, 'error');
    }
  } catch (e) {
    toast('Error: ' + e.message, 'error');
  }
  return false;
}

async function retryDownload(id, nodeId) {
  try {
    const res = await dlNodeFetch(nodeId, `/api/downloads/${id}/retry`, { method: 'POST' });
    if (res.ok) {
      toast('Download retry started' + dlNodeLabel(nodeId), 'success');
      await pollDownloads();
      return true;
    } else {
      const data = await readApiResponse(res);
      toast(`Failed to retry: ${data.error}`, 'error');
    }
  } catch (e) {
    toast('Error: ' + e.message, 'error');
  }
  return false;
}

async function removeDownload(id, nodeId) {
  try {
    const res = await dlNodeFetch(nodeId, `/api/downloads/${id}/remove`, { method: 'DELETE' });
    if (res.ok) {
      toast('Download removed' + dlNodeLabel(nodeId), 'info');
      await pollDownloads();
      return true;
    } else {
      const data = await readApiResponse(res);
      toast(`Cannot remove: ${data.error}`, 'error');
    }
  } catch (e) {
    toast('Error: ' + e.message, 'error');
  }
  return false;
}
