// Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

// -------------------------------------------------------------------------
// Dashboard: a strip of system cards (CPU, RAM) and a grid of GPU tiles. Instances are
// rendered by instances.js into #dash-instance-container.
//
// Data comes from what the pollers already fetch: the cluster snapshot of
// every node in cluster mode, otherwise /api/system-info and /api/gpu-info
// (system.js stores them as window._localSystem / window._localGpus).
// -------------------------------------------------------------------------

// Node filter: a system card's filter button narrows the GPU and instance
// sections to that node. Session-only; cleared when the node disappears.
window.dashNodeFilter = null;

// Search box: a plain substring match over each item's own text, all words
// required. Frontend only - it filters what the pollers already loaded.
window.dashSearch = '';

function dashMatches(text) {
  const q = (window.dashSearch || '').trim().toLowerCase();
  if (!q) return true;
  const hay = String(text || '').toLowerCase();
  return q.split(/\s+/).every(w => hay.includes(w));
}

function setDashNodeFilter(nodeId) {
  window.dashNodeFilter = (nodeId && nodeId !== window.dashNodeFilter) ? nodeId : null;
  renderDashNodes();
  if (typeof renderInstances === 'function') renderInstances();
}

function _dashFilterChips(nodes) {
  const node = window.dashNodeFilter ? nodes.find(n => n.id === window.dashNodeFilter) : null;
  ['dash-gpus-filter', 'dash-inst-filter'].forEach(id => {
    const el = document.getElementById(id);
    if (!el) return;
    el.hidden = !node;
    el.innerHTML = node
      ? `<i class="fa-solid fa-filter"></i> ${escHtml(node.name || '')}<button type="button" class="dash-filter-clear" title="Show all systems" aria-label="Clear filter"><i class="fa-solid fa-xmark"></i></button>`
      : '';
  });
}

function _pctColor(pct) {
  return pct > 90 ? 'var(--danger)' : pct > 70 ? 'var(--warning)' : 'var(--accent)';
}

function _meter(label, pct, text) {
  const p = clampPercent(pct || 0);
  return `<div class="meter">
    <span class="meter-label">${label}</span>
    <div class="meter-track"><div class="meter-fill" style="width:${p}%;background:${_pctColor(p)};"></div></div>
    <span class="meter-text">${text}</span>
  </div>`;
}

function _gb(mb) {
  return ((mb || 0) / 1024).toFixed(1);
}

// The systems to show: every cluster node (minus long-offline ones when the
// cluster setting says so), or just this node.
function _dashNodes() {
  const cs = window.clusterState || {};
  if (cs.enabled && (cs.nodes || []).length) {
    const hideStale = !!document.getElementById('s-cluster-hide-offline-monitoring')?.checked;
    const nodes = hideStale
      ? cs.nodes.filter(n => n.is_self || nodeStaleSeconds(n) <= CLUSTER_STALE_HIDE_S)
      : cs.nodes;
    return nodes.map(n => ({
      id: n.node_id, name: n.node_name, self: n.is_self, online: n.online,
      system: (n.snapshot || {}).system || {}, gpus: (n.snapshot || {}).gpus || [],
      versionTag: nodeVersionTag(n),
    }));
  }
  const host = document.getElementById('dash-nodes');
  return [{
    id: null, name: (host && host.dataset.nodeName) || 'This node', self: true, online: true,
    system: window._localSystem || {}, gpus: window._localGpus || [],
  }];
}

// GPUs left out of "GPUs instances may use" (Settings -> Node & limits) are
// greyed out and labelled; a toggle in the GPU section's heading hides them.
// Remembered per browser. The toggle shows only when some GPU is excluded.
const HIDE_UNUSED_GPUS_KEY = 'llamaman-hide-unused-gpus';

function hideUnusedGpus() {
  try { return localStorage.getItem(HIDE_UNUSED_GPUS_KEY) === '1'; } catch (e) { return false; }
}

function setHideUnusedGpus(hide) {
  try { localStorage.setItem(HIDE_UNUSED_GPUS_KEY, hide ? '1' : '0'); } catch (e) { /* ignore */ }
  renderDashNodes();
}

const UNUSED_GPU_TIP = 'Not in GPUs instances may use (Settings → Node & limits), so instances '
  + 'don\'t get this GPU unless their own GPU Devices picks it.';

function _gpuTile(g, node, cluster) {
  const vramPct = g.memory_total_mb ? (g.memory_used_mb / g.memory_total_mb) * 100 : 0;
  const core = g.utilization_pct ?? 0;
  const temp = Number.isFinite(g.temperature_c) ? g.temperature_c : null;
  const tempCls = temp == null ? '' : temp >= 85 ? ' is-hot' : temp >= 75 ? ' is-warm' : '';
  // memory_note: VRAM can't be read until the user changes the container
  // (Intel: /dev/dri, CAP_PERFMON). Say so rather than show 0.0 / 0.0 GB.
  const vramText = g.memory_note
    ? `n/a <span class="info-tip" tabindex="0" role="button" aria-label="Why VRAM isn't shown" data-tip="${escHtml(g.memory_note)}"><i class="fa-solid fa-circle-info"></i></span>`
    : `${_gb(g.memory_used_mb)} / ${_gb(g.memory_total_mb)} GB`;
  const unused = g.excluded
    ? `<span class="node-card-tag gpu-tile-unused" title="${escHtml(UNUSED_GPU_TIP)}">not used by instances</span>`
    : '';
  return `<article class="gpu-tile${node.online ? '' : ' is-offline'}${g.excluded ? ' is-unused' : ''}">
    <div class="gpu-tile-head">
      ${cluster ? `<span class="gpu-tile-node">${escHtml(node.name || '')}</span><span class="gpu-tile-sep">/</span>` : ''}
      <span class="gpu-tile-idx">GPU ${escHtml(String(g.index ?? ''))}</span>
      ${unused}
      <span class="gpu-tile-temp${tempCls}">${temp == null ? '-' : `${temp}&deg;C`}</span>
    </div>
    <div class="gpu-tile-name" title="${escHtml(g.name || '')}">${escHtml(g.name || 'Unknown GPU')}</div>
    ${_meter('Core', core, `${core}%`)}
    ${_meter('VRAM', vramPct, vramText)}
  </article>`;
}

function _nodeCard(n, cluster) {
  const sys = n.system || {};
  const running = Object.values(instances || {}).filter(i =>
    (!cluster || i._node_id === n.id) && i.status !== 'stopped' && i.status !== 'sleeping').length;
  const meta = [
    sys.cpu_cores != null ? `${sys.cpu_cores} cores` : '',
    `${n.gpus.length} GPU${n.gpus.length !== 1 ? 's' : ''}`,
    `${running} running`,
    n.versionTag || '',
  ].filter(Boolean).join(' · ');
  const dot = `<span class="cluster-dot ${n.online ? 'cluster-dot-online' : 'cluster-dot-offline'}"
    title="${n.online ? 'online' : 'offline'}"></span>`;
  const sysHtml = sys.cpu_percent == null
    ? '<div class="node-card-empty">No stats yet</div>'
    : _meter('CPU', sys.cpu_percent, `${Math.round(sys.cpu_percent)}%`)
      + _meter('RAM', sys.ram_percent, `${_gb(sys.ram_used_mb)} / ${_gb(sys.ram_total_mb)} GB`);
  const filter = window.dashNodeFilter;
  const selected = cluster && filter === n.id;
  const filterBtn = cluster
    ? `<button type="button" class="ic-btn node-filter-btn${selected ? ' is-active' : ''}" data-node-id="${escHtml(n.id)}"
        title="${selected ? 'Show all systems' : `Show only ${escHtml(n.name || '')}'s GPUs and instances`}"
        aria-pressed="${selected}"><i class="fa-solid fa-filter"></i></button>`
    : '';
  const stopAllBtn = n.online
    ? `<button type="button" class="ic-btn ic-btn-danger node-stop-all-btn" data-node-id="${escHtml(n.id || '')}"
        data-node-name="${escHtml(n.name || '')}" title="Stop all instances on ${escHtml(n.name || '')}"
        ${running ? '' : 'disabled'}><i class="fa-solid fa-power-off"></i></button>`
    : '';
  const actions = (filterBtn || stopAllBtn) ? `<div class="ic-actions node-card-actions">${filterBtn}${stopAllBtn}</div>` : '';
  const dimmed = cluster && filter && !selected;
  return `<article class="node-card${n.online ? '' : ' is-offline'}${selected ? ' is-selected' : ''}${dimmed ? ' is-dimmed' : ''}">
    <div class="node-card-head">
      ${dot}
      <span class="node-card-name">${escHtml(n.name || '')}</span>
      ${cluster && n.self ? '<span class="node-card-tag">this node</span>' : ''}
      ${actions}
    </div>
    <div class="node-card-meta">${meta}</div>
    <div class="node-card-sys">${sysHtml}</div>
  </article>`;
}

function renderDashNodes() {
  const host = document.getElementById('dash-nodes');
  if (!host) return;
  const cs = window.clusterState || {};
  const cluster = !!(cs.enabled && (cs.nodes || []).length);
  const nodes = _dashNodes();
  if (window.dashNodeFilter && !nodes.some(n => n.id === window.dashNodeFilter)) {
    window.dashNodeFilter = null;
    if (typeof renderInstances === 'function') renderInstances();
  }
  const searching = !!(window.dashSearch || '').trim();
  const shownNodes = nodes.filter(n => dashMatches(`${n.name} ${n.self ? 'this node' : ''}`));
  host.innerHTML = shownNodes.map(n => _nodeCard(n, cluster)).join('')
    || (searching ? '<div class="dash-empty">No systems match.</div>' : '');
  _dashFilterChips(nodes);
  const gpuNodes = window.dashNodeFilter ? nodes.filter(n => n.id === window.dashNodeFilter) : nodes;
  const meta = document.getElementById('dash-systems-meta');
  if (meta) meta.textContent = `${nodes.length} system${nodes.length !== 1 ? 's' : ''}`;

  // Collapsed summary: a chip per system.
  const sysSum = document.getElementById('dash-systems-summary');
  if (sysSum) {
    sysSum.innerHTML = nodes.map(n => {
      const s = n.system || {};
      const stats = s.cpu_percent == null ? '<span class="sum-muted">no stats</span>'
        : `<span class="sum-k">CPU</span> ${Math.round(s.cpu_percent)}%`
          + ` <span class="sum-k">RAM</span> ${Math.round(s.ram_percent)}%`;
      return `<span class="sum-chip${n.online ? '' : ' is-offline'}">
        <span class="cluster-dot ${n.online ? 'cluster-dot-online' : 'cluster-dot-offline'}"></span>
        <span class="sum-name">${escHtml(n.name || '')}</span>${stats}</span>`;
    }).join('');
  }

  // GPUs: one equal tile each, grouped by node (in node order), then index.
  const gpuHost = document.getElementById('dash-gpus');
  if (!gpuHost) return;
  const anyUnused = gpuNodes.some(n => n.gpus.some(g => g.excluded));
  const hideUnused = anyUnused && hideUnusedGpus();
  const shownGpus = n => [...n.gpus].sort((a, b) => (a.index ?? 0) - (b.index ?? 0))
    .filter(g => !(hideUnused && g.excluded));
  const unusedBtn = document.getElementById('dash-gpus-unused');
  if (unusedBtn) {
    unusedBtn.hidden = !anyUnused;
    unusedBtn.setAttribute('aria-pressed', String(hideUnused));
    const count = gpuNodes.reduce((s, n) => s + n.gpus.filter(g => g.excluded).length, 0);
    unusedBtn.innerHTML = hideUnused
      ? `<i class="fa-solid fa-eye"></i> Show unused GPUs (${count})`
      : '<i class="fa-solid fa-eye-slash"></i> Hide unused GPUs';
  }
  const tiles = [];
  gpuNodes.forEach(n => {
    shownGpus(n)
      .filter(g => dashMatches(`${n.name} gpu ${g.index} gpu${g.index} ${g.name || ''}`))
      .forEach(g => tiles.push(_gpuTile(g, n, cluster)));
  });
  const section = document.getElementById('dash-gpus-section');
  // Hide the section only when no system has a GPU; a filtered node without
  // one gets a note instead, so the filter chip stays reachable.
  if (section) section.hidden = !nodes.some(n => n.gpus.length);
  if (!tiles.length && (window.dashNodeFilter || searching || hideUnused)) {
    const why = searching ? 'No GPUs match.'
      : (hideUnused && gpuNodes.some(n => n.gpus.length)) ? 'Only unused GPUs here, and they are hidden.'
      : 'No GPUs on this system.';
    tiles.push(`<div class="dash-empty">${why}</div>`);
  }
  // Few GPUs: tiles as wide as the system cards. Many: a denser grid.
  gpuHost.classList.toggle('is-dense', tiles.length > 8);
  gpuHost.innerHTML = tiles.join('');

  // Collapsed summary: one mini VRAM bar per GPU, grouped by node.
  const gpuSum = document.getElementById('dash-gpus-summary');
  if (gpuSum) {
    gpuSum.innerHTML = gpuNodes.filter(n => shownGpus(n).length).map(n => {
      const bars = shownGpus(n).map(g => {
        const pct = g.memory_total_mb ? clampPercent((g.memory_used_mb / g.memory_total_mb) * 100) : 0;
        const temp = Number.isFinite(g.temperature_c) ? `, ${g.temperature_c}°C` : '';
        const unused = g.excluded ? ' (not used by instances)' : '';
        const title = `${n.name} / GPU ${g.index}: ${g.name || ''}${unused} - VRAM ${Math.round(pct)}%, core ${g.utilization_pct ?? 0}%${temp}`;
        return `<span class="sum-gpu${g.excluded ? ' is-unused' : ''}" title="${escHtml(title)}"><span style="height:${Math.max(pct, 4)}%;background:${_pctColor(pct)};"></span></span>`;
      }).join('');
      return `<span class="sum-chip${n.online ? '' : ' is-offline'}">
        ${cluster ? `<span class="sum-name">${escHtml(n.name || '')}</span>` : ''}<span class="sum-gpus">${bars}</span></span>`;
    }).join('');
  }
  const gMeta = document.getElementById('dash-gpus-meta');
  if (gMeta) {
    const all = gpuNodes.flatMap(n => shownGpus(n));
    const used = all.reduce((s, g) => s + (g.memory_used_mb || 0), 0);
    const total = all.reduce((s, g) => s + (g.memory_total_mb || 0), 0);
    gMeta.textContent = `${all.length} GPU${all.length !== 1 ? 's' : ''}`
      + (total ? ` · ${_gb(used)} / ${_gb(total)} GB VRAM in use` : '');
  }
}

document.getElementById('dash-nodes')?.addEventListener('click', (e) => {
  const btn = e.target.closest('.node-filter-btn');
  if (btn) setDashNodeFilter(btn.dataset.nodeId);
  const stop = e.target.closest('.node-stop-all-btn');
  if (stop && !stop.disabled) stopAllOnNode(stop.dataset.nodeId || null, stop.dataset.nodeName);
});

// Stop every instance on one node, after a confirmation naming them.
async function stopAllOnNode(nodeId, nodeName) {
  const cs = window.clusterState || {};
  const cluster = !!(cs.enabled && (cs.nodes || []).length);
  const targets = Object.values(instances || {}).filter(i =>
    (!cluster || i._node_id === nodeId) && i.status !== 'stopped' && i.status !== 'stopping');
  if (!targets.length) {
    toast(`Nothing is running on ${nodeName}`, 'info');
    return;
  }
  const names = targets.map(i => `• ${i.model_name} (:${i.port})`).join('\n');
  const ok = await showConfirm(
    `Stop all instances on ${nodeName}?`,
    `This stops ${targets.length} instance${targets.length !== 1 ? 's' : ''}; requests in progress are cut off.\n\n${names}`);
  if (!ok) return;

  const call = (path, opts) => (typeof nodeFetch === 'function') ? nodeFetch(nodeId, path, opts) : apiFetch(path, opts);
  try {
    const res = await call('/api/instances/stop-all', { method: 'POST' });
    if (res && res.ok) {
      const d = await res.json();
      toast(`Stopping ${d.count} instance${d.count !== 1 ? 's' : ''} on ${nodeName}`, 'info');
    } else if (res && (res.status === 404 || res.status === 405)) {
      // A node on an older version: stop them one by one.
      const results = await Promise.all(targets.map(i =>
        call(`/api/instances/${i.id}`, { method: 'DELETE' }).then(r => !!(r && r.ok)).catch(() => false)));
      const done = results.filter(Boolean).length;
      toast(`Stopping ${done} of ${targets.length} instances on ${nodeName}`, done === targets.length ? 'info' : 'error');
    } else {
      toast(`Could not stop the instances on ${nodeName}`, 'error');
    }
  } catch (err) {
    toast(`Error stopping instances on ${nodeName}: ${err.message}`, 'error');
  }
  if (typeof refreshAfterPeerAction === 'function') refreshAfterPeerAction(nodeId);
  if (typeof pollInstances === 'function') await pollInstances();
}
document.getElementById('dash-gpus-unused')?.addEventListener('click', (e) => {
  // Inside a collapsible heading: don't toggle the section.
  e.stopPropagation();
  setHideUnusedGpus(!hideUnusedGpus());
});
document.querySelectorAll('.dash-filter').forEach(el => el.addEventListener('click', (e) => {
  // Inside a collapsible heading: don't toggle the section.
  e.stopPropagation();
  if (e.target.closest('.dash-filter-clear')) setDashNodeFilter(null);
}));

const dashSearchInput = document.getElementById('dash-search');
if (dashSearchInput) {
  if (/Mac|iPhone|iPad/.test(navigator.platform || '')) {
    document.querySelectorAll('.dash-search-kbd').forEach(k => { k.textContent = '⌘ K'; });
  }
  dashSearchInput.addEventListener('input', () => {
    window.dashSearch = dashSearchInput.value;
    renderDashNodes();
    if (typeof renderInstances === 'function') renderInstances();
  });
  dashSearchInput.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      dashSearchInput.value = '';
      dashSearchInput.dispatchEvent(new Event('input'));
      dashSearchInput.blur();
    }
  });
  // Ctrl+K / Cmd+K: focus the search on the current view (Logging has its
  // own); from any other view, go to the dashboard's.
  document.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey && e.key.toLowerCase() === 'k') {
      e.preventDefault();
      // The Logging view has its own search; everywhere else goes to the dashboard's.
      // In the launcher, its library search; on Logging and Models, their own.
      const view = (typeof currentView === 'function') ? currentView() : 'dashboard';
      const own = { logging: 'log-search', models: 'lib-search' }[view];
      const launcherOpen = typeof isLauncherOpen === 'function' && isLauncherOpen();
      const target = launcherOpen ? document.getElementById('model-search')
        : own ? document.getElementById(own) : dashSearchInput;
      if (!launcherOpen && !own && view !== 'dashboard') gotoView('dashboard');
      setTimeout(() => { target.focus(); target.select(); }, 0);
    }
  });
}

renderDashNodes();
// Running counts follow the instance poll.
setInterval(renderDashNodes, 5000);
