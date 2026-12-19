// Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

// -------------------------------------------------------------------------
// Cluster - node registry, per-node system/GPU cards, node badges
// -------------------------------------------------------------------------
// clusterState is read by instances.js (to merge remote instance cards) and by
// system.js (to yield the System/GPU cards to per-node rendering).
window.clusterState = { enabled: false, self_id: null, selfName: null, nodes: [] };

// A node silent for longer than this counts as "long offline". When the cluster
// setting "hide long-offline nodes from monitors" is on, such nodes are dropped
// from the resource-monitoring cards ONLY - they stay in the Cluster nodes list,
// the node selectors, and remain routable. This is the longer companion to the
// server-side online/offline-dot window (NODE_ONLINE_WINDOW_S).
const CLUSTER_STALE_HIDE_S = 600;  // 10 minutes

function isClusterActive() {
  return !!(window.clusterState && window.clusterState.enabled && window.clusterState.nodes.length > 0);
}

// Seconds since this node last heartbeated. Prefers the backend's skew-proof
// DB-clock age (MariaDB sets heartbeat_age_s); falls back to wall-clock from
// last_heartbeat_at (JSON backend / single host). Unknown => treat as stale.
function nodeStaleSeconds(n) {
  if (typeof n.heartbeat_age_s === 'number') return n.heartbeat_age_s;
  if (n.last_heartbeat_at) {
    const t = new Date(n.last_heartbeat_at).getTime();
    if (!isNaN(t)) return (Date.now() - t) / 1000;
  }
  return Infinity;
}

async function loadClusterNodes() {
  let data;
  try {
    // Longer than the standard poll budget: this endpoint probes each peer's
    // reachability inline (2s apiece, 15s cached), so a few peers legitimately
    // take a couple of seconds on a cold cache.
    const res = await apiFetch('/api/cluster/nodes', pollOpts(15000));
    if (!res) return;
    data = await res.json();
  } catch (e) {
    return;
  }

  const nodes = data.nodes || [];
  const self = nodes.find(n => n.is_self);
  window.clusterState = {
    enabled: !!data.enabled,
    self_id: data.self_id || null,
    selfName: self ? self.node_name : null,
    nodes,
  };
  window.__clusterActive = isClusterActive();

  renderClusterTab(data);
  renderNodeMenu();
  populateNodeSelects();
  if (isClusterActive()) {
    renderClusterStats(nodes);
    // Keep the library's ghost (other-node) entries fresh.
    if (typeof renderModels === 'function') renderModels();
  }
}

// -------------------------------------------------------------------------
// Header node menu: the cluster's nodes at a glance
// -------------------------------------------------------------------------
function renderNodeMenu() {
  const menu = document.getElementById('node-menu');
  const sep = document.getElementById('node-menu-sep');
  if (!menu) return;
  const cs = window.clusterState || {};
  const active = isClusterActive();
  menu.hidden = !active;
  if (sep) sep.hidden = !active;
  if (!active) return;

  const nodes = cs.nodes || [];
  const online = nodes.filter(n => n.online).length;
  document.getElementById('node-menu-label').textContent =
    `${online}/${nodes.length} node${nodes.length !== 1 ? 's' : ''}`;
  const dot = document.getElementById('node-menu-dot');
  if (dot) {
    dot.className = `cluster-dot ${online === nodes.length ? 'cluster-dot-online'
      : online ? 'cluster-dot-partial' : 'cluster-dot-offline'}`;
  }

  const panel = document.getElementById('node-menu-panel');
  panel.innerHTML = nodes.map(n => {
    const snap = n.snapshot || {};
    const running = (snap.instances || []).filter(i => i.status !== 'stopped' && i.status !== 'sleeping').length;
    const gpus = (snap.gpus || []).length;
    const hb = (n.heartbeat_age_s != null) ? `${Math.max(0, Math.round(n.heartbeat_age_s))}s ago` : '';
    const reach = (!n.is_self && n.online && !n.reachable)
      ? '<span class="node-menu-warn" title="Not reachable over HTTP from this node">unreachable</span>' : '';
    return `<div class="node-menu-item">
      ${nodeOnlineDot(n)}
      <div class="node-menu-main">
        <div class="node-menu-name">${escHtml(n.node_name || '')}${n.is_self ? ' <span class="node-card-tag">this node</span>' : ''} ${reach} ${nodeVersionTag(n)}</div>
        <div class="node-menu-sub">${escHtml(n.vendor || 'cpu')} · ${gpus} GPU${gpus !== 1 ? 's' : ''} · ${running} running${hb ? ` · ${n.online ? 'seen' : 'last seen'} ${hb}` : ''}</div>
      </div>
    </div>`;
  }).join('') + `<a class="node-menu-foot" href="#/settings/cluster">Cluster settings</a>`;
}

(function bindNodeMenu() {
  const btn = document.getElementById('btn-node-menu');
  const panel = document.getElementById('node-menu-panel');
  if (!btn || !panel) return;
  const setOpen = (open) => {
    panel.hidden = !open;
    btn.setAttribute('aria-expanded', open ? 'true' : 'false');
  };
  btn.addEventListener('click', (e) => { e.stopPropagation(); setOpen(panel.hidden); });
  panel.addEventListener('click', (e) => {
    if (e.target.closest('.node-menu-foot')) {
      setOpen(false);
    } else {
      e.stopPropagation();
    }
  });
  document.addEventListener('click', () => setOpen(false));
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') setOpen(false); });
})();

// -------------------------------------------------------------------------
// Node targeting - route a control call to a chosen node via the peer proxy
// -------------------------------------------------------------------------
function clusterProxyBase(nodeId) {
  const cs = window.clusterState;
  if (!cs || !cs.enabled || !nodeId || nodeId === cs.self_id) return '';
  return `/api/cluster/nodes/${nodeId}/proxy`;
}

// Like apiFetch, but targets nodeId. Local/self calls hit this node directly.
function nodeFetch(nodeId, path, opts) {
  return apiFetch(clusterProxyBase(nodeId) + path, opts);
}

function selectedNodeValue(selectId) {
  const cs = window.clusterState || {};
  if (!isClusterActive()) return cs.self_id || null;
  const sel = document.getElementById(selectId);
  return (sel && sel.value) || cs.self_id || null;
}

function getLaunchNode() { return selectedNodeValue('f-node'); }
function getImagesNode() { return selectedNodeValue('images-node'); }
function getDownloadNode() { return selectedNodeValue('d-node'); }
function getRuntimeNode() { return selectedNodeValue('runtime-node'); }

function nodeNameById(nodeId) {
  const cs = window.clusterState || {};
  const n = (cs.nodes || []).find(x => x.node_id === nodeId);
  return n ? n.node_name : null;
}

// " on <node>" for toasts when an action targets a peer; "" for self/single-node.
function nodeSuffix(nodeId) {
  const cs = window.clusterState || {};
  if (!isClusterActive() || !nodeId || nodeId === cs.self_id) return '';
  const name = nodeNameById(nodeId);
  return name ? ` on ${name}` : '';
}

// Fill every .node-select with the current node list; hide the selectors
// entirely when clustering is inactive so single-node UI is unchanged.
function populateNodeSelects() {
  const cs = window.clusterState || {};
  const active = isClusterActive();
  document.querySelectorAll('.node-select-row').forEach(row => { row.hidden = !active; });
  if (!active) return;
  ['f-node', 'images-node', 'd-node', 'runtime-node'].forEach(id => {
    const sel = document.getElementById(id);
    if (!sel) return;
    const prev = sel.value;
    sel.innerHTML = '';
    (cs.nodes || []).forEach(n => {
      const opt = document.createElement('option');
      opt.value = n.node_id;
      opt.textContent = n.node_name + (n.is_self ? ' (this node)' : '') + (n.online ? '' : ' [offline]');
      sel.appendChild(opt);
    });
    if ((cs.nodes || []).some(n => n.node_id === prev)) sel.value = prev;
    else if (cs.self_id) sel.value = cs.self_id;
  });
  applyPendingLaunchNode();
  document.dispatchEvent(new Event('cluster-nodes-updated'));
}

// Cross-node "Use" on a peer's completed download reloads with ?launch_node=<id>
// so the file's owning node is preselected in the launch form. Apply it once, the
// first time the selects are populated, then let the user's choice stand.
let _appliedLaunchNodeParam = false;
function applyPendingLaunchNode() {
  if (_appliedLaunchNodeParam) return;
  const want = new URLSearchParams(location.search).get('launch_node');
  if (!want) { _appliedLaunchNodeParam = true; return; }
  const sel = document.getElementById('f-node');
  if (!sel || !sel.options.length) return;  // not populated yet; try next poll
  if ([...sel.options].some(o => o.value === want)) {
    sel.value = want;
    if (typeof onLaunchNodeChanged === 'function') onLaunchNodeChanged();
    else if (typeof updatePortSuggestion === 'function') updatePortSuggestion();
  }
  _appliedLaunchNodeParam = true;
}

// -------------------------------------------------------------------------
// Cluster settings tab
// -------------------------------------------------------------------------
function renderClusterTab(data) {
  const disabledHint = document.getElementById('cluster-disabled-hint');
  const selfCard = document.getElementById('cluster-self-card');
  const nodesLabel = document.getElementById('cluster-nodes-label');
  const list = document.getElementById('cluster-nodes-list');
  if (!list) return;

  if (!data.enabled) {
    if (disabledHint) disabledHint.hidden = false;
    if (selfCard) selfCard.hidden = true;
    if (nodesLabel) nodesLabel.hidden = true;
    list.innerHTML = '';
    return;
  }
  if (disabledHint) disabledHint.hidden = true;
  if (nodesLabel) nodesLabel.hidden = false;

  const nodes = data.nodes || [];
  const self = nodes.find(n => n.is_self);
  if (selfCard && self) {
    selfCard.hidden = false;
    selfCard.innerHTML = `
      <section class="set-group">
        <h4>This node</h4>
        <div class="set-rows">
          <div class="set-row"><div class="set-text"><span class="set-label">Name</span></div>
            <div class="set-control"><strong>${escHtml(self.node_name || '')}</strong> ${nodeOnlineDot(self)}</div></div>
          <div class="set-row"><div class="set-text"><span class="set-label">Advertise URL</span><p class="set-help">How the other nodes reach this one.</p></div>
            <div class="set-control"><code class="set-code">${escHtml(self.advertise_url || '(not set)')}</code></div></div>
          <div class="set-row"><div class="set-text"><span class="set-label">GPU vendor</span></div>
            <div class="set-control">${escHtml(self.vendor || 'cpu')}</div></div>
          <div class="set-row"><div class="set-text"><span class="set-label">Default image</span></div>
            <div class="set-control"><code class="set-code">${escHtml(self.llama_image || '')}</code></div></div>
        </div>
      </section>`;
  }

  list.innerHTML = nodes.map(n => {
    const snap = n.snapshot || {};
    const instCount = (snap.instances || []).filter(i => i.status !== 'stopped' && i.status !== 'sleeping').length;
    // Prefer the DB-clock age (skew-proof) over a wall-clock timestamp.
    const age = n.heartbeat_age_s;
    const hb = age == null
      ? (n.last_heartbeat_at ? new Date(n.last_heartbeat_at).toLocaleString() : '-')
      : age < 90 ? `${Math.max(0, Math.round(age))}s ago`
      : age < 5400 ? `${Math.round(age / 60)} min ago`
      : age < 172800 ? `${Math.round(age / 3600)} h ago`
      : `${Math.round(age / 86400)} days ago`;
    const selfTag = n.is_self ? '<span class="node-card-tag">this node</span>' : '';
    return `<div class="tbl-row tbl-nodes${n.online ? '' : ' is-offline'}">
      <span class="tbl-name">${nodeOnlineDot(n)} ${escHtml(n.node_name || '')} ${selfTag}</span>
      <code class="tbl-mono" title="${escHtml(n.advertise_url || '')}">${escHtml(n.advertise_url || '(no url)')}</code>
      <span class="tbl-muted">${escHtml(n.vendor || 'cpu')}</span>
      <span class="tbl-muted">${instCount}</span>
      <span class="tbl-muted">${n.online ? '' : 'last seen '}${escHtml(hb)} ${nodeReachBadge(n)} ${nodeVersionTag(n)}</span>
    </div>`;
  }).join('');
}

function nodeOnlineDot(n) {
  const cls = n.online ? 'cluster-dot-online' : 'cluster-dot-offline';
  const title = n.online ? 'online' : 'offline';
  return `<span class="cluster-dot ${cls}" title="${title}"></span>`;
}

// The llamaMan version a node runs (snapshot.system.version), flagged when it
// differs from this node's own: a peer left on another release behaves
// differently and nothing else shows it. A peer on a release that predates the
// field sends none, and then nothing is shown.
function nodeVersionTag(n) {
  const versionOf = (x) => escHtml(String(((x && x.snapshot || {}).system || {}).version || ''));
  const ver = versionOf(n);
  if (!ver) return '';
  const own = versionOf(((window.clusterState || {}).nodes || []).find(x => x.is_self));
  if (n.is_self || !own || ver === own) {
    return `<span class="text-meta">v${ver}</span>`;
  }
  // text-meta keeps the icon and the version on one line.
  return `<span class="text-meta node-menu-warn" title="Runs ${ver}; this node runs ${own}"><i class="fa-solid fa-triangle-exclamation"></i> v${ver}</span>`;
}

// HTTP reachability of a peer FROM this node - the path dispatch/work-stealing
// actually use. A node can heartbeat into the shared DB (so it shows "online")
// while being unreachable over HTTP; that gap silently breaks load balancing,
// so call it out loudly.
function nodeReachBadge(n) {
  if (n.is_self || !n.online) return '';
  if (n.reachable) {
    return `<span class="node-reach is-ok" title="HTTP reachable from this node"><i class="fa-solid fa-check"></i></span>`;
  }
  const why = n.reach_error ? ` (${escHtml(n.reach_error)})` : '';
  return `<span class="node-reach is-bad" title="Not reachable over HTTP from this node: cross-node balancing and work-stealing can't work until this is fixed${why}"><i class="fa-solid fa-triangle-exclamation"></i> unreachable</span>`;
}

// -------------------------------------------------------------------------
// Per-node System + GPU cards (reuses the single-node bar markup)
// -------------------------------------------------------------------------
function renderClusterStats(nodes) {
  if (typeof renderDashNodes === 'function') renderDashNodes();
}

function clusterCoresLabel(n) {
  const cores = ((n.snapshot || {}).system || {}).cpu_cores;
  return cores != null ? `<span class="text-meta">${cores} cores</span>` : '';
}

function barColor(pct) {
  return pct > 90 ? 'var(--red)' : pct > 70 ? 'var(--yellow)' : 'var(--green)';
}

function systemBarsHtml(d) {
  if (!d || d.cpu_percent == null) return '<div class="cluster-stat-empty">No stats</div>';
  const cpuPct = Math.round(d.cpu_percent);
  const ramPct = Math.round(d.ram_percent);
  const ramUsedGB = (d.ram_used_mb / 1024).toFixed(1);
  const ramTotalGB = (d.ram_total_mb / 1024).toFixed(1);
  return `
    <div class="gpu-bar-row">
      <span class="gpu-bar-label">CPU</span>
      <div class="gpu-bar-track"><div class="gpu-bar-fill" style="width:${cpuPct}%;background:${barColor(cpuPct)};"></div></div>
      <span class="gpu-bar-text">${cpuPct}%</span>
    </div>
    <div class="gpu-bar-row">
      <span class="gpu-bar-label">RAM</span>
      <div class="gpu-bar-track"><div class="gpu-bar-fill" style="width:${ramPct}%;background:${barColor(ramPct)};"></div></div>
      <span class="gpu-bar-text">${ramUsedGB} / ${ramTotalGB} GB (${ramPct}%)</span>
    </div>`;
}

function gpuBarsHtml(gpus) {
  if (!gpus || gpus.length === 0) return '<div class="cluster-stat-empty">No GPU detected</div>';
  return gpus.map(gpu => {
    const vramPct = Math.round((gpu.memory_used_mb / gpu.memory_total_mb) * 100);
    const corePct = gpu.utilization_pct ?? 0;
    const tempVal = Number.isFinite(gpu.temperature_c) ? gpu.temperature_c : null;
    const tempColor = tempVal == null ? 'var(--muted)' : tempVal >= 85 ? 'var(--red)' : tempVal >= 75 ? 'var(--yellow)' : 'var(--muted)';
    const tempHtml = tempVal == null
      ? '<span class="gpu-bar-temp" style="color:var(--muted);">-</span>'
      : `<span class="gpu-bar-temp" style="color:${tempColor};">${tempVal}&deg;C</span>`;
    return `
      <div class="gpu-bar-row">
        <div class="gpu-bar-label-col" title="${escHtml(gpu.name)}">
          <span class="gpu-bar-label">GPU ${gpu.index}</span>
          ${tempHtml}
        </div>
        <div style="flex:1;display:flex;flex-direction:column;gap:3px;">
          <div style="display:flex;align-items:center;gap:6px;">
            <span style="font-size:0.75em;width:3em;color:var(--muted);">core</span>
            <div class="gpu-bar-track" style="flex:1;"><div class="gpu-bar-fill" style="width:${corePct}%;background:${barColor(corePct)};"></div></div>
            <span class="gpu-bar-text" style="width:3.5em;">${corePct}%</span>
          </div>
          <div style="display:flex;align-items:center;gap:6px;">
            <span style="font-size:0.75em;width:3em;color:var(--muted);">VRAM</span>
            <div class="gpu-bar-track" style="flex:1;"><div class="gpu-bar-fill" style="width:${vramPct}%;background:${barColor(vramPct)};"></div></div>
            <span class="gpu-bar-text" style="width:3.5em;">${gpu.memory_used_mb} / ${gpu.memory_total_mb} MB</span>
          </div>
        </div>
      </div>`;
  }).join('');
}

// Node badge for instance cards (used by instances.js when cluster is active).
function instanceNodeBadge(inst) {
  if (!isClusterActive() || !inst._node_name) return '';
  return ` <span class="node-badge"><i class="fa-solid fa-server"></i> ${escHtml(inst._node_name)}</span>`;
}

// Queue-group badge for instance cards. Shown whenever share_queue_group is set
// on an instance (independent of cluster mode - share_queue groups instances on
// the same node too), so operators can see at a glance which instances pool
// together. Empty / unset group => no badge.
//
// When the server reports a queue_group_summary (this member's ctx exceeds the
// group's advertised min), the badge appends the min and the capping member so
// operators see at a glance that this instance's extra ctx headroom is unused.
function instanceQueueGroupBadge(inst) {
  const group = (inst.config && inst.config.share_queue_group) || '';
  if (!group) return '';
  const summary = inst.queue_group_summary;
  if (summary && summary.ctx && summary.capped_by) {
    const title = `Queue group '${group}' effective ctx = ${summary.ctx} (capped by ${summary.capped_by})`;
    return ` <span class="node-badge" title="${escHtml(title)}"><i class="fa-solid fa-layer-group"></i> ${escHtml(group)} <span class="muted">· ctx ${summary.ctx}, capped by ${escHtml(summary.capped_by)}</span></span>`;
  }
  return ` <span class="node-badge" title="Queue group"><i class="fa-solid fa-layer-group"></i> ${escHtml(group)}</span>`;
}
