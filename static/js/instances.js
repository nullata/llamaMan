// Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

// -------------------------------------------------------------------------
// Instance polling
// -------------------------------------------------------------------------

async function pollInstances() {
  try {
    const res = await apiFetch('/api/instances', pollOpts());
    const list = await res.json();
    const map = {};
    const cs = window.clusterState;
    const selfName = (cs && cs.selfName) || null;
    const selfId = (cs && cs.self_id) || null;
    list.forEach(i => {
      i._remote = false; i._node_name = selfName; i._node_id = selfId; i._node_online = true;
      map[i.id] = i;
    });

    // In cluster mode, merge the instances published by peer nodes. Their
    // lifecycle lives on the owning node, but we drive it there via the cluster
    // proxy (see nodeFetch), so the controls below are wired to the owner.
    if (cs && cs.enabled) {
      (cs.nodes || []).forEach(n => {
        if (n.node_id === cs.self_id) return;  // self comes from the live call above
        ((n.snapshot || {}).instances || []).forEach(i => {
          map[i.id] = { ...i, _remote: true, _node_name: n.node_name, _node_id: n.node_id, _node_online: n.online };
        });
      });
    }

    instances = map;
    settlePendingActions();
    noteReadyTransitions(map);
    renderInstances();
  } catch (e) { /* ignore */ }
}

// -------------------------------------------------------------------------
// "Model ready" tab-title notification
// -------------------------------------------------------------------------
// Loading a model is the one long, unpredictable wait in this UI, and you spend
// it in another tab. A glyph in the title shows up in the tab strip, needs no
// permission prompt and no setting - it clears itself the moment you look at the
// page. Browsers truncate tab titles hard once you have a few open, so the glyph
// and count lead; the model name is deliberately omitted because it would be the
// first thing cut. Only fires while the tab is hidden: if you're already looking
// at the page, the card's own status badge said it first.
const _baseTitle = document.title;
let _prevInstStatus = {};    // id -> last seen status
let _readyWhileHidden = 0;
let _seeded = false;         // first poll after load only records, never announces

function updateReadyTitle() {
  document.title = _readyWhileHidden > 0
    ? `●${_readyWhileHidden > 1 ? _readyWhileHidden : ''} ${_baseTitle}`
    : _baseTitle;
}

// Two ways to qualify as "just became ready":
//   1. We watched it flip: a known id goes non-healthy -> healthy.
//   2. It showed up already healthy, but only just started.
// Case 2 exists because we frequently never see the `starting` phase at all: a
// peer's instances reach us through its heartbeat snapshot (5-15s behind) and
// browsers throttle timers in hidden tabs, which is exactly when this feature
// matters. Without it, a model launched on another node usually announces
// nothing. The freshness bound is what keeps case 2 honest - a peer returning
// from offline re-introduces all its ids as "new", but those instances started
// long ago, so they stay silent. The very first poll after a page load is
// covered by the same bound for anything older than the window, and by the
// _seeded guard for anything inside it.
const _READY_FRESH_S = 300;

function noteReadyTransitions(map) {
  const next = {};
  let becameReady = 0;
  const nowS = Date.now() / 1000;
  Object.values(map).forEach(i => {
    next[i.id] = i.status;
    const prev = _prevInstStatus[i.id];
    if (i.status !== 'healthy') return;
    if (prev) {
      if (prev !== 'healthy') becameReady++;
    } else if (_seeded && i.started_at && (nowS - i.started_at) < _READY_FRESH_S) {
      becameReady++;
    }
  });
  _prevInstStatus = next;
  _seeded = true;
  if (becameReady > 0 && document.visibilityState === 'hidden') {
    _readyWhileHidden += becameReady;
    updateReadyTitle();
  }
}

document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'visible') {
    _readyWhileHidden = 0;
    updateReadyTitle();
  }
});

async function pollContainerStats() {
  try {
    const res = await apiFetch('/api/instances/container-stats', pollOpts());
    const local = (res && res.ok) ? await res.json() : {};

    // Cluster: a peer's running-instance resource bars need that peer's live
    // container stats (a docker stats call), which is too heavy to ride the 5s
    // heartbeat snapshot. Pull them straight from each online peer - but on a
    // gentler cadence than the local 3s poll so we don't pile load onto peers
    // (peer load is exactly what makes them flap). Stats persist between the
    // throttled refreshes so remote bars don't blink out in between.
    const cs = window.clusterState;
    if (cs && cs.enabled && typeof nodeFetch === 'function') {
      // Nothing to look at while the tab is hidden, so don't make peers serve
      // it. (Browsers already throttle background timers, so this mostly stops
      // the backlog that would otherwise fire the instant you tab back.) Stats
      // are left in place rather than cleared so the bars don't blink on return.
      const hidden = document.visibilityState === 'hidden';
      if (!hidden && _peerStatsTick++ % 3 === 0) {  // ~every 9s
        // `online` only means "heartbeated into the shared DB recently" - it is
        // NOT reachability, and a peer can do that while being unreachable over
        // HTTP from here (see probe_peer_reachable in api/cluster.py). Polling
        // those was self-inflicted damage: each call hung, and enough hung calls
        // exhausted the browser's per-origin connections and froze the page.
        // `reachable` is the probe the server already ran for us on this payload.
        const peers = (cs.nodes || []).filter(
          n => n.node_id !== cs.self_id && n.online && n.reachable);
        const next = {};
        await Promise.all(peers.map(async (n) => {
          try {
            const r = await nodeFetch(n.node_id, '/api/instances/container-stats',
                                      pollOpts());
            if (r && r.ok) Object.assign(next, await r.json());
          } catch (e) { /* one peer failing must not blank the others */ }
        }));
        peerContainerStats = next;
      }
    } else {
      peerContainerStats = {};
    }

    // Local wins on the (unexpected) key clash; ids are per-instance uuids.
    containerStats = { ...peerContainerStats, ...local };
    Object.entries(containerStats).forEach(([id, stat]) => {
      document.querySelectorAll(`.inst-card[data-id="${id}"] .inst-resource-line`)
        .forEach(el => { el.innerHTML = formatResourceLine(stat); });
    });
  } catch (e) { /* ignore */ }
}

function formatResourceLine(stat) {
  if (!stat) return '';
  const color = (pct) => pct > 90 ? 'var(--danger)' : pct > 70 ? 'var(--warning)' : 'var(--accent)';
  const row = (label, pct, text) => `<div class="meter">
      <span class="meter-label">${label}</span>
      <div class="meter-track">${pct == null ? '' : `<div class="meter-fill" style="width:${pct}%;background:${color(pct)};"></div>`}</div>
      <span class="meter-text">${text}</span>
    </div>`;
  const rows = [];

  if (stat.cpu_pct != null) {
    const cores = stat.cpu_quota || stat.num_cpus || 1;
    const normalized = stat.cpu_pct / cores;
    rows.push(row('CPU', clampPercent(normalized),
      `${normalized.toFixed(1)}% of ${cores} core${cores !== 1 ? 's' : ''}`));
  }

  if (stat.mem_used_mb != null) {
    const usedGb = (stat.mem_used_mb / 1024).toFixed(1);
    if (stat.mem_limit_mb > 0) {
      rows.push(row('RAM', clampPercent((stat.mem_used_mb / stat.mem_limit_mb) * 100),
        `${usedGb} / ${(stat.mem_limit_mb / 1024).toFixed(1)} GB`));
    } else {
      rows.push(row('RAM', null, `${usedGb} GB`));
    }
  }

  if (stat.gpus && stat.gpus.length > 0) {
    rows.push(`<div class="ic-gpus"><i class="fa-solid fa-microchip"></i> ${stat.gpus.map(escHtml).join(', ')}</div>`);
  }

  return rows.join('');
}

const INST_STATUS_LABEL = {
  healthy: 'Ready', starting: 'Starting', stopping: 'Stopping',
  stopped: 'Stopped', sleeping: 'Sleeping',
};

function renderInstances() {
  const count = document.getElementById('instance-count');
  const all = Object.values(instances);
  // "stopping" is transient but still holds resources - group it with active so
  // the card doesn't jump to the bottom mid-transition.
  const active = all.filter(i => i.status !== 'stopped' && i.status !== 'sleeping');
  if (count) {
    count.textContent = `${active.length} instance${active.length !== 1 ? 's' : ''}`;
  }
  const dashMeta = document.getElementById('dash-inst-meta');
  // Dashboard only: narrowed to one node by the system card filter.
  const nodeFilter = window.dashNodeFilter || null;
  const searching = !!(window.dashSearch || '').trim();
  const dashKeep = (i) => (!nodeFilter || i._node_id === nodeFilter)
    && (!searching || typeof dashMatches !== 'function' || dashMatches([
      i.model_name, i._node_name, i.status, INST_STATUS_LABEL[i.status], `:${i.port}`, i.port,
      i.engine, (i.config && i.config.share_queue_group) || '',
    ].join(' ')));
  const dashAll = all.filter(dashKeep);
  const dashActive = dashAll.filter(i => i.status !== 'stopped' && i.status !== 'sleeping');
  if (dashMeta) dashMeta.textContent = dashAll.length ? `${dashActive.length} running · ${dashAll.length} total` : '';

  // Collapsed summary on the dashboard: a chip per instance (active first).
  const dashSum = document.getElementById('dash-inst-summary');
  if (dashSum) {
    const shown = [...dashActive, ...dashAll.filter(i => i.status === 'sleeping'), ...dashAll.filter(i => i.status === 'stopped')];
    const max = 6;
    dashSum.innerHTML = shown.slice(0, max).map(i =>
      `<span class="sum-chip sum-inst is-${escHtml(i.status)}${instanceBusy(i) ? ' is-busy' : ''}" title="${escHtml(i.model_name)} - ${escHtml(INST_STATUS_LABEL[i.status] || i.status)}${instanceBusy(i) ? ', serving a request' : ''}">
        <span class="ic-dot"></span><span class="sum-name">${escHtml(i.model_name)}</span></span>`).join('')
      + (shown.length > max ? `<span class="sum-more">+${shown.length - max}</span>` : '');
  }

  // Active first, then sleeping, then stopped.
  const ordered = [
    ...active,
    ...all.filter(i => i.status === 'sleeping'),
    ...all.filter(i => i.status === 'stopped'),
  ];
  document.querySelectorAll('.instance-list').forEach(c => {
    if (c.id === 'dash-instance-container' && (nodeFilter || searching)) {
      const list = ordered.filter(dashKeep);
      if (!list.length) {
        c.innerHTML = searching
          ? '<div class="inst-empty"><i class="fa-solid fa-magnifying-glass"></i><span>No instances match.</span></div>'
          : '<div class="inst-empty"><i class="fa-solid fa-filter"></i><span>No instances on this system.</span></div>';
        return;
      }
      renderInstanceList(c, list);
    } else {
      renderInstanceList(c, ordered);
    }
  });
}

function renderInstanceList(container, ordered) {
  if (ordered.length === 0) {
    container.innerHTML = '<div class="inst-empty"><i class="fa-solid fa-server"></i>'
      + '<span>No instances yet.</span><a href="#/launch">Launch one</a></div>';
    return;
  }
  container.querySelector('.inst-empty')?.remove();

  const ids = new Set(ordered.map(i => i.id));
  container.querySelectorAll('.inst-card').forEach(el => {
    if (!ids.has(el.dataset.id)) el.remove();
  });

  // Patch existing cards in place rather than rebuilding them: a rebuilt card
  // restarts its animations (spinners, the busy dot), drops hover and focus,
  // and flickers on every poll.
  let prev = null;
  ordered.forEach(inst => {
    let card = container.querySelector(`.inst-card[data-id="${inst.id}"]`);
    if (!card) {
      card = document.createElement('article');
      card.dataset.id = inst.id;
    }
    const cls = `inst-card is-${inst.status}${inst._remote ? ' is-remote' : ''}${instanceBusy(inst) ? ' is-busy' : ''}`;
    if (card.className !== cls) card.className = cls;
    const tpl = document.createElement('div');
    tpl.innerHTML = instanceCardHtml(inst);
    morphChildren(card, tpl);
    // Move only cards that are out of order; re-inserting a node also
    // restarts its animations.
    const ref = prev ? prev.nextSibling : container.firstChild;
    if (card !== ref) container.insertBefore(card, ref);
    prev = card;
  });

  // One delegated listener per list, so patched cards keep working.
  // data-node routes the call to the owning node, if remote.
  if (!container._instClicks) {
    container._instClicks = true;
    container.addEventListener('click', (e) => {
      const btn = e.target.closest('.ic-btn');
      if (!btn || btn.disabled || !container.contains(btn)) return;
      const { id, node } = btn.dataset;
      if (btn.classList.contains('btn-stop')) runInstanceAction(btn, 'stop', () => stopInstance(id, node));
      else if (btn.classList.contains('btn-remove')) runInstanceAction(btn, 'remove', () => removeInstance(id, node));
      else if (btn.classList.contains('btn-restart')) runInstanceAction(btn, 'restart', () => restartInstance(id, node));
      else if (btn.classList.contains('btn-logs')) openLogModal('instance', id, node);
      else if (btn.classList.contains('btn-stats')) openStatsModal(id, btn.dataset.model, node);
      else if (btn.classList.contains('btn-config')) openInstanceConfig(btn.dataset.path, node);
    });
  }
}

// Open the Launch form on an instance's model with its saved preset - the
// same state as picking the model in the library - on the node it runs on.
async function openInstanceConfig(modelPath, nodeId) {
  if (!modelPath) {
    toast('This instance has no model path', 'error');
    return;
  }
  const nodeSel = document.getElementById('f-node');
  if (nodeId && nodeSel && !nodeSel.closest('.node-select-row')?.hidden
      && [...nodeSel.options].some(o => o.value === nodeId) && nodeSel.value !== nodeId) {
    nodeSel.value = nodeId;
    if (typeof onLaunchNodeChanged === 'function') await onLaunchNodeChanged();
  }
  const present = (typeof _modelSets === 'function') ? _modelSets().present : (allModels || []);
  const model = present.find(m => m.path === modelPath)
    || { path: modelPath, name: modelPath.split('/').pop().replace(/\.gguf$/i, ''), type: 'gguf' };
  if (typeof gotoView === 'function') gotoView('launch');
  await selectModel(model, document.createElement('div'));
  if (typeof renderModels === 'function') renderModels();  // highlight it in the library
}

// Serving a request right now (its queue reports active slots in use).
function instanceBusy(inst) {
  if (inst.status !== 'healthy') return false;
  return (inst.in_flight || 0) > 0 || !!(inst.queue && inst.queue.active > 0);
}

function _agoShort(ts) {
  const ago = Math.max(0, Math.round((Date.now() / 1000) - ts));
  if (ago < 60) return `${ago}s ago`;
  if (ago < 3600) return `${Math.round(ago / 60)}m ago`;
  return `${Math.round(ago / 3600)}h ago`;
}

function _instMetric(value, unit, label) {
  const has = value != null && value !== '';
  return `<div class="ic-metric">
    <span class="ic-metric-value">${has ? escHtml(String(value)) : '-'}${has && unit ? `<small>${unit}</small>` : ''}</span>
    <span class="ic-metric-label">${label}</span>
  </div>`;
}

// The web URL row is always there so cards line up; a dash when the
// instance has none (no web UI, or not running).
function _instUrlRow(inst) {
  const link = (typeof instanceWebUiLink === 'function') ? instanceWebUiLink(inst) : '';
  if (link) return link.replace('class="meta inst-web-ui">', 'class="meta inst-web-ui"><i class="fa-solid fa-link"></i>');
  const why = inst.web_ui ? 'Available while the instance is running' : 'This instance has no web UI';
  return `<div class="meta inst-web-ui is-empty" title="${why}"><i class="fa-solid fa-link"></i><span>&mdash;</span></div>`;
}

// Lifecycle actions in flight, by instance id. The spinner stays until the
// instance reaches the state the action leads to, not just until the request
// returns: a remote node answers at once and its snapshot catches up later,
// and a woken model still has to load.
const _pendingInstanceActions = new Map();
const PENDING_ACTION_MAX_MS = 15 * 60 * 1000;

async function runInstanceAction(btn, action, fn) {
  const id = btn.dataset.id;
  // A restart whose request went through can still be stopped while the
  // model loads; anything else in flight blocks a second action.
  const cur = _pendingInstanceActions.get(id);
  if (cur && !(cur.sent && action === 'stop')) return;
  const cls = [...btn.classList].filter(c => c !== 'ic-btn').join(' ');
  const entry = { action, cls, title: btn.title, started: Date.now(), left: false };
  _pendingInstanceActions.set(id, entry);
  renderInstances();
  let ok = false;
  try {
    ok = await fn();
  } finally {
    if (!ok) _pendingInstanceActions.delete(id);
    else entry.sent = true;
    settlePendingActions();
    renderInstances();
  }
}

// Clear actions whose instance has arrived. A restart that falls back to
// stopped after it was seen starting has failed, and is done too.
function settlePendingActions() {
  _pendingInstanceActions.forEach((p, id) => {
    const inst = instances[id];
    const st = inst && inst.status;
    if (st === 'starting' || st === 'stopping') p.left = true;
    const done = !inst
      || Date.now() - p.started > PENDING_ACTION_MAX_MS
      || (p.action === 'stop' && st === 'stopped')
      || (p.action === 'restart' && (st === 'healthy' || (p.left && st === 'stopped')));
    if (done) _pendingInstanceActions.delete(id);
  });
}

function instanceCardHtml(inst) {
  const st = inst.status;
  const live = st === 'healthy' || st === 'starting';
  const s = inst.stats || {};
  const nodeAttr = inst._node_id ? ` data-node="${escHtml(inst._node_id)}"` : '';
  const offlineRemote = inst._remote && inst._node_online === false;

  const uptime = (st === 'healthy' || st === 'starting') && inst.started_at
    ? `up ${formatUptime(inst.started_at)}` : '';

  // Actions: logs/stats always; the lifecycle button that applies to the state.
  // Transient "stopping" gets no lifecycle button - the state machine only
  // accepts new transitions once it lands in "stopped".
  let actions;
  if (offlineRemote) {
    actions = `<span class="ic-offline"><i class="fa-solid fa-plug-circle-xmark"></i> ${escHtml(inst._node_name || 'peer node')} offline</span>`;
  } else {
    const btn = (cls, icon, title, extra = '') =>
      `<button class="ic-btn ${cls}" data-id="${inst.id}"${nodeAttr}${extra} title="${title}" aria-label="${title}"><i class="fa-solid ${icon}"></i></button>`;
    // While an action runs, its button alone stands in for the lifecycle
    // buttons and spins - also through the starting/stopping states, which
    // would otherwise swap it for a different button mid-action.
    const pending = _pendingInstanceActions.get(inst.id);
    const lifecycle = pending
      ? [
        btn(`${pending.cls} is-pending`, 'fa-spinner', pending.title, ' disabled'),
        (pending.sent && pending.action === 'restart' && st === 'starting')
          ? btn('ic-btn-danger btn-stop', 'fa-stop', 'Stop') : '',
      ]
      : [
        (st === 'stopped' || st === 'sleeping') ? btn('ic-btn-primary btn-restart', 'fa-play', st === 'sleeping' ? 'Wake' : 'Restart') : '',
        (st !== 'stopped' && st !== 'stopping') ? btn('ic-btn-danger btn-stop', 'fa-stop', 'Stop') : '',
        st === 'stopped' ? btn('ic-btn-danger btn-remove', 'fa-trash', 'Remove from list') : '',
      ];
    actions = [
      btn('btn-logs', 'fa-terminal', 'Logs'),
      btn('btn-stats', 'fa-chart-line', 'Stats', ` data-model="${escHtml(inst.model_name)}"`),
      // A Strata instance runs /strata/<name>; its preset, name and library
      // entry belong to the GGUF it was launched from.
      btn('btn-config', 'fa-sliders', 'Model settings', ` data-path="${escHtml((inst.config || {}).engine_source_path || inst.model_path || '')}"`),
      ...lifecycle,
    ].join('');
  }

  const tags = [
    (typeof instanceEngineBadge === 'function') ? instanceEngineBadge(inst) : '',
    (typeof instanceNodeBadge === 'function') ? instanceNodeBadge(inst) : '',
    (typeof instanceQueueGroupBadge === 'function') ? instanceQueueGroupBadge(inst) : '',
    s.crash_count ? ` <span class="badge badge-danger">${s.crash_count} crash${s.crash_count > 1 ? 'es' : ''}</span>` : '',
  ].join('');

  const metrics = `<div class="ic-metrics">
    ${_instMetric(s.last_tokens_per_sec, '', 'tok/s')}
    ${_instMetric(s.last_ttft_ms, 'ms', 'TTFT')}
    ${_instMetric(s.total_requests || 0, '', 'requests')}
    ${_instMetric(s.model_load_time_s, 's', 'load')}
  </div>`;

  // Queue (instances with a concurrency limit): the bar is slots in use; the
  // text adds requests waiting for one. Amber when every slot is busy, red
  // once requests are queuing.
  const q = inst.queue;
  let queue = '';
  if (q && live && q.max_concurrent > 0) {
    const pct = clampPercent((q.active / q.max_concurrent) * 100);
    const color = q.queued > 0 ? 'var(--danger)' : q.active >= q.max_concurrent ? 'var(--warning)' : 'var(--accent)';
    const waiting = q.queued > 0 ? ` · <span class="ic-queue-waiting">${q.queued} waiting</span>` : '';
    queue = `<div class="meter" title="Max ${q.max_concurrent} at once, up to ${q.max_queue_depth} may wait">
      <span class="meter-label">Slots</span>
      <div class="meter-track"><div class="meter-fill" style="width:${pct}%;background:${color};"></div></div>
      <span class="meter-text">${q.active} of ${q.max_concurrent} busy${waiting}</span>
    </div>`;
  } else if (live && (inst.in_flight || 0) > 0) {
    queue = `<div class="ic-inflight"><i class="fa-solid fa-arrow-right-arrow-left"></i> ${inst.in_flight} request${inst.in_flight === 1 ? '' : 's'} in progress</div>`;
  }

  const resources = live ? formatResourceLine(containerStats[inst.id] || null) : '';
  const serverLabel = instanceServerLabel(inst);
  const port = inst.internal_port != null
    ? `<span title="Public port -> ${escHtml(serverLabel)} port">:${inst.port} &rarr; ${escHtml(serverLabel)} :${inst.internal_port}</span>`
    : `<span>:${inst.port}</span>`;
  const foot = [
    port,
    inst.container_id ? `<span title="Container">${escHtml(inst.container_id.slice(0, 12))}</span>` : '',
    inst.last_request_at ? `<span>last request ${_agoShort(inst.last_request_at)}</span>` : '',
  ].filter(Boolean).join('<span class="ic-sep">·</span>');

  return `
    <div class="ic-head">
      <span class="ic-status"${instanceBusy(inst) ? ' title="Serving a request"' : ''}><span class="ic-dot"></span>${INST_STATUS_LABEL[st] || escHtml(st)}</span>
      ${uptime ? `<span class="ic-uptime">${uptime}</span>` : ''}
      <div class="ic-actions">${actions}</div>
    </div>
    <div class="ic-title" title="${escHtml(inst.model_name)}">${escHtml(inst.model_name)}</div>
    ${tags.trim() ? `<div class="ic-tags">${tags}</div>` : ''}
    ${_instUrlRow(inst)}
    ${(typeof instanceLoadStageLine === 'function') ? instanceLoadStageLine(inst) : ''}
    ${metrics}
    <div class="ic-resources"><div class="inst-resource-line">${resources}</div>${queue}</div>
    <div class="ic-foot">${foot}</div>`;
}

// -------------------------------------------------------------------------
// Instance actions
// -------------------------------------------------------------------------
function nodeFetchOr(nodeId, path, opts) {
  // Route to the owning node when clustering is active; a no-op (direct local
  // call) for self/single-node. nodeFetch lives in cluster.js (always loaded).
  return (typeof nodeFetch === 'function') ? nodeFetch(nodeId, path, opts) : apiFetch(path, opts);
}

function nodeLabel(nodeId) {
  return (typeof nodeSuffix === 'function') ? nodeSuffix(nodeId) : '';
}

// Peer actions land in the owning node's heartbeat snapshot, which A polls
// on a 5s tick - so a successful action would otherwise take up to ~10s to be
// visible on this node's UI. The owning node now publishes a fresh heartbeat
// inline as part of the state transition (see _publish_cluster_heartbeat_safe
// in api/instances.py); calling loadClusterNodes() here pulls that fresh
// snapshot into clusterState immediately, and the next pollInstances tick
// renders it. No-op cost for local actions (no cluster tab wiring).
function refreshAfterPeerAction(nodeId) {
  if (!nodeId) return;
  if (typeof loadClusterNodes === 'function') loadClusterNodes();
}

async function stopInstance(id, nodeId) {
  try {
    const res = await nodeFetchOr(nodeId, `/api/instances/${id}`, { method: 'DELETE' });
    // 202 is the new normal (async stop scheduled); 200 kept for compat with
    // any old peer still running the sync path.
    if (res.ok) {
      toast('Instance stopping' + nodeLabel(nodeId), 'info');
      refreshAfterPeerAction(nodeId);
      await pollInstances();
      await updatePortSuggestion();
      return true;
    }
    toast('Failed to stop instance', 'error');
  } catch (e) {
    toast('Error stopping instance: ' + e.message, 'error');
  }
  return false;
}

async function restartInstance(id, nodeId) {
  try {
    const attemptRestart = async (confirmOvercommit = false) => {
      const res = await nodeFetchOr(nodeId, `/api/instances/${id}/restart`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(confirmOvercommit ? { confirm_overcommit: true } : {}),
      });
      const data = await readApiResponse(res);
      if (!res.ok && data.confirm_required) {
        const ok = await showConfirm('Launch Beyond Limit', data.error);
        if (!ok) return { cancelled: true };
        return await attemptRestart(true);
      }
      return { res, data };
    };

    const result = await attemptRestart();
    if (result.cancelled) return false;

    const { res, data } = result;
    if (res.ok) {
      const msg = data.internal_port != null
        ? `Instance restarted: public ${data.port}, ${instanceServerLabel(data)} ${data.internal_port}`
        : `Instance restarted on port ${data.port}`;
      toast(msg + nodeLabel(nodeId), 'success');
      refreshAfterPeerAction(nodeId);
      await pollInstances();
      await updatePortSuggestion();
      return true;
    }
    toast(`Restart failed: ${data.error}`, 'error');
  } catch (e) {
    toast('Error restarting: ' + e.message, 'error');
  }
  return false;
}

async function removeInstance(id, nodeId) {
  try {
    const res = await nodeFetchOr(nodeId, `/api/instances/${id}/remove`, { method: 'DELETE' });
    if (res.ok) {
      toast('Instance removed' + nodeLabel(nodeId), 'info');
      refreshAfterPeerAction(nodeId);
      await pollInstances();
      return true;
    }
    const data = await readApiResponse(res);
    toast(`Cannot remove: ${data.error}`, 'error');
  } catch (e) {
    toast('Error removing instance: ' + e.message, 'error');
  }
  return false;
}

// -------------------------------------------------------------------------
// Launch form
// -------------------------------------------------------------------------
// Expand/collapse a launch section's body. The inner element clips its overflow
// while the height animates (so it doesn't spill over the fields below); once
// fully open we switch to overflow:visible so upward info-tip tooltips on the
// first field row aren't cut off at the section's top edge.
function toggleLaunchSectionReveal(reveal, open) {
  if (!reveal) return;
  if (!open) {
    reveal.classList.remove('reveal-expanded');
    reveal.classList.remove('open');
    return;
  }
  reveal.classList.add('open');
  if (reveal.classList.contains('reveal-expanded')) return;
  // No transition to wait on (unsupported/disabled) — unclip immediately.
  if (parseFloat(getComputedStyle(reveal).transitionDuration) === 0) {
    reveal.classList.add('reveal-expanded');
    return;
  }
  const onEnd = (e) => {
    if (e.target !== reveal || e.propertyName !== 'grid-template-rows') return;
    reveal.removeEventListener('transitionend', onEnd);
    if (reveal.classList.contains('open')) reveal.classList.add('reveal-expanded');
  };
  reveal.addEventListener('transitionend', onEnd);
}

// Anti-Loop section: two independent sub-toggles (DRY sampler + Output Loop
// Detection) each reveal their own settings. Disabled sub-inputs stay in
// the DOM so preset restore works cleanly - we only toggle the reveal + the
// disabled attribute.
function updateAntiLoopState() {
  const dryOn = !!document.getElementById('f-dry-enabled')?.checked;
  toggleLaunchSectionReveal(document.getElementById('dry-sampler-reveal'), dryOn);
  ['f-dry-multiplier', 'f-dry-base', 'f-dry-allowed-length', 'f-dry-penalty-last-n']
    .forEach((id) => {
      const el = document.getElementById(id);
      if (el) el.disabled = !dryOn;
    });
  const ldOn = !!document.getElementById('f-loop-detect-enabled')?.checked;
  toggleLaunchSectionReveal(document.getElementById('loop-detect-reveal'), ldOn);
  [
    'f-loop-detect-min-chunk-chars',
    'f-loop-detect-min-repetitions',
    'f-loop-detect-max-buffer-chars',
    'f-loop-detect-scan-every-n-tokens',
    'f-loop-detect-scan-interval-s',
  ].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.disabled = !ldOn;
  });
}

function updateProxySamplingOverrideState() {
  const enabled = !!document.getElementById('f-proxy-sampling-override-enabled')?.checked;
  toggleLaunchSectionReveal(document.getElementById('proxy-sampling-reveal'), enabled);
  [
    'f-proxy-sampling-temperature',
    'f-proxy-sampling-top-k',
    'f-proxy-sampling-top-p',
    'f-proxy-sampling-presence-penalty',
  ].forEach((id) => {
    const input = document.getElementById(id);
    if (input) input.disabled = !enabled;
  });
}

// --spec-type values that *require* a drafter model passed as -md. All five
// listed types accept one; only draft-mtp falls back to the main model's
// built-in MTP heads when the field is left blank, so every other draft type
// makes the drafter mandatory. Keep this in sync with the SPEC_TYPES_NEEDING_
// DRAFT_MODEL set in core/spec_decoding.py.
const SPEC_TYPES_NEEDING_DRAFT_MODEL = [
  'draft-simple', 'draft-dflash', 'draft-dspark', 'draft-eagle3',
];
const DEFAULT_SPEC_TYPE = 'draft-mtp';

function currentSpecType() {
  return document.getElementById('f-spec-type')?.value || DEFAULT_SPEC_TYPE;
}

function updateSpecState() {
  const enabled = !!document.getElementById('f-spec-enabled')?.checked;
  toggleLaunchSectionReveal(document.getElementById('spec-decoding-reveal'), enabled);
  ['f-spec-type', 'f-spec-draft-n-max', 'f-spec-draft-model'].forEach((id) => {
    const input = document.getElementById(id);
    if (input) input.disabled = !enabled;
  });
  const req = document.getElementById('spec-draft-model-req');
  if (req) req.textContent = SPEC_TYPES_NEEDING_DRAFT_MODEL.includes(currentSpecType())
    ? '(required)'
    : '(optional)';
}

function updateMmprojState() {
  // An engine with its own image input (its imageInput hook, e.g. Strata's
  // Image Input select) gates it instead of mmproj, and the section is always
  // open so that control is reachable.
  const own = (typeof engineUi === 'function' && engineUi(currentLaunchEngine()).imageInput?.()) || null;
  const mmprojOn = !!document.getElementById('f-mmproj-enabled')?.checked;
  const enabled = own ? !!own.enabled : mmprojOn;
  toggleLaunchSectionReveal(document.getElementById('mmproj-reveal'), !!own || mmprojOn);
  const input = document.getElementById('f-mmproj-path');
  if (input) input.disabled = !mmprojOn;
  ['f-pdf-input-enabled', 'f-pdf-extract-text-first'].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.disabled = !!own && !enabled;
  });
  // The master toggle IS the gate for the whole group (mmproj load + PDF
  // endpoint). Clear the PDF sub-toggles on toggle-off so a checked
  // "Accept PDF uploads" can't hide inside the collapsed reveal and trip
  // the pdf_input_enabled-requires-mmproj_enabled guard on save - same
  // reveal-and-clear contract as updateShareQueueClusterRow for Share
  // queue. pdf_dpi / pdf_max_pages keep their values: they're inert
  // without the toggles and re-enabling restores the operator's tuning.
  if (!enabled) {
    const pdfIn = document.getElementById('f-pdf-input-enabled');
    if (pdfIn) pdfIn.checked = false;
    const pdfText = document.getElementById('f-pdf-extract-text-first');
    if (pdfText) pdfText.checked = false;
  }
}

// -------------------------------------------------------------------------
// GPU Settings section
// -------------------------------------------------------------------------
// Which host GPU indices this launch will make visible to llama.cpp inside
// the container. Empty gpu_devices means the node's "GPUs instances may use",
// so we default to every index the target node reports that it doesn't
// exclude (#196). Filters non-numeric junk so a stray typo (e.g. "0, a, 1")
// doesn't blow up the Auto calc.
function _visibleGpuIndicesForLaunch(allGpus) {
  const raw = (document.getElementById('f-gpu-devices')?.value || '').trim();
  if (!raw) return allGpus.filter(g => !g.excluded).map(g => g.index);
  return raw.split(',')
    .map(s => parseInt(s.trim(), 10))
    .filter(n => Number.isInteger(n) && allGpus.some(g => g.index === n));
}

// Grey out (fade + block clicks on) exactly the fields that are no-ops for
// the current launch target: GPU Layers = 0 turns off GPU entirely, and
// Tensor Split needs 2+ visible GPUs to mean anything. Fires on: preset
// load, form reset, target-node change, and direct edits to GPU Layers /
// GPU Devices.
async function updateGpuSettingsState() {
  const section = document.getElementById('gpu-settings-section');
  if (!section) return;

  const nodeId = (typeof _launchNode === 'function') ? _launchNode() : null;
  // Populate the vendor + gpu cache without blocking the first paint.
  const gpus = await fetchGpuInfoCached(nodeId);

  const layersRaw = document.getElementById('f-gpu-layers')?.value;
  const layers = parseInt(layersRaw, 10);
  const engine = currentLaunchEngine();
  const desc = launchEngineDesc();
  // GPU Layers is hidden for an engine that doesn't read it; a 0 left over
  // from another model must not read as CPU-only.
  const cpuOnly = engineReadsField(desc, 'n_gpu_layers') && layers === 0;

  const devicesField  = document.getElementById('f-gpu-devices')?.closest('.form-group');
  const devicesInput  = document.getElementById('f-gpu-devices');
  const splitModeField = document.getElementById('f-split-mode')?.closest('.form-group');
  const tensorGroup   = document.getElementById('f-tensor-split-group');
  const hint          = document.getElementById('gpu-settings-hint');
  const smInput       = document.getElementById('f-split-mode');
  const tsInput       = document.getElementById('f-tensor-split');

  // Device-visibility fields: greyed CPU-only (no GPU at all). GPU Devices is
  // only affected here - Split Mode / Tensor Split get an additional gate below.
  const devicesDisabled = cpuOnly;
  if (devicesField) devicesField.classList.toggle('gpu-field-disabled', devicesDisabled);
  // The .gpu-field-disabled class is visual only (opacity) - we don't kill
  // pointer-events on it because that would also block tooltip hover on the
  // field's info-tip. So we have to disable the input explicitly to actually
  // block interaction.
  if (devicesInput) devicesInput.disabled = devicesDisabled;
  // Blank GPU Devices means the node's "GPUs instances may use": say which
  // GPUs that is when the node leaves some out (#196).
  if (devicesInput) {
    const allowed = gpus.filter(g => !g.excluded).map(g => g.index);
    devicesInput.placeholder = allowed.length && allowed.length < gpus.length
      ? `(node default: ${allowed.join(',')})  e.g. 0  or 0,1`
      : '(all)  e.g. 0  or 0,1';
  }

  // Split Mode + Tensor Split need 2+ visible GPUs to matter. With one
  // visible GPU llama.cpp runs on that single device regardless of the
  // flag, so leaving the controls enabled would contradict the header
  // hint that already says "split mode has no effect".
  const visibleCount = _visibleGpuIndicesForLaunch(gpus).length;
  const splitMeaningful = !devicesDisabled && visibleCount >= 2;
  if (smInput) smInput.disabled = !splitMeaningful;
  if (splitModeField) splitModeField.classList.toggle('gpu-field-disabled', !splitMeaningful);

  // Tensor Split has one more gate: llama.cpp ignores --tensor-split when
  // --split-mode is `none`, so leaving the field editable there would let
  // users type a value that has no effect on the launch.
  const currentSplitMode = smInput?.value || 'layer';
  const tensorMeaningful = splitMeaningful && currentSplitMode !== 'none';
  if (tsInput) tsInput.disabled = !tensorMeaningful;
  if (tensorGroup) tensorGroup.classList.toggle('gpu-field-disabled', !tensorMeaningful);

  // Header hint: honest one-liner about why the section is greyed. Empty when
  // everything is in play so we don't add visual noise for the common case.
  // An engine's own placement fields follow the same state (onGpuState).
  eachEngineUi(u => u.onGpuState && u.onGpuState({ splitMeaningful, visibleCount }));
  const ownHint = engineUi(engine).gpuHint ? engineUi(engine).gpuHint(visibleCount) : null;

  if (hint && ownHint != null) {
    hint.textContent = ownHint;
  } else if (hint && !engineReadsField(desc, 'split_mode')) {
    hint.textContent = visibleCount === 0 ? 'No GPUs detected on the target node.' : '';
  } else if (hint) {
    if (cpuOnly) hint.textContent = 'CPU-only (GPU Layers = 0) — no GPU placement to configure.';
    else if (visibleCount < 2) hint.textContent = visibleCount === 1
      ? 'Single visible GPU - split mode has no effect.'
      : 'No GPUs detected on the target node.';
    else if (currentSplitMode === 'none') hint.textContent = 'Split Mode = None uses a single GPU; Tensor Split is ignored.';
    else hint.textContent = '';
  }

  // Refresh the "empty = auto" preview last, once every disabled flag above
  // is in its final state (refreshTensorSplitAutoPreview keys off tsInput.disabled).
  refreshTensorSplitAutoPreview();
}

// Compute an auto tensor-split vector from the visible GPUs' total VRAM
// (24 GB + 16 GB pair -> "24,16"). Uses total (not free) so the value is
// stable across relaunches - free fluctuates with other workloads on the
// host. Rounds to whole GiB; llama.cpp normalizes the vector so no decimals
// needed. Returns null when the split is not meaningful yet (fewer than 2
// visible GPUs, or missing VRAM data) so callers can decide what to do.
async function computeAutoTensorSplit() {
  const nodeId = (typeof _launchNode === 'function') ? _launchNode() : null;
  const gpus = await fetchGpuInfoCached(nodeId);
  const visibleIdxs = _visibleGpuIndicesForLaunch(gpus);
  const visible = gpus
    .filter(g => visibleIdxs.includes(g.index))
    .sort((a, b) => a.index - b.index);
  if (visible.length < 2) return null;
  if (visible.some(g => !g.memory_total_mb)) return null;
  const weights = visible.map(g => Math.max(1, Math.round(g.memory_total_mb / 1024)));
  return {
    value: weights.join(','),
    weights,
    gpus: visible,
  };
}

// Live preview of what an empty Tensor Split will resolve to at launch. The
// hint updates whenever GPU Devices / Split Mode / GPU Layers change so the
// user always sees what "empty = auto" is going to send.
async function refreshTensorSplitAutoPreview() {
  const hint  = document.getElementById('f-tensor-split-hint');
  const input = document.getElementById('f-tensor-split');
  if (!hint || !input) return;
  // A typed value speaks for itself - don't clutter the field with a hint
  // that describes something the user has already overridden.
  if (input.value.trim() !== '') { hint.textContent = ''; return; }
  // The updater already greyed the field for these cases (Intel / CPU-only /
  // single-GPU / split-mode-none), so a preview there would be misleading.
  if (input.disabled) { hint.textContent = ''; return; }

  const auto = await computeAutoTensorSplit();
  if (!auto) {
    hint.textContent = 'Need at least 2 visible GPUs with readable VRAM to auto-split.';
    return;
  }
  const parts = auto.gpus.map((g, i) => `${auto.weights[i]} GB (GPU ${g.index})`);
  hint.textContent = `→ auto at launch: ${auto.value}   (${parts.join(' : ')} from total VRAM)`;
}

// -------------------------------------------------------------------------
// Model Settings section
// -------------------------------------------------------------------------
// V Cache Type must grey out unless Flash Attention is explicitly On:
// llama-server's llama-context.cpp guard throws "quantized V cache was
// requested, but this requires Flash Attention" if it sees a quantized
// type_v without flash-attn actually enabled. Auto is not a guarantee -
// llama.cpp resolves it per backend and may end up off - so we only unlock
// V quantization on the explicit 'on' value; Off and Auto both lock it.
// K cache has no such guard, so K Cache Type stays enabled regardless.
// If the V dropdown already sat on a quantized value when the user moves
// flash-attn away from On, we snap it back to f16 so the form can never
// submit a combination llama-server would refuse - matches the way the
// other section updaters clear stale state rather than trust the user to
// notice.
const _CACHE_TYPE_QUANTIZED = new Set(['q8_0', 'q5_1', 'q5_0', 'iq4_nl', 'q4_1', 'q4_0']);

function updateModelSettingsState() {
  const flashAttnEl = document.getElementById('f-flash-attn');
  const ctvEl = document.getElementById('f-cache-type-v');
  const ctvGroup = document.getElementById('f-cache-type-v-group');
  const hint = document.getElementById('model-settings-hint');
  if (!flashAttnEl || !ctvEl) return;
  if (!engineReadsField(launchEngineDesc(), 'flash_attn')) {
    // The Flash Attention / V cache rule is llama-server's; those fields are hidden.
    if (hint) hint.textContent = '';
    return;
  }

  const flashOn = flashAttnEl.value === 'on';
  ctvEl.disabled = !flashOn;
  if (ctvGroup) ctvGroup.classList.toggle('gpu-field-disabled', !flashOn);

  // Downgrade a stale quantized V to f16 the moment flash-attn leaves On,
  // so moving it to Auto or Off never leaves the form pointing at a launch
  // llama-server would reject. The user's original pick is not "remembered"
  // and re-applied when flash-attn goes back to On - that would be more
  // magic than the section is worth, and defaulting to f16 matches the safe
  // path.
  if (!flashOn && _CACHE_TYPE_QUANTIZED.has(ctvEl.value)) {
    ctvEl.value = 'f16';
  }

  if (hint) {
    hint.textContent = flashOn
      ? ''
      : 'V Cache Type quantization requires Flash Attention = On.';
  }
}

// Quick Launch and Configure live in the Model Library view's page header:
// they act on the currently selected model, whose preset is already loaded
// into the launch form. Both need a model selected; the Launch view itself
// has its own Launch button, so these only appear where you pick models.
function updateQuickLaunchVisibility() {
  const hasModel = !!document.getElementById('f-model-path')?.value.trim();
  const quick = document.getElementById('btn-quick-launch');
  if (quick) quick.hidden = !hasModel;
  const configure = document.getElementById('btn-configure-model');
  if (configure) configure.hidden = !hasModel;
}

async function updatePortSuggestion() {
  const portField = document.getElementById('f-port');
  if (!portField) return;
  // Port pools are per-node, so ask the node we'd launch on.
  try {
    const node = (typeof getLaunchNode === 'function') ? getLaunchNode() : null;
    const res = await nodeFetch(node, '/api/next-port');
    const data = await res.json();
    portField.value = data.port || 8000;
  } catch (e) {
    portField.value = 8000;
  }
}

// Shared range checks for the proxy-side sampling fields (llama.cpp and
// Strata launch bodies alike). Throws with the user-facing message.
function validateProxySamplingBody(body) {
  if (!Number.isFinite(body.proxy_sampling_temperature) || body.proxy_sampling_temperature < 0 || body.proxy_sampling_temperature > 2) {
    throw new Error('Proxy-side temperature must be between 0 and 2');
  }
  if (!Number.isInteger(body.proxy_sampling_top_k) || body.proxy_sampling_top_k < 0) {
    throw new Error('Proxy-side top k must be an integer >= 0');
  }
  if (!Number.isFinite(body.proxy_sampling_top_p) || body.proxy_sampling_top_p <= 0 || body.proxy_sampling_top_p > 1) {
    throw new Error('Proxy-side top p must be greater than 0 and no more than 1');
  }
  if (!Number.isFinite(body.proxy_sampling_presence_penalty) || body.proxy_sampling_presence_penalty < -2 || body.proxy_sampling_presence_penalty > 2) {
    throw new Error('Proxy-side presence penalty must be between -2 and 2');
  }
  if (!Number.isFinite(body.proxy_sampling_repeat_penalty) || body.proxy_sampling_repeat_penalty < 0 || body.proxy_sampling_repeat_penalty > 2) {
    throw new Error('Proxy-side repeat penalty must be between 0 and 2');
  }
}

function readLaunchForm() {
  // An engine with its own form code builds its own body; any other engine
  // that lists its fields sends only those (engineLaunchBody, at the end).
  const engineHooks = engineUi(currentLaunchEngine());
  if (engineHooks.readLaunchForm) return engineHooks.readLaunchForm();
  const desc = launchEngineDesc();
  const reads = key => engineReadsField(desc, key);
  const ctxSizeRaw = document.getElementById('f-ctx-size').value.trim();
  if (!ctxSizeRaw) {
    throw new Error('Context size is required');
  }
  const ctxSize = parseInt(ctxSizeRaw, 10);
  if (!Number.isInteger(ctxSize) || ctxSize <= 0) {
    throw new Error('Context size must be a positive integer');
  }

  const body = {
    n_gpu_layers: parseInt(document.getElementById('f-gpu-layers').value),
    n_cpu_moe_layers: parseInt(document.getElementById('f-n-cpu-moe')?.value) || 0,
    ctx_size: ctxSize,
    extra_args: document.getElementById('f-extra').value.trim(),
    gpu_devices: document.getElementById('f-gpu-devices').value.trim(),
    split_mode: document.getElementById('f-split-mode').value.trim(),
    tensor_split: document.getElementById('f-tensor-split').value.trim(),
    flash_attn: document.getElementById('f-flash-attn').value,
    reasoning_format: document.getElementById('f-reasoning-format')?.value || 'auto',
    load_mode: document.getElementById('f-load-mode')?.value || 'auto',
    kv_unified: document.getElementById('f-kv-unified')?.value || 'auto',
    thinking_override: document.getElementById('f-thinking-override')?.value || '',
    // Blank token limits are null (inactive), not 0 - 0 means "no thinking"
    // to llama.cpp. Empty number inputs report valueAsNumber === NaN.
    thinking_budget_tokens_override: (() => { const v = parseInt(document.getElementById('f-thinking-budget-override')?.value, 10); return Number.isInteger(v) && v > 0 ? v : null; })(),
    max_tokens_override: (() => { const v = parseInt(document.getElementById('f-max-tokens-override')?.value, 10); return Number.isInteger(v) && v > 0 ? v : null; })(),
    token_limit_mode: document.getElementById('f-token-limit-mode')?.value || 'fill',
    // Only for an engine that reads it: the hidden field may still hold a value.
    loop_count: reads('loop_count') ? document.getElementById('f-loop-count')?.value.trim() || null : null,
    cache_type_k: document.getElementById('f-cache-type-k').value.trim(),
    cache_type_v: document.getElementById('f-cache-type-v').value.trim(),
    idle_timeout_min: parseInt(document.getElementById('f-idle-timeout').value) || 0,
    max_concurrent: parseInt(document.getElementById('f-max-concurrent').value) || 0,
    max_queue_depth: parseInt(document.getElementById('f-max-queue-depth').value) || 200,
    share_queue: document.getElementById('f-share-queue').checked,
    share_queue_group: document.getElementById('f-share-queue-group')?.value.trim() || '',
    share_queue_fallback: document.getElementById('f-share-queue-fallback')?.checked || false,
    auto_restart_on_crash: document.getElementById('f-auto-restart').checked,
    embedding_model: document.getElementById('f-embedding-model').checked,
    exclude_from_max_models: document.getElementById('f-exclude-max-models').checked,
    webui_enabled: document.getElementById('f-webui-enabled')?.checked !== false,
    spec_enabled: document.getElementById('f-spec-enabled').checked,
    spec_type: currentSpecType(),
    spec_draft_model: document.getElementById('f-spec-draft-model').value.trim(),
    mmproj_enabled: document.getElementById('f-mmproj-enabled').checked,
    mmproj_path: document.getElementById('f-mmproj-path').value.trim(),
    mmproj_offload: document.getElementById('f-mmproj-offload')?.checked !== false,
    ple_path: (document.getElementById('f-ple-path')?.value || '').trim(),
    pdf_input_enabled: document.getElementById('f-pdf-input-enabled')?.checked || false,
    pdf_extract_text_first: document.getElementById('f-pdf-extract-text-first')?.checked || false,
    pdf_dpi: parseInt(document.getElementById('f-pdf-dpi')?.value, 10) || 200,
    pdf_max_pages: parseInt(document.getElementById('f-pdf-max-pages')?.value, 10) || 20,
    proxy_sampling_override_enabled: document.getElementById('f-proxy-sampling-override-enabled').checked,
    proxy_sampling_temperature: parseFloat(document.getElementById('f-proxy-sampling-temperature').value),
    proxy_sampling_top_k: parseInt(document.getElementById('f-proxy-sampling-top-k').value, 10),
    proxy_sampling_top_p: parseFloat(document.getElementById('f-proxy-sampling-top-p').value),
    proxy_sampling_presence_penalty: parseFloat(document.getElementById('f-proxy-sampling-presence-penalty').value),
    proxy_sampling_repeat_penalty: parseFloat(document.getElementById('f-proxy-sampling-repeat-penalty').value),
    // Anti-Loop section. DRY = sampling-time (baked at launch); Loop
    // Detection = proxy-side (re-read per request). Both off by default.
    dry_enabled: document.getElementById('f-dry-enabled')?.checked || false,
    dry_multiplier: parseFloat(document.getElementById('f-dry-multiplier')?.value) || 0.0,
    dry_base: parseFloat(document.getElementById('f-dry-base')?.value) || 1.75,
    dry_allowed_length: parseInt(document.getElementById('f-dry-allowed-length')?.value, 10) || 2,
    loop_detect_enabled: document.getElementById('f-loop-detect-enabled')?.checked || false,
    loop_detect_min_chunk_chars: parseInt(document.getElementById('f-loop-detect-min-chunk-chars')?.value, 10) || 200,
    loop_detect_min_repetitions: parseInt(document.getElementById('f-loop-detect-min-repetitions')?.value, 10) || 3,
    loop_detect_max_buffer_chars: parseInt(document.getElementById('f-loop-detect-max-buffer-chars')?.value, 10) || 8192,
    loop_detect_scan_every_n_tokens: parseInt(document.getElementById('f-loop-detect-scan-every-n-tokens')?.value, 10) || 64,
    loop_detect_scan_interval_s: parseInt(document.getElementById('f-loop-detect-scan-interval-s')?.value, 10) || 10,
  };
  validateProxySamplingBody(body);
  // The checks below are for fields only some engines read; a hidden one may
  // still hold a value.
  if (reads('spec_enabled') && body.spec_enabled && SPEC_TYPES_NEEDING_DRAFT_MODEL.includes(body.spec_type) && !body.spec_draft_model) {
    throw new Error(`Speculative decoding with ${body.spec_type} requires a draft model`);
  }
  if (reads('mmproj_enabled') && body.mmproj_enabled && !body.mmproj_path) {
    throw new Error('Image input requires an MMPROJ model path');
  }
  if (reads('mmproj_enabled') && body.pdf_input_enabled && !body.mmproj_enabled) {
    throw new Error('PDF input requires image input (MMPROJ) to be enabled');
  }
  if (body.pdf_dpi < 72 || body.pdf_dpi > 600) {
    throw new Error('PDF DPI must be between 72 and 600');
  }
  if (body.pdf_max_pages < 1 || body.pdf_max_pages > 200) {
    throw new Error('Max PDF pages must be between 1 and 200');
  }
  const threads = document.getElementById('f-threads').value.trim();
  if (threads) body.threads = parseInt(threads);
  const threadsBatch = document.getElementById('f-threads-batch')?.value.trim();
  if (threadsBatch) body.threads_batch = parseInt(threadsBatch);
  const memoryLimit = document.getElementById('f-memory-limit').value.trim();
  if (memoryLimit) body.memory_limit = memoryLimit;
  const parallel = document.getElementById('f-parallel').value.trim();
  if (parallel) body.parallel = parseInt(parallel);
  const batchSize = document.getElementById('f-batch-size')?.value.trim();
  if (batchSize) body.batch_size = parseInt(batchSize, 10);
  const ubatchSize = document.getElementById('f-ubatch-size')?.value.trim();
  if (ubatchSize) body.ubatch_size = parseInt(ubatchSize, 10);
  const specNMax = document.getElementById('f-spec-draft-n-max').value.trim();
  if (specNMax) body.spec_draft_n_max = parseInt(specNMax, 10);
  // Advanced spec-decoding knobs. Empty = don't set the key at all, so the
  // server's parse_spec_config leaves it as None and build_llama_cmd omits
  // the flag - llama-server falls back to its own default. Same "empty means
  // auto" contract that Tensor Split uses.
  // DRY penalty_last_n: blank => omit the flag entirely so llama.cpp uses
  // its own default (typically ctx size). Same "empty = auto" contract as
  // Tensor Split and the advanced spec-decoding knobs.
  const dryPenaltyLastN = document.getElementById('f-dry-penalty-last-n')?.value.trim();
  if (dryPenaltyLastN) body.dry_penalty_last_n = parseInt(dryPenaltyLastN, 10);
  const specNMin = document.getElementById('f-spec-draft-n-min')?.value.trim();
  if (specNMin) body.spec_draft_n_min = parseInt(specNMin, 10);
  const specPSplit = document.getElementById('f-spec-draft-p-split')?.value.trim();
  if (specPSplit) body.spec_draft_p_split = parseFloat(specPSplit);
  const specPMin = document.getElementById('f-spec-draft-p-min')?.value.trim();
  if (specPMin) body.spec_draft_p_min = parseFloat(specPMin);
  const image = document.getElementById('f-image')?.value;
  if (image) body.image = image;
  return engineLaunchBody(desc, body, readEngineOptions(desc));
}

// Shared by the in-card Launch button and the heading's Quick Launch button.
// Returns {invalidForm:true} when the form itself didn't pass validation, so a
// caller launching from the collapsed card can open it for the user to fix.
async function submitLaunchForm(btn, status) {
  btn.disabled = true;
  if (status) status.textContent = 'Launching…';

  try {
    let body;
    if (!document.getElementById('f-model-path')?.value.trim()) {
      toast('Select a model first', 'error');
      return { invalidForm: true };
    }
    try {
      body = readLaunchForm();
    } catch (e) {
      toast('Launch error: ' + e.message, 'error');
      return { invalidForm: true };
    }
    body.model_path = document.getElementById('f-model-path').value.trim();
    body.port = parseInt(document.getElementById('f-port').value);

    // Empty Tensor Split means "auto from VRAM at launch". Only resolve here
    // (never at preset save) so a preset stays portable across nodes with
    // different GPU topologies - the auto-compute runs fresh on whichever
    // node ends up launching. Only substitute when the flag would actually
    // matter (layer/row + 2+ visible GPUs); None or single-GPU pass through
    // as empty because llama.cpp ignores --tensor-split there anyway.
    if (!body.tensor_split && (body.split_mode === 'layer' || body.split_mode === 'row')) {
      const auto = await computeAutoTensorSplit();
      if (auto) body.tensor_split = auto.value;
    }

    const attemptLaunch = async (confirmOvercommit = false) => {
      const launchBody = {
        ...body,
        ...(confirmOvercommit ? { confirm_overcommit: true } : {}),
      };
      const res = await nodeFetch(getLaunchNode(), '/api/instances', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(launchBody),
      });
      const data = await readApiResponse(res);
      if (!res.ok && data.confirm_required) {
        const ok = await showConfirm('Launch Beyond Limit', data.error);
        if (!ok) return { cancelled: true };
        return await attemptLaunch(true);
      }
      return { res, data };
    };

    const result = await attemptLaunch();
    if (result.cancelled) return {};

    const { res, data } = result;
    if (res.ok) {
      const serverLabel = instanceServerLabel(data);
      const msg = data.internal_port != null
        ? `Instance launched: public ${data.port}, ${serverLabel} ${data.internal_port}`
        : `Instance launched on port ${data.port}`;
      toast(msg, 'success');
      updatePortSuggestion();
      refreshAfterPeerAction(getLaunchNode());
      await pollInstances();
    } else {
      toast(`Launch failed: ${data.error}`, 'error');
    }
    return { launched: res.ok };
  } catch (e) {
    toast('Launch error: ' + e.message, 'error');
    return {};
  } finally {
    btn.disabled = false;
    if (status) status.textContent = '';
  }
}

const launchForm = document.getElementById('launch-form');
if (launchForm) launchForm.addEventListener('submit', async (e) => {
  e.preventDefault();
  const launchBtn = document.getElementById('btn-launch');
  const result = await withBusyButton(launchBtn, () => submitLaunchForm(
    launchBtn, document.getElementById('launch-status'),
  ));
  // Launched: close the launcher and show the dashboard, where it appears.
  if (result && result.launched && typeof closeLauncher === 'function') {
    closeLauncher();
    if (typeof gotoView === 'function') gotoView('dashboard');
  }
});

const quickLaunchBtn = document.getElementById('btn-quick-launch');
if (quickLaunchBtn) quickLaunchBtn.addEventListener('click', async (e) => {
  e.stopPropagation();
  const result = await withBusyButton(quickLaunchBtn, () => submitLaunchForm(quickLaunchBtn, null));
  // The form was rejected - show it so the user can correct the fields.
  if (result && result.invalidForm && typeof gotoView === 'function') gotoView('launch');
});

// Configure: jump from the library to the launch form for the selected model.
const configureModelBtn = document.getElementById('btn-configure-model');
if (configureModelBtn) configureModelBtn.addEventListener('click', () => {
  if (typeof gotoView === 'function') gotoView('launch');
});

// -------------------------------------------------------------------------
// Preset save
// -------------------------------------------------------------------------
const savePresetBtn = document.getElementById('btn-save-preset');
if (savePresetBtn) savePresetBtn.addEventListener('click', async () => {
  const modelPath = document.getElementById('f-model-path').value.trim();
  if (!modelPath) {
    toast('Select a model first', 'error');
    return;
  }

  try {
    const body = readLaunchForm();
    body.note = (document.getElementById('f-note').value || '').trim();
    body.favorite = isModelFavorited(modelPath);
    // In cluster mode the hardware fields are this Target node's override.
    if (typeof isClusterActive === 'function' && isClusterActive()) {
      body.override_node_id = getLaunchNode();
    }
    const res = await apiFetch(`/api/presets${encodePathForUrl(modelPath)}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (res.ok) {
      toast('Preset saved', 'success');
    } else {
      const data = await readApiResponse(res);
      toast(`Failed to save preset: ${data.error || 'unknown error'}`, 'error');
    }
  } catch (e) {
    toast('Error saving preset: ' + e.message, 'error');
  }
});

// -------------------------------------------------------------------------
// Preset export / import + Copy llama-server command
//
// Three small icon buttons pinned right in the launch-form action row (see
// the .form-actions-secondary group in index.html). All three read from the
// live form, so what you see is what you get - unsaved edits are exported /
// previewed exactly as they'd launch. Import ONLY populates the form; the
// user still hits "Save Preset" to persist to storage, so an import can be
// tried against the current model without committing to it.
//
// Copy-command bounces through /api/preview-command instead of building the
// llama-server flag list in JavaScript, because build_llama_cmd() (200 lines
// of empty-means-auto / whitelist / tri-state rules) is the sole source of
// truth for how a config becomes a CLI. Duplicating it here would silently
// rot as those rules evolve.
// -------------------------------------------------------------------------

const EXPORT_ENVELOPE_KIND = 'llamaman-preset';
const EXPORT_ENVELOPE_VERSION = 1;

function _presetExportFilename(modelPath) {
  const base = (modelPath || 'preset').split('/').pop() || 'preset';
  // Strip .gguf so the exported file is e.g. "llama-3-8b.preset.json" instead
  // of "llama-3-8b.gguf.preset.json" - which reads as a broken GGUF file to
  // anyone glancing at their downloads folder.
  const stem = base.replace(/\.gguf$/i, '');
  return `${stem}.preset.json`;
}

function exportPreset() {
  const modelPath = document.getElementById('f-model-path').value.trim();
  if (!modelPath) {
    toast('Select a model first', 'error');
    return;
  }
  let preset;
  try {
    preset = readLaunchForm();
  } catch (e) {
    toast('Cannot export: ' + e.message, 'error');
    return;
  }
  preset.note = (document.getElementById('f-note').value || '').trim();
  // Not writing override_node_id: it's per-launch runtime metadata, not a
  // portable preset attribute, and importing on another node with a stale
  // override_node_id would silently target the wrong node.
  const envelope = {
    kind: EXPORT_ENVELOPE_KIND,
    version: EXPORT_ENVELOPE_VERSION,
    exported_at: new Date().toISOString(),
    model_path: modelPath,
    preset,
  };
  const blob = new Blob([JSON.stringify(envelope, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = _presetExportFilename(modelPath);
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
  toast('Preset exported', 'success');
}

async function handleImportPresetFile(evt) {
  const file = evt.target.files && evt.target.files[0];
  // Always clear the input so re-picking the same file re-fires 'change'.
  evt.target.value = '';
  if (!file) return;
  const modelPath = document.getElementById('f-model-path').value.trim();
  if (!modelPath) {
    toast('Select a model before importing a preset', 'error');
    return;
  }
  let text;
  try {
    text = await file.text();
  } catch (e) {
    toast('Could not read the file', 'error');
    return;
  }
  let env;
  try {
    env = JSON.parse(text);
  } catch (e) {
    toast('Not a valid JSON file', 'error');
    return;
  }
  if (!env || typeof env !== 'object') {
    toast('Not a preset file', 'error');
    return;
  }
  // Accept EITHER the wrapped envelope (what export writes) OR a bare preset
  // dict (what /api/presets returns), so users can import a JSON copy-pasted
  // out of the API response or a hand-authored file, not just files this UI
  // exported. Envelope wins when both shapes match.
  let preset;
  if (env.kind === EXPORT_ENVELOPE_KIND && env.preset && typeof env.preset === 'object') {
    if (env.version && env.version > EXPORT_ENVELOPE_VERSION) {
      toast(`Preset was exported by a newer llamaMan (v${env.version}); some fields may be ignored`, 'info');
    }
    preset = env.preset;
  } else if (typeof env.ctx_size !== 'undefined' || typeof env.extra_args !== 'undefined') {
    // Heuristic: bare preset dicts always carry at least one of these two.
    preset = env;
  } else {
    toast('This does not look like a preset file', 'error');
    return;
  }
  if (typeof applyPresetToLaunchForm !== 'function') {
    toast('Import wiring missing (applyPresetToLaunchForm)', 'error');
    return;
  }
  try {
    applyPresetToLaunchForm(preset);
  } catch (e) {
    toast('Could not apply the preset: ' + e.message, 'error');
    return;
  }
  toast('Preset loaded into form (not saved)', 'success');
}

async function copyLlamaCommand() {
  const modelPath = document.getElementById('f-model-path').value.trim();
  if (!modelPath) {
    toast('Select a model first', 'error');
    return;
  }
  let body;
  try {
    body = readLaunchForm();
  } catch (e) {
    toast('Cannot render command: ' + e.message, 'error');
    return;
  }
  body.model_path = modelPath;
  const port = parseInt(document.getElementById('f-port')?.value, 10);
  if (Number.isInteger(port) && port > 0) body.port = port;
  const btn = document.getElementById('btn-copy-llama-cmd');
  if (btn) btn.disabled = true;
  try {
    const res = await _nf(_launchNode(), '/api/preview-command', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (!res) return;
    if (!res.ok) {
      const data = await readApiResponse(res);
      toast(`Could not render command: ${data.error || 'unknown error'}`, 'error');
      return;
    }
    const data = await res.json();
    const cmd = (data && data.command) || '';
    if (!cmd) {
      toast('Server returned an empty command', 'error');
      return;
    }
    // Clipboard API needs a secure context (https or localhost). Fall back
    // to a textarea + execCommand so this still works over plain HTTP on a
    // LAN llamaMan install - not deprecated to the point of removal in any
    // shipping browser, and the alternative is silently failing on the
    // exact hosts this tool most often runs on.
    let copied = false;
    if (navigator.clipboard && window.isSecureContext) {
      try { await navigator.clipboard.writeText(cmd); copied = true; }
      catch (e) { /* fall through to the textarea trick */ }
    }
    if (!copied) {
      const ta = document.createElement('textarea');
      ta.value = cmd;
      ta.setAttribute('readonly', '');
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      try { copied = document.execCommand('copy'); } catch (e) { copied = false; }
      document.body.removeChild(ta);
    }
    if (copied) {
      toast('llama-server command copied to clipboard', 'success');
    } else {
      // Last-ditch surface so the user still gets the command.
      toast('Copy blocked; command logged to console', 'info');
      // eslint-disable-next-line no-console
      console.log(cmd);
    }
  } catch (e) {
    toast('Error rendering command: ' + e.message, 'error');
  } finally {
    if (btn) btn.disabled = false;
  }
}

const exportPresetBtn = document.getElementById('btn-export-preset');
if (exportPresetBtn) exportPresetBtn.addEventListener('click', exportPreset);

const importPresetBtn = document.getElementById('btn-import-preset');
const importPresetFile = document.getElementById('import-preset-file');
if (importPresetBtn && importPresetFile) {
  importPresetBtn.addEventListener('click', () => importPresetFile.click());
  importPresetFile.addEventListener('change', handleImportPresetFile);
}

const copyLlamaCmdBtn = document.getElementById('btn-copy-llama-cmd');
if (copyLlamaCmdBtn) copyLlamaCmdBtn.addEventListener('click', copyLlamaCommand);

const proxySamplingOverrideToggle = document.getElementById('f-proxy-sampling-override-enabled');
if (proxySamplingOverrideToggle) {
  proxySamplingOverrideToggle.addEventListener('change', updateProxySamplingOverrideState);
  updateProxySamplingOverrideState();
}

const specToggle = document.getElementById('f-spec-enabled');
if (specToggle) {
  specToggle.addEventListener('change', updateSpecState);
  updateSpecState();
}

const mmprojToggle = document.getElementById('f-mmproj-enabled');
if (mmprojToggle) {
  mmprojToggle.addEventListener('change', updateMmprojState);
  updateMmprojState();
}

const specTypeSelect = document.getElementById('f-spec-type');
if (specTypeSelect) specTypeSelect.addEventListener('change', updateSpecState);

// An embedding model is normally kept out of the cap: turning it on turns
// Exclude from Max Models on too (it can be turned off again).
const embeddingToggle = document.getElementById('f-embedding-model');
if (embeddingToggle) {
  embeddingToggle.addEventListener('change', () => {
    if (embeddingToggle.checked) document.getElementById('f-exclude-max-models').checked = true;
  });
}

// GPU Settings section: react to the two inputs that gate the visible-GPU
// count (GPU Layers = 0 disables the whole placement group; GPU Devices
// narrows/widens the visible set that Tensor Split acts on) and hook the
// Auto button. cachedGpuVendor is only populated after fetchGpuInfoCached
// resolves the first time, so we call the updater once at module init to
// prime the fetch.
const gpuLayersField = document.getElementById('f-gpu-layers');
if (gpuLayersField) gpuLayersField.addEventListener('input', updateGpuSettingsState);
const gpuDevicesFieldForGating = document.getElementById('f-gpu-devices');
if (gpuDevicesFieldForGating) gpuDevicesFieldForGating.addEventListener('input', updateGpuSettingsState);
const splitModeField = document.getElementById('f-split-mode');
if (splitModeField) splitModeField.addEventListener('change', updateGpuSettingsState);
const tensorSplitField = document.getElementById('f-tensor-split');
// Typing in the field or clearing it must refresh the "empty = auto" preview
// below it - it shows only while the field is empty.
if (tensorSplitField) tensorSplitField.addEventListener('input', refreshTensorSplitAutoPreview);
if (typeof updateGpuSettingsState === 'function') updateGpuSettingsState();

// Model Settings: the flash-attn select (Auto/On/Off) gates the V Cache Type
// dropdown - only the explicit On value unlocks V quantization.
const flashAttnSelect = document.getElementById('f-flash-attn');
if (flashAttnSelect) flashAttnSelect.addEventListener('change', updateModelSettingsState);
if (typeof updateModelSettingsState === 'function') updateModelSettingsState();

// Anti-Loop: DRY sampler + Output Loop Detection sub-toggles. Each expands
// its own reveal and enables/disables its inputs.
const dryEnableToggle = document.getElementById('f-dry-enabled');
if (dryEnableToggle) dryEnableToggle.addEventListener('change', updateAntiLoopState);
const loopDetectEnableToggle = document.getElementById('f-loop-detect-enabled');
if (loopDetectEnableToggle) loopDetectEnableToggle.addEventListener('change', updateAntiLoopState);
if (typeof updateAntiLoopState === 'function') updateAntiLoopState();

// A model can also be set by typing a path, not just by clicking the library.
const quickLaunchModelField = document.getElementById('f-model-path');
if (quickLaunchModelField) quickLaunchModelField.addEventListener('input', updateQuickLaunchVisibility);
