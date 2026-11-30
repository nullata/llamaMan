// Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

// -------------------------------------------------------------------------
// Logging view (#/logging): request-log overview tiles, a searchable list of
// recent conversations, and a detail drawer that slides in from the right.
//
// Wrapped in a closure: the main page's other scripts already define helpers
// with the same names (fmtTps, fmtMs, statTile in stats.js).
// -------------------------------------------------------------------------

(function () {
  const $ = (id) => document.getElementById(id);
  if (!$('view-logging')) return;

  let windowHours = 0;          // 0 = all time
  let conversations = [];       // last /conversations?limit=200 response
  let shown = [];               // after window + filters + search, in list order
  let modelFilter = '';
  let dateFilter = '';          // 'YYYY-MM-DD', local calendar day
  let search = '';
  let openId = null;            // conversation shown in the drawer
  let lastListJson = '';        // skip re-rendering when nothing changed
  let lastStatsJson = '';
  let knownIds = null;          // ids seen so far, to flag newly arrived conversations
  let freshIds = new Set();

  // ---- formatting ----
  const esc = (s) => escHtml(String(s == null ? '' : s));
  const fmtInt = (n) => (n == null ? '-' : Number(n).toLocaleString());
  function fmtTokens(n) {
    if (n == null) return '-';
    n = Number(n);
    if (n >= 1e6) return (n / 1e6).toFixed(1).replace(/\.0$/, '') + 'M';
    if (n >= 1e3) return (n / 1e3).toFixed(1).replace(/\.0$/, '') + 'k';
    return String(n);
  }
  const fmtTps = (n) => (n == null ? '-' : Number(n).toFixed(1));
  function fmtMs(n) {
    if (n == null) return { v: '-', u: '' };
    return n >= 1000 ? { v: (n / 1000).toFixed(2), u: 's' } : { v: String(Math.round(n)), u: 'ms' };
  }
  function fmtWhen(iso) {
    if (!iso) return '';
    const d = new Date(iso);
    if (isNaN(d.getTime())) return '';
    const diff = (Date.now() - d.getTime()) / 1000;
    if (diff < 60) return `${Math.max(0, Math.round(diff))}s ago`;
    if (diff < 3600) return `${Math.round(diff / 60)}m ago`;
    if (diff < 86400) return `${Math.round(diff / 3600)}h ago`;
    return d.toLocaleString(undefined, { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
  }

  const isVisible = () => !$('view-logging').hidden;

  // ---- overview ----
  function tile(label, value, unit, sub, icon) {
    return `<div class="log-tile">
      <div class="log-tile-label"><i class="fa-solid ${icon}"></i> ${esc(label)}</div>
      <div class="log-tile-value">${value}${unit ? `<small>${unit}</small>` : ''}</div>
      <div class="log-tile-sub">${sub || '&nbsp;'}</div>
    </div>`;
  }

  async function loadStats() {
    try {
      const q = windowHours > 0 ? `?window_hours=${windowHours}` : '';
      const res = await apiFetch('/api/request-log/stats' + q);
      if (!res) return;
      const d = await res.json();
      const json = JSON.stringify(d);
      if (json === lastStatsJson) return;
      lastStatsJson = json;

      const banner = $('log-recording-banner');
      banner.hidden = !!d.recording;
      if (!d.recording) {
        banner.innerHTML = '<i class="fa-solid fa-circle-info"></i><span>Request recording is <strong>off</strong>, '
          + 'so nothing new is being collected.</span>'
          + '<a href="#/settings" class="log-banner-link" data-settings-tab="application">Turn it on in Settings</a>';
      }

      const total = (d.prompt_tokens || 0) + (d.completion_tokens || 0);
      const ttft = fmtMs(d.avg_ttft_ms);
      const lat = fmtMs(d.avg_duration_ms);
      const mode = d.recording_mode && d.recording_mode !== 'off' ? esc(d.recording_mode.replace('_', ' ')) : '';
      $('log-stats').innerHTML = [
        tile('Requests', fmtInt(d.turn_count), '',
          d.error_count ? `<span class="text-danger">${fmtInt(d.error_count)} errors</span>` : (mode ? `recording: ${mode}` : ''),
          'fa-arrow-right-arrow-left'),
        tile('Avg throughput', fmtTps(d.avg_tokens_per_sec), d.avg_tokens_per_sec != null ? 'tok/s' : '',
          d.max_tokens_per_sec != null ? `peak ${fmtTps(d.max_tokens_per_sec)} tok/s` : '', 'fa-gauge-high'),
        tile('Avg TTFT', ttft.v, ttft.u, 'time to first token', 'fa-stopwatch'),
        tile('Avg latency', lat.v, lat.u, 'whole request', 'fa-hourglass-half'),
        tile('Completion tokens', fmtTokens(d.completion_tokens), '', `${fmtTokens(d.prompt_tokens)} prompt`, 'fa-pen-nib'),
        tile('Total tokens', fmtTokens(total), '', d.streamed_count ? `${fmtInt(d.streamed_count)} streamed` : '', 'fa-coins'),
      ].join('');

      $('log-stats-summary').innerHTML = [
        ['Requests', fmtInt(d.turn_count)],
        ['tok/s', fmtTps(d.avg_tokens_per_sec)],
        ['TTFT', `${ttft.v}${ttft.u}`],
        ['Tokens', fmtTokens(total)],
      ].map(([k, v]) => `<span class="sum-chip"><span class="sum-k">${k}</span> <span class="sum-name">${v}</span></span>`).join('');

      $('log-span').textContent = (d.first_seen_at && d.last_seen_at)
        ? `${new Date(d.first_seen_at).toLocaleDateString()} - ${new Date(d.last_seen_at).toLocaleDateString()}`
        : '';
    } catch (e) { /* keep what is shown */ }
  }

  // ---- conversations ----
  function withinWindow(iso) {
    if (windowHours <= 0) return true;
    const t = iso ? new Date(iso).getTime() : NaN;
    return !isNaN(t) && (Date.now() - t) <= windowHours * 3600 * 1000;
  }

  // Same LOCAL calendar day as the picker (not UTC), so "yesterday" means
  // what the reader calls yesterday.
  function matchesDate(iso) {
    if (!dateFilter) return true;
    const d = iso ? new Date(iso) : null;
    if (!d || isNaN(d.getTime())) return false;
    const key = `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
    return key === dateFilter;
  }

  function matchesSearch(c) {
    const q = search.trim().toLowerCase();
    if (!q) return true;
    const hay = `${c.title || ''} ${c.model || ''}`.toLowerCase();
    return q.split(/\s+/).every(w => hay.includes(w));
  }

  function populateModelFilter() {
    const sel = $('log-model-filter');
    const models = [...new Set(conversations.map(c => c.model || '').filter(Boolean))].sort();
    const current = sel.value;
    sel.innerHTML = '<option value="">All models</option>'
      + models.map(m => `<option value="${esc(m)}">${esc(m)}</option>`).join('');
    // A model that rotated out of the recent-200 window drops the filter
    // rather than leaving an empty list.
    if (current && models.includes(current)) sel.value = current;
    else if (current) { sel.value = ''; modelFilter = ''; }
  }

  function renderConversations() {
    const box = $('log-conversations');
    const filtersActive = !!(modelFilter || dateFilter || search.trim());
    $('log-filter-clear').hidden = !filtersActive;
    shown = conversations.filter(c =>
      withinWindow(c.last_seen_at)
      && (!modelFilter || (c.model || '') === modelFilter)
      && matchesDate(c.last_seen_at)
      && matchesSearch(c));

    const inWindow = conversations.filter(c => withinWindow(c.last_seen_at)).length;
    $('log-conv-meta').textContent = filtersActive
      ? `${shown.length} of ${inWindow}`
      : (inWindow ? `${inWindow}` : '');

    if (!shown.length) {
      const where = windowHours > 0 ? ' in this time window' : '';
      box.innerHTML = `<div class="log-empty"><i class="fa-solid ${filtersActive ? 'fa-filter' : 'fa-inbox'}"></i>`
        + `<span>${filtersActive ? `No conversations match${where}.` : `No recorded conversations${where} yet.`}</span></div>`;
      return;
    }

    box.innerHTML = shown.map(c => {
      const tokens = (c.prompt_tokens || 0) + (c.completion_tokens || 0);
      const turns = Number(c.turn_count) || 0;
      const title = c.title ? esc(c.title) : '<span class="log-untitled">(no prompt text)</span>';
      const cls = (c.conversation_id === openId ? ' is-open' : '') + (freshIds.has(c.conversation_id) ? ' is-fresh' : '');
      return `<button type="button" class="log-row${cls}" data-id="${esc(c.conversation_id)}">
        <span class="log-row-main">
          <span class="log-row-title">${title}</span>
          <span class="log-row-model">${esc(c.model || 'unknown model')}</span>
        </span>
        <span class="log-row-stat"><strong>${fmtInt(turns)}</strong> turn${turns === 1 ? '' : 's'}</span>
        <span class="log-row-stat"><strong>${fmtTokens(tokens)}</strong> tok</span>
        <span class="log-row-when">${esc(fmtWhen(c.last_seen_at))}</span>
      </button>`;
    }).join('');
  }

  async function loadConversations() {
    try {
      const res = await apiFetch('/api/request-log/conversations?limit=200');
      if (!res) return;
      const list = await res.json();
      const json = JSON.stringify(list);
      if (json === lastListJson) return;   // nothing new: leave the DOM alone
      lastListJson = json;
      const prev = new Map(conversations.map(c => [c.conversation_id, c]));
      conversations = Array.isArray(list) ? list : [];

      // Briefly highlight conversations that arrived while the page was open.
      const ids = conversations.map(c => c.conversation_id);
      freshIds = knownIds ? new Set(ids.filter(id => !knownIds.has(id))) : new Set();
      knownIds = new Set(ids);
      if (freshIds.size) setTimeout(() => {
        freshIds = new Set();
        document.querySelectorAll('#log-conversations .log-row.is-fresh').forEach(r => r.classList.remove('is-fresh'));
      }, 2500);

      populateModelFilter();
      renderConversations();
      if (openId) {
        updateNav();
        // The open conversation got new turns: reload it in place.
        const before = prev.get(openId);
        const now = conversations.find(c => c.conversation_id === openId);
        if (before && now && (before.turn_count !== now.turn_count || before.last_seen_at !== now.last_seen_at)) {
          openConversation(openId, { keepScroll: true });
        }
      }
    } catch (e) { /* keep what is shown */ }
  }

  // ---- drawer ----
  function extractPrompt(body) {
    if (!body) return '';
    try {
      const req = JSON.parse(body);
      if (Array.isArray(req.messages)) {
        for (let i = req.messages.length - 1; i >= 0; i--) {
          const m = req.messages[i];
          if (m && m.role === 'user' && typeof m.content === 'string') return m.content;
        }
      }
      if (typeof req.prompt === 'string') return req.prompt;
    } catch (e) { /* not JSON */ }
    return String(body);
  }

  function setDrawerOpen(open) {
    const drawer = $('log-drawer');
    drawer.classList.toggle('is-open', open);
    drawer.setAttribute('aria-hidden', open ? 'false' : 'true');
    $('view-logging').classList.toggle('has-drawer', open);
    if (!open) openId = null;
    document.querySelectorAll('#log-conversations .log-row')
      .forEach(r => r.classList.toggle('is-open', r.dataset.id === openId));
  }

  function updateNav() {
    const i = shown.findIndex(c => c.conversation_id === openId);
    $('log-drawer-prev').disabled = i <= 0;
    $('log-drawer-next').disabled = i < 0 || i >= shown.length - 1;
  }

  async function openConversation(cid, opts = {}) {
    const refreshing = !!opts.keepScroll && openId === cid;
    openId = cid;
    setDrawerOpen(true);
    updateNav();
    const conv = conversations.find(c => c.conversation_id === cid) || {};
    $('log-drawer-title').textContent = conv.title || 'Conversation';
    if (!refreshing) $('log-drawer-sub').textContent = conv.model || '';
    const body = $('log-drawer-body');
    // A live refresh keeps the reader's place; at the bottom, follow new turns.
    const atBottom = body.scrollHeight - body.scrollTop - body.clientHeight < 40;
    const scrollTop = body.scrollTop;
    if (!refreshing) body.innerHTML = '<div class="log-empty">Loading…</div>';
    try {
      const res = await apiFetch(`/api/request-log/conversations/${encodeURIComponent(cid)}`);
      if (!res || openId !== cid) return;
      if (!res.ok) { body.innerHTML = '<div class="log-empty">Could not load this conversation.</div>'; return; }
      const data = await res.json();
      if (openId !== cid) return;
      const turns = data.turns || [];
      $('log-drawer-sub').textContent = [conv.model, `${turns.length} turn${turns.length === 1 ? '' : 's'}`]
        .filter(Boolean).join(' · ');
      body.innerHTML = turns.map((t, i) => {
        const status = t.status_code;
        const failed = status != null && status >= 400;
        const ttft = fmtMs(t.ttft_ms);
        const lat = fmtMs(t.duration_ms);
        const chips = [
          status != null ? `<span class="log-chip${failed ? ' is-error' : ''}">HTTP ${esc(status)}</span>` : '',
          t.endpoint ? `<span class="log-chip">${esc(t.endpoint)}</span>` : '',
          (t.prompt_tokens != null || t.completion_tokens != null)
            ? `<span class="log-chip">${fmtInt(t.prompt_tokens)} &rarr; ${fmtInt(t.completion_tokens)} tok</span>` : '',
          t.tokens_per_sec != null ? `<span class="log-chip">${fmtTps(t.tokens_per_sec)} tok/s</span>` : '',
          t.ttft_ms != null ? `<span class="log-chip">TTFT ${ttft.v}${ttft.u}</span>` : '',
          t.duration_ms != null ? `<span class="log-chip">${lat.v}${lat.u} total</span>` : '',
          t.streamed ? '<span class="log-chip">streamed</span>' : '',
        ].join('');
        return `<article class="log-turn${failed ? ' is-error' : ''}">
          <div class="log-turn-head">
            <span class="log-turn-n">Turn ${i + 1}</span>
            <span class="text-meta">${esc(fmtWhen(t.created_at))}</span>
          </div>
          <div class="log-msg log-msg-user"><span class="log-msg-role">Prompt</span><pre>${esc(extractPrompt(t.request_body))}</pre></div>
          <div class="log-msg log-msg-model"><span class="log-msg-role">Response</span><pre>${esc(t.response_body || '')}</pre></div>
          ${chips ? `<div class="log-chips">${chips}</div>` : ''}
        </article>`;
      }).join('') || '<div class="log-empty">No turns in this conversation.</div>';
      body.scrollTop = !refreshing ? 0 : (atBottom ? body.scrollHeight : scrollTop);
    } catch (e) {
      if (!refreshing) body.innerHTML = '<div class="log-empty">Error loading this conversation.</div>';
    }
  }

  function step(delta) {
    const i = shown.findIndex(c => c.conversation_id === openId);
    const next = shown[i + delta];
    if (next) openConversation(next.conversation_id);
  }

  // ---- clear ----
  async function clearAll() {
    const ok = await showConfirm('Clear all recorded logs',
      'Delete every recorded conversation and request? This cannot be undone.');
    if (!ok) return;
    const btn = $('log-clear-all');
    btn.disabled = true;
    try {
      const res = await apiFetch('/api/request-log', { method: 'DELETE' });
      if (!res) return;
      if (!res.ok) { toast('Failed to clear logs', 'error'); return; }
      const data = await res.json().catch(() => ({}));
      toast(`Cleared ${fmtInt(data.cleared || 0)} request${data.cleared === 1 ? '' : 's'}`, 'success');
      setDrawerOpen(false);
      lastListJson = ''; lastStatsJson = '';
      refresh(true);
    } catch (e) {
      toast('Failed to clear logs', 'error');
    } finally {
      btn.disabled = false;
    }
  }

  // ---- wiring ----
  $('log-window').addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-hours]');
    if (!btn) return;
    windowHours = parseInt(btn.dataset.hours, 10) || 0;
    $('log-window').querySelectorAll('button').forEach(b => b.classList.toggle('is-active', b === btn));
    loadStats();
    renderConversations();
  });
  $('log-search').addEventListener('input', (e) => { search = e.target.value; renderConversations(); });
  $('log-search').addEventListener('keydown', (e) => {
    if (e.key === 'Escape') { e.target.value = ''; search = ''; renderConversations(); e.target.blur(); e.stopPropagation(); }
  });
  $('log-model-filter').addEventListener('change', (e) => { modelFilter = e.target.value; renderConversations(); });
  $('log-date-filter').addEventListener('change', (e) => { dateFilter = e.target.value; renderConversations(); });
  $('log-filter-clear').addEventListener('click', () => {
    modelFilter = ''; dateFilter = ''; search = '';
    $('log-model-filter').value = ''; $('log-date-filter').value = ''; $('log-search').value = '';
    renderConversations();
  });
  $('log-conversations').addEventListener('click', (e) => {
    const row = e.target.closest('.log-row');
    if (!row) return;
    if (row.dataset.id === openId) setDrawerOpen(false);
    else openConversation(row.dataset.id);
  });
  $('log-drawer-close').addEventListener('click', () => setDrawerOpen(false));
  $('log-drawer-prev').addEventListener('click', () => step(-1));
  $('log-drawer-next').addEventListener('click', () => step(1));
  $('log-clear-all').addEventListener('click', clearAll);
  $('log-recording-banner').addEventListener('click', (e) => {
    if (!e.target.closest('.log-banner-link')) return;
    setTimeout(() => document.querySelector('.settings-tab[data-tab="application"]')?.click(), 0);
  });
  document.addEventListener('keydown', (e) => {
    if (!isVisible() || !openId) return;
    const typing = /^(INPUT|SELECT|TEXTAREA)$/.test(document.activeElement?.tagName || '');
    if (e.key === 'Escape' && !document.querySelector('.modal-overlay.open')) setDrawerOpen(false);
    else if (!typing && (e.key === 'j' || e.key === 'ArrowDown')) { e.preventDefault(); step(1); }
    else if (!typing && (e.key === 'k' || e.key === 'ArrowUp')) { e.preventDefault(); step(-1); }
  });

  // Load when the view is shown, then every few seconds while it's shown and
  // the tab is visible. Unchanged data is not re-rendered.
  const REFRESH_MS = 3000;
  let inFlight = false;
  async function refresh(force) {
    if (!force && (!isVisible() || document.visibilityState === 'hidden')) return;
    if (inFlight) return;
    inFlight = true;
    try { await Promise.all([loadStats(), loadConversations()]); } finally { inFlight = false; }
  }
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible' && isVisible()) refresh(true);
  });
  window.addEventListener('hashchange', () => {
    if (/^#\/logging\b/.test(location.hash)) refresh(true);
    else setDrawerOpen(false);
  });
  if (/^#\/logging\b/.test(location.hash)) refresh(true);
  setInterval(refresh, REFRESH_MS);
})();
