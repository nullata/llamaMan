// Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

// -------------------------------------------------------------------------
// Shared state
// -------------------------------------------------------------------------
let instances = {};          // id -> instance obj
let downloads = {};          // id -> download obj
let containerStats = {};     // id -> {cpu_pct, mem_used_mb, mem_limit_mb}
let peerContainerStats = {}; // remote-instance stats pulled from peers (cluster)
let _peerStatsTick = 0;      // throttles how often peers are polled for stats
let huggingFaceTokens = [];  // saved Hugging Face tokens (safe metadata only)
let selectedModelPath = null;
let allModels = [];           // cached model list for filtering

// -------------------------------------------------------------------------
// Collapsible sections (persisted in localStorage)
// -------------------------------------------------------------------------
const SECTION_STORAGE_KEY = 'llamaman-sections';
const TAB_STORAGE_KEY = 'llamaman-tabs';

function loadSectionStates() {
  try { return JSON.parse(localStorage.getItem(SECTION_STORAGE_KEY)) || {}; }
  catch { return {}; }
}

function loadTabStates() {
  try { return JSON.parse(localStorage.getItem(TAB_STORAGE_KEY)) || {}; }
  catch { return {}; }
}

function saveSectionState(section, collapsed) {
  const states = loadSectionStates();
  states[section] = collapsed;
  localStorage.setItem(SECTION_STORAGE_KEY, JSON.stringify(states));
}

function saveTabState(group, tab) {
  const states = loadTabStates();
  states[group] = tab;
  localStorage.setItem(TAB_STORAGE_KEY, JSON.stringify(states));
}

function setActiveTab(group, tab) {
  const root = document.querySelector(`.tabbed-card[data-tab-group="${group}"]`);
  if (!root) return;

  let found = false;
  root.querySelectorAll('.settings-tab[data-tab]').forEach(btn => {
    const active = btn.dataset.tab === tab;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-selected', active ? 'true' : 'false');
    btn.setAttribute('tabindex', active ? '0' : '-1');
    if (active) found = true;
  });

  if (!found) return;

  root.querySelectorAll('.tab-panel[data-tab-panel]').forEach(panel => {
    panel.hidden = panel.dataset.tabPanel !== tab;
  });

  // The trailing controls in the tab bar (repo link, update button, favorite
  // star) belong to the launch form, not to the tab bar itself, so they must
  // not follow you onto the other tabs. Scoped in CSS off this attribute rather
  // than by toggling each one here: they each have their own reason to be
  // hidden (no model selected, no source repo), and two mechanisms writing the
  // same `hidden` attribute fight each other. This also covers any control
  // added to that row later.
  root.dataset.activeTab = tab;
  // Settings sections are linkable: keep the address in step (#/settings/<tab>).
  if (group === 'settings' && /^#\/settings\b/.test(window.location.hash)
      && window.location.hash !== `#/settings/${tab}`) {
    history.replaceState(null, '', `#/settings/${tab}`);
  }

  // The star has no content-based visibility of its own, so it still needs
  // un-hiding here; the CSS above is what keeps it off the other tabs.
  const starBtn = root.querySelector('.settings-tab-star');
  if (starBtn) starBtn.hidden = tab !== 'launch';

  saveTabState(group, tab);
}

function toggleSection(section) {
  const heading = document.querySelector(`.collapsible-heading[data-section="${section}"]`);
  const body = document.querySelector(`.collapsible-body[data-section="${section}"]`);
  if (!heading || !body) return;
  const collapsed = body.classList.toggle('hidden');
  heading.classList.toggle('collapsed', collapsed);
  saveSectionState(section, collapsed);
  if (typeof updateQuickLaunchVisibility === 'function') updateQuickLaunchVisibility();
}

function restoreSectionStates() {
  const states = loadSectionStates();
  // Main content sections
  document.querySelectorAll('.collapsible-heading[data-section]').forEach(heading => {
    const section = heading.dataset.section;
    const body = document.querySelector(`.collapsible-body[data-section="${section}"]`);
    if (!body) return;
    if (states[section]) {
      body.classList.add('hidden');
      heading.classList.add('collapsed');
    }
    heading.addEventListener('click', () => toggleSection(section));
  });
}

function initTabs() {
  const tabStates = loadTabStates();
  document.querySelectorAll('.tabbed-card[data-tab-group]').forEach(root => {
    const group = root.dataset.tabGroup;
    const buttons = [...root.querySelectorAll('.settings-tab[data-tab]')];
    if (buttons.length === 0) return;

    buttons.forEach((btn, index) => {
      btn.addEventListener('click', () => setActiveTab(group, btn.dataset.tab));
      btn.addEventListener('keydown', (e) => {
        if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
        e.preventDefault();
        const direction = e.key === 'ArrowRight' ? 1 : -1;
        const next = buttons[(index + direction + buttons.length) % buttons.length];
        next.focus();
        setActiveTab(group, next.dataset.tab);
      });
    });

    const savedTab = tabStates[group];
    const defaultTab = root.dataset.defaultTab || buttons[0].dataset.tab;
    const initialTab = buttons.some(btn => btn.dataset.tab === savedTab) ? savedTab : defaultTab;
    setActiveTab(group, initialTab);
  });
}

initTabs();
restoreSectionStates();

// -------------------------------------------------------------------------
// Confirm Modal
// -------------------------------------------------------------------------
function showConfirm(title, message) {
  return new Promise((resolve) => {
    const overlay = document.getElementById('confirm-modal');
    document.getElementById('confirm-modal-title').textContent = title;
    document.getElementById('confirm-modal-message').textContent = message;
    overlay.classList.add('open');

    const cleanup = (result) => {
      overlay.classList.remove('open');
      btnOk.removeEventListener('click', onOk);
      btnCancel.removeEventListener('click', onCancel);
      btnClose.removeEventListener('click', onCancel);
      overlay.removeEventListener('click', onOverlay);
      resolve(result);
    };
    const onOk = () => cleanup(true);
    const onCancel = () => cleanup(false);
    const onOverlay = (e) => { if (e.target === overlay) cleanup(false); };

    const btnOk = document.getElementById('btn-confirm-ok');
    const btnCancel = document.getElementById('btn-confirm-cancel');
    const btnClose = document.getElementById('btn-confirm-close');
    btnOk.addEventListener('click', onOk);
    btnCancel.addEventListener('click', onCancel);
    btnClose.addEventListener('click', onCancel);
    overlay.addEventListener('click', onOverlay);
  });
}

// -------------------------------------------------------------------------
// Utilities
// -------------------------------------------------------------------------
async function apiFetch(url, opts) {
  const res = await fetch(url, opts);
  if (res.status === 401) { window.location.href = '/login'; return null; }
  return res;
}

// Disable a button and spin its icon while fn runs, then restore it - for
// actions that can take a while (a remote launch, waking a sleeping model).
// A second click while it runs is ignored.
async function withBusyButton(btn, fn) {
  if (!btn) return fn();
  if (btn.classList.contains('is-pending')) return undefined;
  const icon = btn.querySelector('i.fa-solid');
  const iconClass = icon ? icon.className : '';
  btn.classList.add('is-pending');
  btn.disabled = true;
  if (icon) icon.className = 'fa-solid fa-spinner';
  try {
    return await fn();
  } finally {
    btn.classList.remove('is-pending');
    btn.disabled = false;
    if (icon) icon.className = iconClass;
  }
}

// Make `from`'s children match `to`'s, changing only what differs, so nodes
// that stay keep their animations, hover and focus. Matches children by
// position; `to` is consumed.
function morphChildren(from, to) {
  const a = [...from.childNodes];
  const b = [...to.childNodes];
  b.forEach((nb, i) => {
    const na = a[i];
    if (!na) from.appendChild(nb);
    else if (na.nodeType !== nb.nodeType || na.nodeName !== nb.nodeName) from.replaceChild(nb, na);
    else if (na.nodeType !== 1) {
      if (na.nodeValue !== nb.nodeValue) na.nodeValue = nb.nodeValue;
    } else {
      for (const at of [...na.attributes]) if (!nb.hasAttribute(at.name)) na.removeAttribute(at.name);
      for (const at of nb.attributes) if (na.getAttribute(at.name) !== at.value) na.setAttribute(at.name, at.value);
      morphChildren(na, nb);
    }
  });
  for (let i = b.length; i < a.length; i++) a[i].remove();
}

// Deadline for polled requests. A fetch with no deadline waits essentially
// forever, and each in-flight one holds one of the browser's ~6 connections per
// origin; once a poller re-fires faster than its requests complete they pile up
// until every other fetch on the page - the stats modal, the log viewer - is
// queued behind them and never dispatched, with no error to catch. A request
// that outlives its own poll interval is worthless anyway, so pollers give up.
// Deliberately NOT applied inside apiFetch: user-initiated control actions
// (image pulls, launches, restores) are allowed to take as long as they need.
const POLL_TIMEOUT_MS = 10000;

function pollOpts(ms = POLL_TIMEOUT_MS, opts) {
  return { ...(opts || {}), signal: AbortSignal.timeout(ms) };
}

async function readApiResponse(res) {
  if (!res) return {};
  const contentType = res.headers.get('content-type') || '';
  if (contentType.includes('application/json')) {
    return await res.json();
  }
  const text = await res.text();
  return {
    error: text ? text.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim() : 'Unexpected server response',
  };
}

// Encode a file path for use in a URL - encodes each segment but keeps slashes.
function encodePathForUrl(p) {
  return p.split('/').map(encodeURIComponent).join('/');
}

// Keep the toast container anchored below the nav: --toast-top is the
// header's measured bottom edge + a small gap, so toasts never cover the
// nav links even if the header grows (it wraps on narrow screens). Pages
// without a <header> keep the CSS fallback.
function updateToastTop() {
  const header = document.querySelector('header');
  if (!header) return;
  const top = Math.round(header.getBoundingClientRect().bottom) + 12;
  document.documentElement.style.setProperty('--toast-top', `${top}px`);
}
if (document.querySelector('header')) {
  updateToastTop();
  window.addEventListener('resize', updateToastTop);
  // The header's own content (nav meta, wrapped links) can change its height
  // without a window resize.
  if (typeof ResizeObserver === 'function') {
    new ResizeObserver(updateToastTop).observe(document.querySelector('header'));
  }
}

function toast(msg, type = 'info') {
  updateToastTop();  // the header may have changed since the last toast
  const el = document.createElement('div');
  el.className = `toast toast-${type}`;
  el.textContent = msg;
  document.getElementById('toast-container').appendChild(el);
  setTimeout(() => el.remove(), 4000);
}

function formatUptime(startedAt) {
  const secs = Math.floor(Date.now() / 1000 - startedAt);
  if (secs < 60) return `${secs}s`;
  if (secs < 3600) return `${Math.floor(secs / 60)}m ${secs % 60}s`;
  const h = Math.floor(secs / 3600);
  const m = Math.floor((secs % 3600) / 60);
  return `${h}h ${m}m`;
}

async function nextAvailablePort() {
  try {
    const res = await apiFetch('/api/next-port');
    const data = await res.json();
    return data.port || 8000;
  } catch (e) {
    return 8000;
  }
}

function escHtml(str) {
  return str.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function clampPercent(value) {
  if (!Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(100, value));
}

function renderMeterSvg({ meterClass = '', toneClass = '', percent = 0, meterHeight = 14, cornerRadius = 3 } = {}) {
  const classes = ['meter-svg', meterClass, toneClass].filter(Boolean).join(' ');
  const clampedPercent = clampPercent(percent);
  return `
    <svg class="${classes}" viewBox="0 0 100 ${meterHeight}" preserveAspectRatio="none" aria-hidden="true" focusable="false">
      <rect class="meter-track" x="0" y="0" width="100" height="${meterHeight}" rx="${cornerRadius}" ry="${cornerRadius}"></rect>
      <rect class="meter-fill" x="0" y="0" width="${clampedPercent}" height="${meterHeight}" rx="${cornerRadius}" ry="${cornerRadius}"></rect>
    </svg>
  `;
}
