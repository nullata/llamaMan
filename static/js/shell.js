// Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

// -------------------------------------------------------------------------
// App shell - view routing, rail, theme
//
// The page is one server-rendered document holding every view as a
// <section class="view">; the hash picks which one is visible. No framework,
// no fetch-per-navigation: every view's DOM (and therefore every existing
// poller, form binding and ID) stays alive across navigation, so switching
// views never interrupts in-flight work like a model hash or a download.
// -------------------------------------------------------------------------

const VIEWS = ['dashboard', 'models', 'settings', 'logging'];
const VIEW_TITLES = {
  dashboard: 'Dashboard',
  models: 'Models',
  settings: 'Settings',
  logging: 'Request Logging',
};

function currentView() {
  const m = (window.location.hash || '').match(/^#\/([a-z]+)/);
  const v = m && m[1];
  return VIEWS.includes(v) ? v : 'dashboard';
}

// Pages that were folded into others. Old links keep working:
//   #/instances -> the dashboard's Instances section
//   #/downloads -> the Models page's Downloads section
//   #/launch    -> the launcher, over the page that was open
let _lastView = 'dashboard';
function redirectLegacyViews() {
  const hash = window.location.hash || '';
  const land = (view, sectionId) => {
    history.replaceState(null, '', `#/${view}`);
    showView(view);
    if (sectionId) setTimeout(() => document.getElementById(sectionId)?.scrollIntoView(), 0);
    return true;
  };
  if (/^#\/instances\b/.test(hash)) return land('dashboard', 'dash-instances-section');
  if (/^#\/downloads\b/.test(hash)) return land('models', 'lib-downloads-section');
  if (/^#\/launch\b/.test(hash)) {
    land(_lastView);
    if (typeof openLauncher === 'function') openLauncher();
    return true;
  }
  return false;
}

function showView(view) {
  _lastView = view;
  if (typeof closeLauncher === 'function') closeLauncher();
  // #/settings/<section> opens that section of Settings.
  const sub = (window.location.hash.match(/^#\/settings\/([a-z]+)/) || [])[1];
  if (view === 'settings' && sub && typeof setActiveTab === 'function') setActiveTab('settings', sub);
  document.querySelectorAll('.view').forEach(sec => {
    sec.hidden = sec.dataset.view !== view;
  });
  document.querySelectorAll('[data-view-link]').forEach(a => {
    a.classList.toggle('active', a.dataset.viewLink === view);
  });
  const crumb = document.getElementById('view-title');
  if (crumb) crumb.textContent = VIEW_TITLES[view] || 'Dashboard';
  // Scroll back to the top of the content column on navigation.
  const main = document.getElementById('main');
  if (main) main.scrollTop = 0;
}

window.addEventListener('hashchange', () => { if (!redirectLegacyViews()) showView(currentView()); });

// Deep-link helper used by other modules (e.g. "Use" on a finished download).
function gotoView(view) {
  if (view === 'launch') {  // not a page any more: the launcher opens over this one
    if (typeof openLauncher === 'function') openLauncher();
    return;
  }
  if (window.location.hash === `#/${view}`) showView(view);
  else window.location.hash = `#/${view}`;
}

// -------------------------------------------------------------------------
// Rail collapse (persisted)
// -------------------------------------------------------------------------
const RAIL_COLLAPSED_KEY = 'llamaman-rail-collapsed';

function applyRailCollapsed(collapsed) {
  document.body.classList.toggle('rail-collapsed', collapsed);
  const btn = document.getElementById('btn-rail-toggle');
  if (btn) {
    const icon = btn.querySelector('i');
    if (icon) icon.className = collapsed ? 'fa-solid fa-angles-right' : 'fa-solid fa-angles-left';
    const label = collapsed ? 'Expand navigation' : 'Collapse navigation';
    btn.title = label;
    btn.setAttribute('aria-label', label);
  }
}

const railToggleBtn = document.getElementById('btn-rail-toggle');
if (railToggleBtn) {
  railToggleBtn.addEventListener('click', () => {
    const collapsed = !document.body.classList.contains('rail-collapsed');
    applyRailCollapsed(collapsed);
    try { localStorage.setItem(RAIL_COLLAPSED_KEY, collapsed ? '1' : '0'); } catch (e) { /* ignore */ }
  });
}
try {
  if (localStorage.getItem(RAIL_COLLAPSED_KEY) === '1') applyRailCollapsed(true);
} catch (e) { /* ignore */ }

// -------------------------------------------------------------------------
// Theme toggle (data-theme on <html>; the inline head script applies the
// stored value before first paint, so this only handles switching).
// -------------------------------------------------------------------------
const THEME_KEY = 'llamaman-theme';

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  const btn = document.getElementById('btn-theme-toggle');
  if (btn) {
    const icon = btn.querySelector('i');
    if (icon) icon.className = theme === 'light' ? 'fa-solid fa-sun' : 'fa-solid fa-moon';
    btn.title = theme === 'light' ? 'Switch to dark theme' : 'Switch to light theme';
  }
}

const themeToggleBtn = document.getElementById('btn-theme-toggle');
if (themeToggleBtn) {
  themeToggleBtn.addEventListener('click', () => {
    const next = document.documentElement.dataset.theme === 'light' ? 'dark' : 'light';
    applyTheme(next);
    try { localStorage.setItem(THEME_KEY, next); } catch (e) { /* ignore */ }
  });
}
applyTheme(document.documentElement.dataset.theme || 'dark');

// -------------------------------------------------------------------------
// Download-modal buttons outside the modal itself (view page headers)
// -------------------------------------------------------------------------
document.querySelectorAll('[data-opens-download-modal]').forEach(btn => {
  btn.addEventListener('click', () => {
    if (typeof openDownloadModal === 'function') openDownloadModal();
  });
});

// -------------------------------------------------------------------------
// Rail badges - counts that justify a view's existence without opening it.
// Reads the shared state objects (utils.js) that the existing pollers already
// maintain, so this adds no extra network traffic.
// -------------------------------------------------------------------------
function updateRailBadges() {
  const instEl = document.getElementById('rail-inst-count');
  if (instEl) {
    const n = Object.values(instances || {}).filter(i => i.status !== 'stopped').length;
    instEl.textContent = n;
    instEl.hidden = n === 0;
  }
  const dlEl = document.getElementById('rail-dl-count');
  if (dlEl) {
    const active = Object.values(downloads || {}).filter(d =>
      d.status === 'downloading' || d.status === 'moving' || d.status === 'queued');
    dlEl.textContent = active.length;
    dlEl.hidden = active.length === 0;
  }
}
setInterval(updateRailBadges, 2000);

// Header height as a CSS variable, for panels that sit just below it (the
// Logging detail drawer). The header wraps on narrow screens, so measure.
(function trackHeaderHeight() {
  const header = document.querySelector('.app-header');
  if (!header) return;
  const set = () => document.documentElement.style.setProperty(
    '--header-h', `${Math.round(header.getBoundingClientRect().bottom)}px`);
  set();
  if (typeof ResizeObserver === 'function') new ResizeObserver(set).observe(header);
  window.addEventListener('resize', set);
})();

// Initial routing + badges
if (!redirectLegacyViews()) showView(currentView());
updateRailBadges();
