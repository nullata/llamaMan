// Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

// -------------------------------------------------------------------------
// Launcher: the model library (left) and the launch settings (right) as two
// panes over whatever page is open. It replaces the old Launch page; every
// form field and library element kept its id, so models.js / instances.js
// drive it unchanged. gotoView('launch') and #/launch open it (shell.js).
// -------------------------------------------------------------------------

(function () {
  const el = document.getElementById('launcher');
  if (!el) return;
  let closeTimer = null;

  function isLauncherOpen() {
    return el.classList.contains('is-open');
  }

  function openLauncher() {
    clearTimeout(closeTimer);
    el.hidden = false;
    // Next frame, so the panes slide in rather than appear.
    requestAnimationFrame(() => el.classList.add('is-open'));
    document.body.classList.add('launcher-open');
    if (typeof renderModels === 'function') renderModels();
    if (!document.getElementById('f-model-path')?.value.trim()) {
      setTimeout(() => document.getElementById('model-search')?.focus({ preventScroll: true }), 50);
    }
  }

  function closeLauncher() {
    if (!isLauncherOpen()) return;
    el.classList.remove('is-open');
    document.body.classList.remove('launcher-open');
    closeTimer = setTimeout(() => { if (!isLauncherOpen()) el.hidden = true; }, 260);
  }

  // ---- Launch form tabs ----
  // The form's sections move into tab panels; the fields that say *what* is
  // launched (engine, image, model path, name, note) stay above the tabs.
  // Moving the existing nodes keeps every id and listener working.
  const TABS = [
    { id: 'model', label: 'Model', icon: 'fa-cube' },
    { id: 'server', label: 'Server', icon: 'fa-server' },
    { id: 'gpu', label: 'GPU', icon: 'fa-microchip' },
    { id: 'sampling', label: 'Sampling', icon: 'fa-sliders',
      toggles: ['f-proxy-sampling-override-enabled', 'f-dry-enabled', 'f-loop-detect-enabled'] },
    { id: 'spec', label: 'Speculative', icon: 'fa-forward', toggles: ['f-spec-enabled'] },
    { id: 'vision', label: 'Vision', icon: 'fa-eye', toggles: ['f-mmproj-enabled'] },
  ];
  const TAB_KEY = 'llamaman-launch-tab';

  function panelFor(node) {
    const has = (sel) => node.matches(sel) || !!node.querySelector(sel);
    if (node.classList.contains('launch-pair')) return 'top';
    if (has('#model-settings-section')) return 'model';
    if (has('#gpu-settings-section')) return 'gpu';
    if (has('#proxy-sampling-reveal') || has('#dry-sampler-reveal') || has('#loop-detect-reveal')) return 'sampling';
    if (has('#spec-decoding-reveal')) return 'spec';
    if (has('#image-pdf-section')) return 'vision';
    return 'server';  // container/proxy settings, extra args, the feature toggles, queue group
  }

  function buildTabs() {
    const form = document.getElementById('launch-form');
    const grid = form && form.querySelector(':scope > .form-grid');
    if (!grid || form.querySelector('.lf-tabs')) return;
    const top = document.createElement('div');
    top.className = 'form-grid lf-top';
    const bar = document.createElement('div');
    bar.className = 'lf-tabs';
    bar.setAttribute('role', 'tablist');
    const panels = {};
    TABS.forEach(tab => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'lf-tab';
      b.dataset.tab = tab.id;
      b.setAttribute('role', 'tab');
      b.innerHTML = `<i class="fa-solid ${tab.icon}"></i><span>${tab.label}</span><span class="lf-dot" hidden></span>`;
      bar.appendChild(b);
      const panel = document.createElement('div');
      panel.className = 'form-grid lf-panel';
      panel.dataset.panel = tab.id;
      panel.setAttribute('role', 'tabpanel');
      panels[tab.id] = panel;
    });
    [...grid.children].forEach(node => {
      const where = panelFor(node);
      (where === 'top' ? top : panels[where]).appendChild(node);
    });
    grid.classList.remove('form-grid');
    grid.classList.add('lf-panels');
    grid.before(top, bar);
    TABS.forEach(tab => grid.appendChild(panels[tab.id]));

    bar.addEventListener('click', (e) => {
      const b = e.target.closest('.lf-tab');
      if (b) showTab(b.dataset.tab);
    });
    let saved = 'model';
    try { saved = localStorage.getItem(TAB_KEY) || 'model'; } catch (e) { /* ignore */ }
    showTab(saved);

    // Tabs follow the form: a tab with nothing to show for this engine hides,
    // and a feature that's switched on gets a dot.
    let pending = false;
    const refresh = () => {
      if (pending) return;
      pending = true;
      requestAnimationFrame(() => { pending = false; refreshTabs(); });
    };
    new MutationObserver(refresh).observe(form, { subtree: true, attributes: true, attributeFilter: ['hidden', 'style', 'class'] });
    form.addEventListener('change', refresh);
    refreshTabs();
  }

  function shows(node) {
    return !node.hidden && getComputedStyle(node).display !== 'none';
  }

  function refreshTabs() {
    let activeHidden = false;
    TABS.forEach(tab => {
      const b = document.querySelector(`.lf-tab[data-tab="${tab.id}"]`);
      const panel = document.querySelector(`.lf-panel[data-panel="${tab.id}"]`);
      if (!b || !panel) return;
      const visible = [...panel.children].some(shows);
      b.hidden = !visible;
      if (!visible && b.classList.contains('is-active')) activeHidden = true;
      const on = (tab.toggles || []).some(id => document.getElementById(id)?.checked);
      b.querySelector('.lf-dot').hidden = !on;
    });
    if (activeHidden) showTab('model');
  }

  function showTab(id) {
    if (!TABS.some(t => t.id === id)) id = 'model';
    document.querySelectorAll('.lf-tab').forEach(b => {
      const on = b.dataset.tab === id;
      b.classList.toggle('is-active', on);
      b.setAttribute('aria-selected', on ? 'true' : 'false');
    });
    document.querySelectorAll('.lf-panel').forEach(p => { p.hidden = p.dataset.panel !== id; });
    try { localStorage.setItem(TAB_KEY, id); } catch (e) { /* ignore */ }
  }
  window.showLaunchTab = showTab;

  buildTabs();

  window.openLauncher = openLauncher;
  window.closeLauncher = closeLauncher;
  window.isLauncherOpen = isLauncherOpen;

  document.addEventListener('click', (e) => {
    if (e.target.closest('[data-open-launcher]')) { e.preventDefault(); openLauncher(); return; }
    if (e.target.closest('[data-close-launcher]')) closeLauncher();
  });
  document.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape' || !isLauncherOpen()) return;
    if (document.querySelector('.modal-overlay.open')) return;  // a dialog on top closes first
    const active = document.activeElement;
    if (active && active.id === 'model-search' && active.value) return;  // Esc clears the search first
    closeLauncher();
  });
})();
