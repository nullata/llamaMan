// Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

// Ctrl+K / Cmd+K (static/js/dashboard.js): which search box takes the key.
// An open dialog comes first: its own search box (the Strata models list),
// or none, so the focus doesn't move behind it. Then the launcher's library
// search, the view's own (Logging, Models), or the dashboard's, going to the
// dashboard first from any other view.
function searchKeyTarget({ view, launcherOpen, dialogOpen, dialogSearch }) {
  if (dialogOpen) return { id: dialogSearch || null, gotoDashboard: false };
  if (launcherOpen) return { id: 'model-search', gotoDashboard: false };
  const own = { logging: 'log-search', models: 'lib-search' }[view];
  if (own) return { id: own, gotoDashboard: false };
  return { id: 'dash-search', gotoDashboard: view !== 'dashboard' };
}

if (typeof module !== 'undefined') module.exports = { searchKeyTarget };
