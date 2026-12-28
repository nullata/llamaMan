// Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

// -------------------------------------------------------------------------
// System info (CPU & RAM)
// -------------------------------------------------------------------------

async function loadSystemInfo() {
  // In cluster mode every node's stats come from its snapshot (dashboard.js).
  if (window.__clusterActive) return;
  try {
    const res = await apiFetch('/api/system-info', pollOpts());
    const d = await res.json();
    if (d.error) return;
    window._localSystem = d;
    if (typeof renderDashNodes === 'function') renderDashNodes();
  } catch (e) {
    // keep the last values
  }
}

// -------------------------------------------------------------------------
// Storage status / degraded banner
//
// Polled separately from loadSystemInfo(), which bails out early in cluster
// mode - the banner has to show up there too, and it is the only signal that
// this node is running off its local mirror.
// -------------------------------------------------------------------------

async function loadStorageStatus() {
  const banner = document.getElementById('storage-degraded-banner');
  const mirrorRow = document.getElementById('db-mirror-row');
  try {
    const res = await apiFetch('/api/storage-status', pollOpts());
    const d = await res.json();

    // The toggle is meaningless on the JSON backend - that IS local storage.
    if (mirrorRow) mirrorRow.hidden = d.backend !== 'mariadb';

    // Drive the checkbox from the EFFECTIVE state rather than the stored
    // setting, so an operator pinning it via LLAMAMAN_DB_MIRROR doesn't see an
    // unchecked box next to a banner saying the mirror is active.
    const mirrorToggle = document.getElementById('s-db-mirror-enabled');
    if (mirrorToggle && d.backend === 'mariadb') {
      mirrorToggle.checked = !!d.mirror_enabled;
      mirrorToggle.disabled = !!d.env_forced;
      mirrorToggle.title = d.env_forced
        ? 'Pinned by the LLAMAMAN_DB_MIRROR environment variable'
        : '';
    }

    if (!banner) return;
    if (!d.degraded) {
      banner.hidden = true;
      banner.innerHTML = '';
      return;
    }

    const since = d.degraded_since
      ? new Date(d.degraded_since * 1000).toLocaleTimeString()
      : null;
    const pending = Number(d.pending_ops) || 0;
    banner.innerHTML = `
      <i class="fa-solid fa-triangle-exclamation"></i>
      <div>
        <strong>Database offline${since ? ` since ${escHtml(since)}` : ''} - serving from the local mirror.</strong>
        Inference, launches, presets and API keys keep working and
        ${pending ? `<strong>${pending}</strong> pending change${pending === 1 ? '' : 's'} will sync` : 'changes will sync'}
        when the database returns.
        Cluster peers are not reachable, and an API key created or revoked here
        does not apply on other nodes until then.
      </div>
    `;
    banner.hidden = false;
  } catch (e) {
    // Endpoint unreachable means the whole app is down; nothing useful to show.
  }
}

// -------------------------------------------------------------------------
// GPU VRAM indicator
// -------------------------------------------------------------------------
async function loadGpuInfo() {
  // In cluster mode every node's GPUs come from its snapshot (dashboard.js).
  if (window.__clusterActive) return;
  try {
    const res = await apiFetch('/api/gpu-info', pollOpts());
    const data = await res.json();
    window._localGpus = data.gpus || [];
    if (window._localGpus.length) hideGpuWarning();
    else showGpuWarning();
  } catch (e) {
    window._localGpus = [];
    showGpuWarning();
  }
  if (typeof renderDashNodes === 'function') renderDashNodes();
}
function showGpuWarning() {
  const warning = document.getElementById('gpu-warning');
  if (warning) warning.hidden = false;
}

function hideGpuWarning() {
  const warning = document.getElementById('gpu-warning');
  if (warning) warning.hidden = true;
}

// -------------------------------------------------------------------------
// Cleanup Settings
// -------------------------------------------------------------------------
async function loadSettings() {
  try {
    if (!document.getElementById('s-dl-cleanup-enabled')) return;
    const res = await apiFetch('/api/settings');
    if (!res) return;
    const s = await res.json();
    const c = s.cleanup || {};
    document.getElementById('s-dl-cleanup-enabled').checked = !!c.downloads_enabled;
    document.getElementById('s-dl-cleanup-age').value = c.downloads_max_age_hours ?? 24;
    document.getElementById('s-inst-cleanup-enabled').checked = !!c.instances_enabled;
    document.getElementById('s-inst-cleanup-age').value = c.instances_max_age_hours ?? 24;
    const orphanContainers = document.getElementById('s-orphan-containers-enabled');
    if (orphanContainers) orphanContainers.checked = !!c.orphan_containers_enabled;
    renderCleanupLastRan('s-dl-cleanup-last-ran', c.downloads_last_run_at);
    renderCleanupLastRan('s-inst-cleanup-last-ran', c.instances_last_run_at);
    renderCleanupLastRan('s-orphan-containers-last-ran', c.orphan_containers_last_run_at);

    const authToggle = document.getElementById('s-require-auth');
    if (authToggle) {
      authToggle.checked = s.require_auth !== false; // default ON
      updateAuthHint();
    }

    const speedLimit = document.getElementById('s-global-speed-limit');
    if (speedLimit) speedLimit.value = s.global_speed_limit_mbps ?? 0;
    const autoRetryFailedDownloads = document.getElementById('s-auto-retry-failed-downloads');
    if (autoRetryFailedDownloads) autoRetryFailedDownloads.checked = !!s.auto_retry_failed_downloads;
    const retryCountPerFailedDownload = document.getElementById('s-retry-count-per-failed-download');
    if (retryCountPerFailedDownload) {
      retryCountPerFailedDownload.value = s.retry_count_per_failed_download ?? 3;
      updateDownloadRetryCountState();
    }
    const autoUpdateScan = document.getElementById('s-auto-update-scan-enabled');
    if (autoUpdateScan) autoUpdateScan.checked = !!s.auto_update_scan_enabled;
    const autoUpdateInterval = document.getElementById('s-auto-update-scan-interval');
    if (autoUpdateInterval) {
      autoUpdateInterval.value = s.auto_update_scan_interval_hours ?? 24;
      updateAutoUpdateScanState();
    }

    const adminUiEvictionToggle = document.getElementById('s-admin-ui-enforce-max-models');
    if (adminUiEvictionToggle) {
      adminUiEvictionToggle.checked = !!s.admin_ui_enforce_max_models;
      updateAdminUiEvictionHint();
    }
    const ollamaOverrideToggle = document.getElementById('s-allow-ollama-override-admin');
    if (ollamaOverrideToggle) ollamaOverrideToggle.checked = !!s.allow_ollama_api_override_admin;
    const openaiOverrideToggle = document.getElementById('s-allow-openai-override-admin');
    if (openaiOverrideToggle) openaiOverrideToggle.checked = !!s.allow_openai_api_override_admin;

    const clusterHideOfflineToggle = document.getElementById('s-cluster-hide-offline-monitoring');
    if (clusterHideOfflineToggle) clusterHideOfflineToggle.checked = !!s.cluster_hide_offline_monitoring;
    const advertiseRemoteToggle = document.getElementById('s-cluster-advertise-remote-models');
    if (advertiseRemoteToggle) advertiseRemoteToggle.checked = !!s.cluster_advertise_remote_models;
    const advertiseTagToggle = document.getElementById('s-cluster-advertise-node-tag');
    if (advertiseTagToggle) advertiseTagToggle.checked = !!s.cluster_advertise_node_tag;
    updateAdvertiseTagState();

    // The db mirror checkbox is deliberately NOT set here - loadStorageStatus()
    // owns it, because only the backend knows the effective value once the
    // LLAMAMAN_DB_MIRROR override is in play.

    const recordingModeSelect = document.getElementById('s-recording-mode');
    if (recordingModeSelect) {
      const mode = s.recording_mode === 'per_request' || s.recording_mode === 'per_conversation'
        ? s.recording_mode : 'off';
      recordingModeSelect.value = mode;
    }
    const recordingRetentionInput = document.getElementById('s-recording-retention-days');
    if (recordingRetentionInput) {
      const days = Number.isFinite(Number(s.recording_retention_days)) ? Number(s.recording_retention_days) : 30;
      recordingRetentionInput.value = String(Math.max(0, days));
    }

    const staleEnabled = document.getElementById('s-stale-records-enabled');
    if (staleEnabled) staleEnabled.checked = !!c.stale_records_enabled;
    const staleInterval = document.getElementById('s-stale-records-interval');
    if (staleInterval) staleInterval.value = c.stale_records_interval_min ?? 5;
    renderCleanupLastRan('s-stale-records-last-ran', c.stale_records_last_run_at);

    await loadHuggingFaceTokens();
  } catch (e) {}
}

async function refreshCleanupLastRan() {
  try {
    const dlLabel = document.getElementById('s-dl-cleanup-last-ran');
    const instLabel = document.getElementById('s-inst-cleanup-last-ran');
    if (!dlLabel && !instLabel) return;
    const res = await apiFetch('/api/settings');
    if (!res) return;
    const s = await res.json();
    const c = s.cleanup || {};
    renderCleanupLastRan('s-dl-cleanup-last-ran', c.downloads_last_run_at);
    renderCleanupLastRan('s-inst-cleanup-last-ran', c.instances_last_run_at);
    renderCleanupLastRan('s-orphan-containers-last-ran', c.orphan_containers_last_run_at);
  } catch (e) {}
}

async function saveSettings() {
  if (!document.getElementById('s-dl-cleanup-enabled')) return;
  const payload = {
    cleanup: {
      downloads_enabled: document.getElementById('s-dl-cleanup-enabled').checked,
      downloads_max_age_hours: parseInt(document.getElementById('s-dl-cleanup-age').value) || 24,
      instances_enabled: document.getElementById('s-inst-cleanup-enabled').checked,
      instances_max_age_hours: parseInt(document.getElementById('s-inst-cleanup-age').value) || 24,
      orphan_containers_enabled: document.getElementById('s-orphan-containers-enabled').checked,
      stale_records_enabled: document.getElementById('s-stale-records-enabled').checked,
      stale_records_interval_min: parseInt(document.getElementById('s-stale-records-interval').value) || 5,
    }
  };
  try {
    const res = await apiFetch('/api/settings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (res && res.ok) {
      const status = document.getElementById('settings-status');
      status.textContent = 'Saved.';
      setTimeout(() => { status.textContent = ''; }, 2000);
    }
  } catch (e) {}
}

function renderCleanupLastRan(elementId, ts) {
  const el = document.getElementById(elementId);
  if (!el) return;
  if (!ts) {
    el.textContent = 'Never';
    return;
  }
  const date = new Date(ts * 1000);
  if (Number.isNaN(date.getTime())) {
    el.textContent = 'Never';
    return;
  }
  el.textContent = date.toLocaleString();
}

function updateAuthHint() {
  const hint = document.getElementById('auth-hint');
  const toggle = document.getElementById('s-require-auth');
  if (!hint || !toggle) return;
  hint.textContent = toggle.checked
    ? 'All API requests (including model loading) require a valid bearer token.'
    : 'Model loading endpoints are open. Only management endpoints require authentication.';
}

function updateAdminUiEvictionHint() {
  // The hint is now the info-tip beside the label, so update its tooltip
  // (data-tip) rather than textContent - the latter would wipe out the icon.
  const hint = document.getElementById('admin-ui-eviction-hint');
  const toggle = document.getElementById('s-admin-ui-enforce-max-models');
  if (!hint || !toggle) return;
  hint.setAttribute('data-tip', toggle.checked
    ? 'Admin UI launches will evict the least-recently-used non-embedding model when the cap is full.'
    : 'Admin UI launches can go beyond the cap after a confirmation prompt instead of evicting an existing model.');
}

async function saveRequireAuth() {
  const toggle = document.getElementById('s-require-auth');
  if (!toggle) return;
  try {
    const res = await apiFetch('/api/settings');
    if (!res) return;
    const current = await res.json();
    current.require_auth = toggle.checked;
    const save = await apiFetch('/api/settings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(current),
    });
    if (save && save.ok) {
      updateAuthHint();
      toast(toggle.checked ? 'Authentication required for all endpoints' : 'Model endpoints are now open', 'info');
    }
  } catch (e) {
    toast('Error saving auth setting: ' + e.message, 'error');
  }
}

async function saveAppSettings() {
  const adminToggle = document.getElementById('s-admin-ui-enforce-max-models');
  const ollamaToggle = document.getElementById('s-allow-ollama-override-admin');
  const openaiToggle = document.getElementById('s-allow-openai-override-admin');
  const clusterHideOfflineToggle = document.getElementById('s-cluster-hide-offline-monitoring');
  const advertiseRemoteToggle = document.getElementById('s-cluster-advertise-remote-models');
  const advertiseTagToggle = document.getElementById('s-cluster-advertise-node-tag');
  const recordingModeSelect = document.getElementById('s-recording-mode');
  const recordingRetentionInput = document.getElementById('s-recording-retention-days');
  const dbMirrorToggle = document.getElementById('s-db-mirror-enabled');
  if (!adminToggle && !ollamaToggle && !openaiToggle && !clusterHideOfflineToggle && !recordingModeSelect && !recordingRetentionInput && !dbMirrorToggle) return;
  try {
    const payload = {};
    if (adminToggle) payload.admin_ui_enforce_max_models = adminToggle.checked;
    if (ollamaToggle) payload.allow_ollama_api_override_admin = ollamaToggle.checked;
    if (openaiToggle) payload.allow_openai_api_override_admin = openaiToggle.checked;
    if (clusterHideOfflineToggle) payload.cluster_hide_offline_monitoring = clusterHideOfflineToggle.checked;
    if (advertiseRemoteToggle) payload.cluster_advertise_remote_models = advertiseRemoteToggle.checked;
    if (advertiseTagToggle) payload.cluster_advertise_node_tag = advertiseTagToggle.checked;
    if (dbMirrorToggle) payload.db_mirror_enabled = dbMirrorToggle.checked;
    if (recordingModeSelect) payload.recording_mode = recordingModeSelect.value;
    if (recordingRetentionInput) {
      const n = parseInt(recordingRetentionInput.value, 10);
      payload.recording_retention_days = Number.isFinite(n) && n >= 0 ? n : 30;
    }
    const res = await apiFetch('/api/settings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (res && res.ok) {
      updateAdminUiEvictionHint();
      toast('App settings saved', 'info');
    }
  } catch (e) {
    toast('Error saving app settings: ' + e.message, 'error');
  }
}

function buildModelsExportFilename() {
  const now = new Date();
  const pad = (value) => String(value).padStart(2, '0');
  const stamp = [
    now.getFullYear(),
    pad(now.getMonth() + 1),
    pad(now.getDate()),
  ].join('') + '-' + [
    pad(now.getHours()),
    pad(now.getMinutes()),
    pad(now.getSeconds()),
  ].join('');
  return `llamaman-models-${stamp}.json`;
}

async function downloadStoredModelsJson() {
  const button = document.getElementById('btn-download-models-json');
  if (!button) return;

  const originalHtml = button.innerHTML;
  button.disabled = true;
  button.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Preparing...';

  try {
    const [modelsRes, presetsRes] = await Promise.all([
      apiFetch('/api/models'),
      apiFetch('/api/presets'),
    ]);
    const models = await readApiResponse(modelsRes);
    if (!modelsRes || !modelsRes.ok) {
      throw new Error(models.error || 'Unable to load models');
    }
    const presets = presetsRes && presetsRes.ok ? await presetsRes.json() : {};

    const exported = models.map(({ path, size_bytes, size_display, ...rest }) => {
      const preset = presets[path];
      return preset ? { ...rest, preset } : rest;
    });

    const blob = new Blob([JSON.stringify(exported, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = buildModelsExportFilename();
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
    toast(`Downloaded ${exported.length} stored models`, 'info');
  } catch (e) {
    toast('Error downloading stored models JSON: ' + e.message, 'error');
  } finally {
    button.disabled = false;
    button.innerHTML = originalHtml;
  }
}

const requireAuthToggle = document.getElementById('s-require-auth');
if (requireAuthToggle) {
  requireAuthToggle.addEventListener('change', saveRequireAuth);
}

const adminUiEvictionToggle = document.getElementById('s-admin-ui-enforce-max-models');
if (adminUiEvictionToggle) {
  adminUiEvictionToggle.addEventListener('change', saveAppSettings);
}

const ollamaOverrideToggle = document.getElementById('s-allow-ollama-override-admin');
if (ollamaOverrideToggle) {
  ollamaOverrideToggle.addEventListener('change', saveAppSettings);
}

const openaiOverrideToggle = document.getElementById('s-allow-openai-override-admin');
if (openaiOverrideToggle) {
  openaiOverrideToggle.addEventListener('change', saveAppSettings);
}

const clusterHideOfflineToggle = document.getElementById('s-cluster-hide-offline-monitoring');
if (clusterHideOfflineToggle) {
  clusterHideOfflineToggle.addEventListener('change', () => {
    saveAppSettings();
    // Reflect on the monitoring cards now instead of waiting for the cluster poll.
    if (typeof isClusterActive === 'function' && isClusterActive()
        && typeof renderClusterStats === 'function' && window.clusterState) {
      renderClusterStats(window.clusterState.nodes || []);
    }
  });
}

// The node tag only applies while remote models are advertised.
function updateAdvertiseTagState() {
  const remote = document.getElementById('s-cluster-advertise-remote-models');
  const tag = document.getElementById('s-cluster-advertise-node-tag');
  if (!remote || !tag) return;
  tag.disabled = !remote.checked;
}

for (const id of ['s-cluster-advertise-remote-models', 's-cluster-advertise-node-tag']) {
  const el = document.getElementById(id);
  if (el) el.addEventListener('change', () => { updateAdvertiseTagState(); saveAppSettings(); });
}

const recordingModeSelect = document.getElementById('s-recording-mode');
if (recordingModeSelect) {
  recordingModeSelect.addEventListener('change', saveAppSettings);
}

const recordingRetentionInput = document.getElementById('s-recording-retention-days');
if (recordingRetentionInput) {
  recordingRetentionInput.addEventListener('change', saveAppSettings);
}

// Without this the checkbox is write-only: saveAppSettings() reads it into the
// payload, but nothing ever triggered the save, so ticking it sent no request
// at all - and loadStorageStatus() then reset it from the effective state a few
// seconds later, which looks exactly like the save failing.
const dbMirrorEnabledToggle = document.getElementById('s-db-mirror-enabled');
if (dbMirrorEnabledToggle) {
  dbMirrorEnabledToggle.addEventListener('change', saveAppSettings);
}

const downloadModelsJsonBtn = document.getElementById('btn-download-models-json');
if (downloadModelsJsonBtn) {
  downloadModelsJsonBtn.addEventListener('click', downloadStoredModelsJson);
}

const saveSettingsBtn = document.getElementById('btn-save-settings');
if (saveSettingsBtn) saveSettingsBtn.addEventListener('click', saveSettings);

// -------------------------------------------------------------------------
// Hugging Face Tokens
// -------------------------------------------------------------------------
function populateDownloadTokenOptions() {
  const select = document.getElementById('d-token-id');
  const hint = document.getElementById('d-token-hint');
  if (!select) return;

  const selected = select.value;
  select.innerHTML = '<option value="">No token</option>';
  huggingFaceTokens.forEach(token => {
    const option = document.createElement('option');
    option.value = token.id;
    option.textContent = `${token.name} (${token.preview})`;
    select.appendChild(option);
  });

  if (huggingFaceTokens.some(token => token.id === selected)) {
    select.value = selected;
  }

  if (hint) {
    hint.textContent = huggingFaceTokens.length > 0
      ? 'Pick a saved token for gated or private repos, or leave this on "No token".'
      : 'Use the Hugging Face tab in Settings to save tokens for gated or private repos.';
  }
}

async function loadHuggingFaceTokens() {
  const list = document.getElementById('hf-tokens-list');
  try {
    const res = await apiFetch('/api/settings/huggingface-tokens');
    if (!res) return;
    huggingFaceTokens = await res.json();
  } catch (e) {
    huggingFaceTokens = [];
  }

  populateDownloadTokenOptions();
  if (!list) return;

  if (huggingFaceTokens.length === 0) {
    list.innerHTML = '<div class="tbl-empty">No tokens yet - add one below.</div>';
    return;
  }

  list.innerHTML = '';
  huggingFaceTokens.forEach(token => {
    const created = token.created_at
      ? new Date(typeof token.created_at === 'number'
          ? token.created_at * 1000
          : token.created_at).toLocaleDateString()
      : '';
    const item = document.createElement('div');
    item.className = 'tbl-row';
    item.innerHTML = `
      <span class="tbl-name">${escHtml(token.name)}</span>
      <code class="tbl-mono">${escHtml(token.preview)}</code>
      <span class="tbl-muted">${escHtml(created)}</span>
      <span class="ic-actions pill-group"><button class="ic-btn ic-btn-danger btn-hf-token-delete" data-id="${token.id}" title="Delete token" aria-label="Delete token"><i class="fa-solid fa-trash"></i></button></span>
    `;
    list.appendChild(item);
  });

  list.querySelectorAll('.btn-hf-token-delete').forEach(btn => {
    btn.addEventListener('click', () => deleteHuggingFaceToken(btn.dataset.id));
  });
}

async function createHuggingFaceToken() {
  const nameInput = document.getElementById('hf-token-name');
  const valueInput = document.getElementById('hf-token-value');
  if (!nameInput || !valueInput) return;

  const name = nameInput.value.trim() || 'Untitled';
  const token = valueInput.value.trim();
  if (!token) {
    toast('Token value is required', 'error');
    return;
  }

  try {
    const res = await apiFetch('/api/settings/huggingface-tokens', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name, token }),
    });
    const data = await res.json();
    if (res.ok) {
      toast('Hugging Face token saved', 'success');
      nameInput.value = '';
      valueInput.value = '';
      await loadHuggingFaceTokens();
    } else {
      toast(`Failed: ${data.error}`, 'error');
    }
  } catch (e) {
    toast('Error saving token: ' + e.message, 'error');
  }
}

async function deleteHuggingFaceToken(id) {
  const ok = await showConfirm('Delete Hugging Face Token', 'Delete this saved Hugging Face token?');
  if (!ok) return;
  try {
    const res = await apiFetch(`/api/settings/huggingface-tokens/${id}`, { method: 'DELETE' });
    if (res.ok) {
      toast('Hugging Face token deleted', 'info');
      await loadHuggingFaceTokens();
    } else {
      const data = await res.json();
      toast(`Failed: ${data.error}`, 'error');
    }
  } catch (e) {
    toast('Error deleting token: ' + e.message, 'error');
  }
}

const btnSaveHfToken = document.getElementById('btn-save-hf-token');
if (btnSaveHfToken) btnSaveHfToken.addEventListener('click', createHuggingFaceToken);

// -------------------------------------------------------------------------
// API Keys
// -------------------------------------------------------------------------
async function loadApiKeys() {
  const list = document.getElementById('api-keys-list');
  if (!list) return;
  try {
    const res = await apiFetch('/api/api-keys');
    const keys = await res.json();
    if (keys.length === 0) {
      list.innerHTML = '<div class="tbl-empty">No API keys yet - the API is open to all requests.</div>';
      return;
    }
    list.innerHTML = '';
    const today = new Date().toISOString().slice(0, 10);   // UTC, like the stored date
    keys.forEach(k => {
      const used = keyLastUsed(k.last_used_on, today);
      const date = k.created_at
        ? new Date(typeof k.created_at === 'number'
            ? k.created_at * 1000
            : k.created_at).toLocaleDateString()
        : '';
      const item = document.createElement('div');
      item.className = 'tbl-row tbl-keys';
      item.innerHTML = `
        <span class="tbl-name">${escHtml(k.name)}</span>
        <code class="tbl-mono">${escHtml(k.prefix)}…</code>
        <span class="tbl-muted">${date}</span>
        <span class="tbl-muted" title="${escHtml(used.title)}">${escHtml(used.text)}</span>
        <span class="ic-actions pill-group"><button class="ic-btn ic-btn-danger btn-ak-delete" data-id="${k.id}" title="Revoke key" aria-label="Revoke key"><i class="fa-solid fa-trash"></i></button></span>
      `;
      list.appendChild(item);
    });
    list.querySelectorAll('.btn-ak-delete').forEach(btn => {
      btn.addEventListener('click', () => revokeApiKey(btn.dataset.id));
    });
  } catch (e) { /* ignore */ }
}

async function createApiKey() {
  const nameInput = document.getElementById('ak-name');
  const name = nameInput.value.trim() || 'Untitled';
  try {
    const res = await apiFetch('/api/api-keys', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name }),
    });
    const data = await res.json();
    if (res.ok) {
      toast('API key created', 'success');
      nameInput.value = '';
      // Show the key in a modal
      document.getElementById('api-key-value').textContent = data.key;
      document.getElementById('api-key-modal').classList.add('open');
      await loadApiKeys();
    } else {
      toast(`Failed: ${data.error}`, 'error');
    }
  } catch (e) {
    toast('Error creating key: ' + e.message, 'error');
  }
}

async function revokeApiKey(id) {
  const ok = await showConfirm('Revoke API Key', 'Revoke this API key? Any tools using it will lose access.');
  if (!ok) return;
  try {
    const res = await apiFetch(`/api/api-keys/${id}`, { method: 'DELETE' });
    if (res.ok) {
      toast('API key revoked', 'info');
      await loadApiKeys();
    }
  } catch (e) {
    toast('Error: ' + e.message, 'error');
  }
}

const btnCreateKey = document.getElementById('btn-create-api-key');
if (btnCreateKey) btnCreateKey.addEventListener('click', createApiKey);

const btnCopyKey = document.getElementById('btn-copy-api-key');
if (btnCopyKey) btnCopyKey.addEventListener('click', () => {
  const key = document.getElementById('api-key-value').textContent;
  const icon = btnCopyKey.querySelector('i');

  const onCopied = () => {
    if (icon) {
      icon.className = 'fa-solid fa-check';
      icon.classList.add('icon-copy-success');
      setTimeout(() => { icon.className = 'fa-solid fa-copy'; }, 2000);
    }
  };

  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(key).then(onCopied);
  } else {
    const ta = document.createElement('textarea');
    ta.className = 'clipboard-copy-buffer';
    ta.value = key;
    document.body.appendChild(ta);
    ta.select();
    document.execCommand('copy');
    document.body.removeChild(ta);
    onCopied();
  }
});

const apiKeyModal = document.getElementById('api-key-modal');
const btnCloseApiKeyModal = document.getElementById('btn-close-api-key-modal');
if (btnCloseApiKeyModal) btnCloseApiKeyModal.addEventListener('click', () => apiKeyModal.classList.remove('open'));
if (apiKeyModal) apiKeyModal.addEventListener('click', (e) => {
  if (e.target === apiKeyModal) apiKeyModal.classList.remove('open');
});

// -------------------------------------------------------------------------
// Download Settings (global speed limit)
// -------------------------------------------------------------------------
function updateDownloadRetryCountState() {
  const toggle = document.getElementById('s-auto-retry-failed-downloads');
  const input = document.getElementById('s-retry-count-per-failed-download');
  if (!toggle || !input) return;
  input.disabled = !toggle.checked;
}

function updateAutoUpdateScanState() {
  const toggle = document.getElementById('s-auto-update-scan-enabled');
  const input = document.getElementById('s-auto-update-scan-interval');
  if (!toggle || !input) return;
  input.disabled = !toggle.checked;
}

async function saveDownloadSettings() {
  const limitMbps = parseFloat(document.getElementById('s-global-speed-limit').value) || 0;
  const autoRetryFailedDownloads = !!document.getElementById('s-auto-retry-failed-downloads')?.checked;
  const retryCountPerFailedDownload = Math.max(
    1,
    parseInt(document.getElementById('s-retry-count-per-failed-download').value, 10) || 3,
  );
  const autoUpdateScanEnabled = !!document.getElementById('s-auto-update-scan-enabled')?.checked;
  const autoUpdateScanInterval = Math.max(
    1,
    parseInt(document.getElementById('s-auto-update-scan-interval')?.value, 10) || 24,
  );
  try {
    const res = await apiFetch('/api/settings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        global_speed_limit_mbps: limitMbps,
        auto_retry_failed_downloads: autoRetryFailedDownloads,
        retry_count_per_failed_download: retryCountPerFailedDownload,
        auto_update_scan_enabled: autoUpdateScanEnabled,
        auto_update_scan_interval_hours: autoUpdateScanInterval,
      }),
    });
    if (res && res.ok) {
      const status = document.getElementById('download-settings-status');
      status.textContent = limitMbps > 0 ? `Saved - ${limitMbps} Mbps limit active` : 'Saved - unlimited';
      setTimeout(() => { status.textContent = ''; }, 3000);
    }
  } catch (e) {
    toast('Error saving download settings: ' + e.message, 'error');
  }
}

const btnSaveDownloadSettings = document.getElementById('btn-save-download-settings');
if (btnSaveDownloadSettings) btnSaveDownloadSettings.addEventListener('click', saveDownloadSettings);
const autoRetryFailedDownloadsToggle = document.getElementById('s-auto-retry-failed-downloads');
if (autoRetryFailedDownloadsToggle) {
  autoRetryFailedDownloadsToggle.addEventListener('change', updateDownloadRetryCountState);
  updateDownloadRetryCountState();
}
const autoUpdateScanToggle = document.getElementById('s-auto-update-scan-enabled');
if (autoUpdateScanToggle) {
  autoUpdateScanToggle.addEventListener('change', updateAutoUpdateScanState);
  updateAutoUpdateScanState();
}

// -------------------------------------------------------------------------
// Docker Image Management
// -------------------------------------------------------------------------

let _pullStatusInterval = null;

// The images of every engine besides the default one (/api/images
// engine_images). An engine with a card of its own draws it (its images
// hook, e.g. strata_ui.js; called with null when the node lists none, so it
// can hide its card); any other engine gets a plain card (engineImagesCard).
function renderEngineImages(engineImages) {
  const recs = engineImages || [];
  const own = engineUiNames().filter(n => engineUi(n).images);
  own.forEach(n => engineUi(n).images(recs.find(r => r.engine === n) || null));
  const box = document.getElementById('engine-images-cards');
  if (!box) return;
  const plain = recs.filter(r => !own.includes(r.engine));
  box.innerHTML = plain.map(engineImagesCard).join('');
  plain.forEach(rec => {
    const card = [...box.querySelectorAll('[data-engine-images]')].find(c => c.dataset.engineImages === rec.engine);
    if (!card) return;
    const list = card.querySelector('.engine-pulled-list');
    // The images the node can use, pulled or not, then the others pulled for it.
    list.innerHTML = engineImageRows(rec).map(p => imageRowHtml(p, rec.engine, p.is_default)).join('')
      || `<div class="list-empty-state">No ${escHtml(rec.label || rec.engine)} images - add one below.</div>`;
    bindImageRowButtons(list);
    const input = card.querySelector('.engine-pull-name');
    const btn = card.querySelector('.engine-pull-btn');
    btn.addEventListener('click', () => {
      const name = input.value.trim();
      if (!name) { toast('Enter an image name first', 'error'); return; }
      triggerImagePull(name, rec.engine);
      input.value = '';
    });
    input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') { e.preventDefault(); btn.click(); }
    });
  });
}

// One tracked image's row (in every engine's list).
function imageRowHtml(img, engine, isDefault) {
  const digestShort = img.digest ? img.digest.replace('sha256:', '').slice(0, 12) : '-';
  const size = img.size_mb ? (img.size_mb >= 1024 ? `${(img.size_mb / 1024).toFixed(1)} GB` : `${img.size_mb} MB`) : '-';
  const pulledAt = img.last_pulled_at ? new Date(img.last_pulled_at * 1000).toLocaleString() : 'Never';
  const badges = (isDefault ? '<span class="img-badge is-default">Default</span>' : '')
    + (img.present ? '<span class="img-badge is-local">Local</span>' : '<span class="img-badge is-missing">Not pulled</span>');
  const pullLabel = img.present ? 'Pull again (update)' : 'Pull';
  return `<div class="img-row${img.present ? '' : ' is-missing'}">
    <span class="img-name"><span class="img-name-text" title="${escHtml(img.name)}">${escHtml(img.name)}</span>${badges}</span>
    <code class="img-digest" title="${escHtml(img.digest || '')}">${escHtml(digestShort)}</code>
    <span class="img-size">${escHtml(size)}</span>
    <span class="img-when">${escHtml(pulledAt)}</span>
    <span class="ic-actions pill-group">
      <button class="ic-btn btn-image-pull" data-image="${escHtml(img.name)}" data-engine="${engine}" title="${pullLabel}" aria-label="${pullLabel}"><i class="fa-solid ${img.present ? 'fa-rotate' : 'fa-arrow-down'}"></i></button>
      <button class="ic-btn ic-btn-danger btn-image-delete" data-image="${escHtml(img.name)}" title="Delete (blocked while a running instance uses it)" aria-label="Delete image"><i class="fa-solid fa-trash"></i></button>
    </span>
  </div>`;
}

function bindImageRowButtons(box) {
  box.querySelectorAll('.btn-image-pull').forEach(btn => {
    btn.addEventListener('click', () => triggerImagePull(btn.dataset.image, btn.dataset.engine));
  });
  box.querySelectorAll('.btn-image-delete').forEach(btn => {
    btn.addEventListener('click', () => deleteImage(btn.dataset.image));
  });
}

async function loadImages() {
  const list = document.getElementById('images-list');
  if (!list) return;
  try {
    const res = await nodeFetch(getImagesNode(), '/api/images');
    if (!res) return;
    const data = await res.json();

    const autoToggle = document.getElementById('s-image-auto-update');
    if (autoToggle) autoToggle.checked = !!data.auto_update_enabled;
    const intervalInput = document.getElementById('s-image-update-interval');
    if (intervalInput) intervalInput.value = data.auto_update_interval_hours ?? 24;

    renderEngineImages(data.engine_images || []);

    if (!data.images || data.images.length === 0) {
      list.innerHTML = '<div class="list-empty-state">No images yet - add one below.</div>';
    } else {
      list.innerHTML = data.images.map(img => imageRowHtml(img, defaultEngine(), img.name === data.current_image)).join('');
      bindImageRowButtons(list);
    }
    // Keep the launch-form image dropdown in sync with available images.
    if (typeof populateLaunchImageSelect === 'function') populateLaunchImageSelect();
  } catch (e) {
    const list = document.getElementById('images-list');
    if (list) list.innerHTML = '<div class="list-empty-state">Error loading images.</div>';
  }
}

async function triggerImagePull(imageName, engine = defaultEngine()) {
  const statusEl = document.getElementById('image-pull-status');
  try {
    const res = await nodeFetch(getImagesNode(), '/api/images/pull', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image: imageName, engine }),
    });
    const data = await res.json();
    if (!res.ok) {
      toast(`Pull failed: ${data.error}`, 'error');
      return;
    }
    toast(`Pulling ${imageName}…`, 'info');
    if (statusEl) {
      statusEl.hidden = false;
      statusEl.textContent = 'Pulling…';
    }
    startPullStatusPolling();
  } catch (e) {
    toast('Error starting pull: ' + e.message, 'error');
  }
}

function startPullStatusPolling() {
  if (_pullStatusInterval) return;
  _pullStatusInterval = setInterval(pollPullStatus, 2000);
}

async function pollPullStatus() {
  const statusEl = document.getElementById('image-pull-status');
  try {
    const res = await nodeFetch(getImagesNode(), '/api/images/pull-status');
    if (!res) return;
    const state = await res.json();

    if (state.status === 'pulling') {
      if (statusEl) {
        statusEl.hidden = false;
        statusEl.textContent = `Pulling ${state.image}: ${state.message}`;
      }
      return;
    }

    // Done or error - stop polling
    clearInterval(_pullStatusInterval);
    _pullStatusInterval = null;

    if (state.status === 'done') {
      if (statusEl) statusEl.hidden = true;
      toast(`Image updated: ${state.image}`, 'success');
      await loadImages();
    } else if (state.status === 'error') {
      if (statusEl) {
        statusEl.hidden = false;
        statusEl.textContent = `Pull error: ${state.message}`;
      }
      toast(`Pull error: ${state.message}`, 'error');
    } else {
      if (statusEl) statusEl.hidden = true;
    }
  } catch (e) { /* ignore */ }
}

async function saveImageSettings() {
  const autoToggle = document.getElementById('s-image-auto-update');
  const intervalInput = document.getElementById('s-image-update-interval');
  if (!autoToggle || !intervalInput) return;

  try {
    const res = await nodeFetch(getImagesNode(), '/api/images/settings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        auto_update_enabled: autoToggle.checked,
        auto_update_interval_hours: parseInt(intervalInput.value) || 24,
      }),
    });
    if (!res || !res.ok) toast('Could not save the auto-update setting', 'error');
  } catch (e) {
    toast('Error saving image settings: ' + e.message, 'error');
  }
}

async function deleteImage(imageName) {
  if (!confirm(`Remove image "${imageName}" from Docker?\n\nThis deletes the local image. You can re-pull it at any time.`)) return;
  try {
    const res = await nodeFetch(getImagesNode(), '/api/images', {
      method: 'DELETE',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image: imageName }),
    });
    const data = await res.json();
    if (!res.ok) {
      toast(`Remove failed: ${data.error}`, 'error');
      return;
    }
    toast(`Removed: ${imageName}`, 'success');
    await loadImages();
  } catch (e) {
    toast('Error removing image: ' + e.message, 'error');
  }
}

const btnSaveImageSettings = document.getElementById('btn-save-image-settings');
if (btnSaveImageSettings) btnSaveImageSettings.addEventListener('click', saveImageSettings);

const btnRestoreModelsJson = document.getElementById('btn-restore-models-json');
const fileRestoreModels = document.getElementById('f-restore-models-file');

if (btnRestoreModelsJson && fileRestoreModels) {
  btnRestoreModelsJson.addEventListener('click', () => fileRestoreModels.click());
  fileRestoreModels.addEventListener('change', async () => {
    const file = fileRestoreModels.files[0];
    if (!file) return;
    fileRestoreModels.value = '';

    let entries;
    try {
      entries = JSON.parse(await file.text());
    } catch (e) {
      toast('Invalid JSON file', 'error');
      return;
    }
    if (!Array.isArray(entries)) {
      toast('Expected a JSON array', 'error');
      return;
    }

    btnRestoreModelsJson.disabled = true;
    const originalHtml = btnRestoreModelsJson.innerHTML;
    btnRestoreModelsJson.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Restoring...';

    try {
      const res = await apiFetch('/api/restore', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(entries),
      });
      const data = await res.json();
      if (!res.ok) {
        toast(`Restore failed: ${data.error}`, 'error');
        return;
      }

      const { summary, results } = data;
      toast(`Restore: ${summary.present} present, ${summary.queued} queued, ${summary.missing} no source${summary.errors ? `, ${summary.errors} errors` : ''}`, 'info');

      const container = document.getElementById('restore-results');
      const list = document.getElementById('restore-results-list');
      if (container && list) {
        const statusBadge = (r) => {
          if (r.status === 'present') return '<span class="badge badge-ok">present</span>';
          if (r.status === 'queued') return '<span class="badge badge-info">download queued</span>';
          if (r.status === 'missing') return '<span class="badge badge-warn">no source</span>';
          return `<span class="badge badge-warn">error: ${escHtml(r.error || '')}</span>`;
        };
        list.innerHTML = results.map(r => `
          <div class="dl-item">
            <div class="dl-item-top">
              <span class="dl-item-name">${escHtml(r.name)}</span>
              ${statusBadge(r)}
            </div>
          </div>
        `).join('');
        container.hidden = false;
      }
    } catch (e) {
      toast('Restore error: ' + e.message, 'error');
    } finally {
      btnRestoreModelsJson.disabled = false;
      btnRestoreModelsJson.innerHTML = originalHtml;
    }
  });
}

document.getElementById('f-image-pull-name')?.addEventListener('keydown', (e) => {
  if (e.key === 'Enter') {
    e.preventDefault();
    document.getElementById('btn-pull-by-name')?.click();
  }
});

const btnPullByName = document.getElementById('btn-pull-by-name');
if (btnPullByName) btnPullByName.addEventListener('click', () => {
  const input = document.getElementById('f-image-pull-name');
  const name = input ? input.value.trim() : '';
  if (!name) { toast('Enter an image name first', 'error'); return; }
  triggerImagePull(name, defaultEngine());
  if (input) input.value = '';
});
