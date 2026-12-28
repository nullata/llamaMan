// Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

// -------------------------------------------------------------------------
// Runtime settings (issue #124): values that used to be environment
// variables, shown wherever they belong in Settings. Each panel marked
// data-rt-panel loads them from the node its picker selects (data-rt-node="x"
// follows the #x-node select; this node outside a cluster) and fills its .rt-rows
// [data-rt-keys]. Until a value is saved it comes from the environment; a
// panel with any such value shows a deprecation banner.
// -------------------------------------------------------------------------

(function () {
  const panels = [...document.querySelectorAll('[data-rt-panel]')];
  if (!panels.length) return;

  const UNITS = {
    max_models: 'models', idle_timeout_min: 'minutes', health_check_timeout_s: 'seconds',
    model_load_timeout_s: 'seconds', request_timeout_s: 'seconds', strata_load_timeout_s: 'seconds',
    pdf_max_concurrent: 'pages', audio_upload_max_mb: 'MB', cluster_online_window_s: 'seconds',
  };
  const LABEL = {
    max_models: 'Max models loaded at once', idle_timeout_min: 'Idle timeout for API-loaded models',
    health_check_timeout_s: 'Health check timeout', model_load_timeout_s: 'Model load timeout',
    request_timeout_s: 'Request timeout', strata_load_timeout_s: 'Strata load timeout',
    pdf_max_concurrent: 'PDF pages rasterized at once', audio_upload_max_mb: 'Largest audio upload',
    cluster_online_window_s: 'Node offline after',
    gpu_type: 'GPU type', gpu_devices: 'GPUs instances may use', strata_enabled: 'Strata engine',
    llama_image: 'Default llama.cpp image', strata_image: 'Default Strata image', strata_build_image: 'Built image name',
    strata_repo: 'Repository', strata_repo_ref: 'Branch, tag or commit', strata_web_hosts: 'Extra web app hosts',
  };
  const HELP = {
    max_models: 'Instances counted against the limit at once; launching another evicts the least recently used. 0 is unlimited.',
    idle_timeout_min: 'Stops models the API loaded on demand after this long without requests. 0 keeps them loaded.',
    health_check_timeout_s: 'How long one health probe of an instance may take.',
    model_load_timeout_s: 'How long a llama.cpp instance may take to load before it counts as failed.',
    request_timeout_s: 'How long a request may wait for a slot and run before it is cut off.',
    strata_load_timeout_s: 'A first Strata start downloads and prepares the model, so this is much longer.',
    pdf_max_concurrent: 'PDF pages turned into images at once, across all instances. Each uses CPU and a few hundred MB of RAM.',
    audio_upload_max_mb: 'Largest file a speech-to-text request may upload (/v1/audio/transcriptions). Larger ones get 413.',
    cluster_online_window_s: 'A node that has not sent a heartbeat for this long is shown as offline.',
    gpu_type: 'Which GPU runtime instances get. Auto-detect covers NVIDIA, AMD and Intel; Vulkan is only ever chosen here.',
    gpu_devices: 'GPU numbers, e.g. 0,1. Empty means all. An instance can still pick its own.',
    strata_enabled: 'Offer the Strata engine on this node (needs an NVIDIA or supported AMD GPU).',
    llama_image: 'Used when a launch doesn’t pick an image. Empty picks one for the GPU type.',
    strata_image: 'Used when a Strata launch doesn’t pick an image.',
    strata_build_image: 'The tag the “Pull repo & build latest” button builds.',
    strata_repo: 'GitHub owner/name the build downloads.',
    strata_repo_ref: 'What the build checks out.',
    strata_web_hosts: 'Host names or IPs (comma-separated) a browser uses to open a Strata instance’s web app.',
  };
  const GPU_LABEL = { cuda: 'NVIDIA (CUDA)', rocm: 'AMD (ROCm)', intel: 'Intel (SYCL)', vulkan: 'Vulkan' };
  const state = new Map();  // panel -> {backend, items, detected, node}

  const nodeFor = (panel) => panel.dataset.rtNode && typeof selectedNodeValue === 'function'
    ? selectedNodeValue(`${panel.dataset.rtNode}-node`) : null;
  const call = (panel, opts) => {
    const node = nodeFor(panel);
    return (node && typeof nodeFetch === 'function') ? nodeFetch(node, '/api/runtime-settings', opts) : apiFetch('/api/runtime-settings', opts);
  };

  function sourceTag(s) {
    if (s.source === 'env') return `<span class="src-tag is-env" title="Set by the ${escHtml(s.env)} environment variable">from ${escHtml(s.env)}</span>`;
    if (s.source === 'default') return '<span class="src-tag">default</span>';
    return '';
  }

  function control(s, detected) {
    const id = `rt-${s.key}-${Math.random().toString(36).slice(2, 7)}`;
    const attrs = `id="${id}" data-key="${s.key}" data-kind="${s.kind}"`;
    let html;
    if (s.kind === 'bool') {
      html = `<label class="toggle-switch" for="${id}"><input ${attrs} type="checkbox"${s.value ? ' checked' : ''} /><span class="toggle-slider"></span></label>`;
    } else if (s.kind === 'choice') {
      const auto = `Auto-detect${detected ? ` (found ${GPU_LABEL[detected] || detected})` : ' (none found)'}`;
      html = `<select ${attrs} class="set-input set-select">${s.choices.map(c =>
        `<option value="${escHtml(c)}"${c === s.value ? ' selected' : ''}>${c ? escHtml(GPU_LABEL[c] || c) : escHtml(auto)}</option>`).join('')}</select>`;
    } else if (s.kind === 'int') {
      html = `<span class="set-num"><input ${attrs} type="number" ${s.minimum != null ? `min="${s.minimum}"` : ''} step="1" value="${escHtml(String(s.value))}" />${UNITS[s.key] ? `<span>${UNITS[s.key]}</span>` : ''}</span>`;
    } else {
      // An image left on its default shows empty, so saving keeps "pick by GPU type".
      const value = s.kind === 'list' ? (s.value || []).join(', ')
        : (s.key === 'llama_image' && s.source === 'default') ? '' : (s.value ?? '');
      const ph = s.key === 'llama_image' ? (s.source === 'default' ? `${s.value} (for the GPU type)` : 'Pick by GPU type')
        : s.key === 'gpu_devices' ? 'All GPUs' : s.kind === 'list' ? 'none' : '';
      html = `<input ${attrs} type="text" class="set-input set-text-input" value="${escHtml(String(value))}" placeholder="${escHtml(ph)}" spellcheck="false" />`;
    }
    return { id, html };
  }

  function rowHtml(s, detected) {
    const c = control(s, detected);
    return `<div class="set-row">
      <div class="set-text">
        <label for="${c.id}">${escHtml(LABEL[s.key] || s.label)} ${sourceTag(s)}</label>
        <p class="set-help">${escHtml(HELP[s.key] || '')}</p>
      </div>
      <div class="set-control">${c.html}</div>
    </div>`;
  }

  function render(panel) {
    const st = state.get(panel);
    if (!st) return;
    const byKey = new Map(st.items.map(s => [s.key, s]));
    const shown = [];
    panel.querySelectorAll('.rt-rows[data-rt-keys]').forEach(box => {
      const items = box.dataset.rtKeys.split(',').map(k => byKey.get(k.trim())).filter(Boolean);
      shown.push(...items);
      box.innerHTML = items.map(s => rowHtml(s, st.detected)).join('');
    });
    const title = panel.querySelector('.rt-node-title');
    if (title) {
      const nodes = (window.clusterState || {}).nodes || [];
      const id = nodeFor(panel);
      const n = nodes.find(x => id ? x.node_id === id : x.is_self);
      title.textContent = !n ? 'This node' : n.is_self ? `This node (${n.node_name})` : n.node_name;
    }
    const banner = panel.querySelector('.env-banner');
    if (!banner) return;
    const fromEnv = shown.filter(s => s.source === 'env');
    banner.hidden = fromEnv.length === 0;
    if (fromEnv.length) {
      const store = st.backend === 'mariadb' ? 'the database' : 'llamaMan’s JSON storage';
      banner.innerHTML = `<i class="fa-solid fa-triangle-exclamation"></i>
        <div><strong>${fromEnv.length === 1 ? 'One setting here comes' : `${fromEnv.length} settings here come`} from environment variables</strong>
        (${fromEnv.map(s => `<code>${escHtml(s.env)}</code>`).join(', ')}).
        Environment configuration will be deprecated. Save to store ${fromEnv.length === 1 ? 'it' : 'them'} in ${store};
        after that the variables are ignored and can be removed from your compose file.</div>`;
    }
  }

  async function load(panel) {
    try {
      const res = await call(panel);
      if (!res || !res.ok) {
        // A peer on an older llamaMan has no runtime settings yet.
        state.delete(panel);
        panel.querySelectorAll('.rt-rows').forEach(b => {
          b.innerHTML = '<p class="set-help rt-unavailable">This node runs an older llamaMan without these settings; update it to change them here.</p>';
        });
        const banner = panel.querySelector('.env-banner');
        if (banner) banner.hidden = true;
        return;
      }
      const d = await res.json();
      state.set(panel, { backend: d.backend, items: d.settings || [], detected: d.gpu_detected });
      render(panel);
    } catch (e) { /* keep what is shown */ }
  }

  async function save(panel, btn) {
    const scope = btn.closest('[data-rt-scope]') || panel;
    const body = {};
    scope.querySelectorAll('[data-key]').forEach(el => {
      body[el.dataset.key] = el.type === 'checkbox' ? el.checked : el.value;
    });
    btn.disabled = true;
    try {
      const res = await call(panel, { method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
      const data = await readApiResponse(res);
      if (!res.ok) { toast(data.error || 'Could not save', 'error'); return; }
      const st = state.get(panel) || {};
      state.set(panel, { ...st, backend: data.backend, items: data.settings || [], detected: data.gpu_detected });
      render(panel);
      const status = scope.querySelector('.rt-status');
      if (status) { status.textContent = 'Saved'; setTimeout(() => { status.textContent = ''; }, 2500); }
      toast('Settings saved', 'success');
      if (panel.dataset.rtNode === 'images' && typeof loadImages === 'function') loadImages();
    } catch (e) {
      toast('Error saving: ' + e.message, 'error');
    } finally {
      btn.disabled = false;
    }
  }

  panels.forEach(panel => {
    panel.addEventListener('click', (e) => {
      const btn = e.target.closest('[data-rt-save]');
      if (btn) save(panel, btn);
    });
    load(panel);
  });
  // Node names arrive after the first load; refresh the section titles then.
  document.addEventListener('cluster-nodes-updated', () => panels.forEach(render));
  panels.filter(p => p.dataset.rtNode).forEach(panel => {
    document.getElementById(`${panel.dataset.rtNode}-node`)?.addEventListener('change', () => load(panel));
  });
})();
