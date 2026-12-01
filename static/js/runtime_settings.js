// Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

// -------------------------------------------------------------------------
// Settings -> Limits & timeouts (issue #124). Values that used to be
// environment variables: each shows where its value comes from. Until it is
// saved here it comes from the environment; saving stores every value on the
// page, after which the environment variables are ignored.
// -------------------------------------------------------------------------

(function () {
  const $ = (id) => document.getElementById(id);
  if (!$('settings-tab-runtime')) return;

  const UNITS = {
    max_models: 'models', idle_timeout_min: 'minutes', health_check_timeout_s: 'seconds',
    model_load_timeout_s: 'seconds', request_timeout_s: 'seconds', strata_load_timeout_s: 'seconds',
    pdf_max_concurrent: 'pages', cluster_online_window_s: 'seconds',
  };
  const HELP = {
    max_models: 'Instances counted against the limit at once; launching another evicts the least recently used. 0 is unlimited.',
    idle_timeout_min: 'Stops models the API loaded on demand after this long without requests. 0 keeps them loaded.',
    health_check_timeout_s: 'How long one health probe of an instance may take.',
    model_load_timeout_s: 'How long a llama.cpp instance may take to load before it counts as failed.',
    request_timeout_s: 'How long a request may wait for a slot and run before it is cut off.',
    strata_load_timeout_s: 'A first Strata start downloads and prepares the model, so this is much longer.',
    pdf_max_concurrent: 'PDF pages turned into images at once, across all instances. Each uses CPU and a few hundred MB of RAM.',
    cluster_online_window_s: 'A node that has not sent a heartbeat for this long is shown as offline.',
  };
  let backend = 'json';

  function sourceTag(s) {
    if (s.source === 'env') return `<span class="src-tag is-env" title="Set by the ${escHtml(s.env)} environment variable">from ${escHtml(s.env)}</span>`;
    if (s.source === 'default') return '<span class="src-tag">default</span>';
    return '';
  }

  function rowHtml(s) {
    const unit = UNITS[s.key] ? `<span>${UNITS[s.key]}</span>` : '';
    const label = s.label.replace(/,? (minutes|seconds).*$/, '').replace(/ \(.*\)$/, '');
    return `<div class="set-row">
      <div class="set-text">
        <label for="rt-${s.key}">${escHtml(label)} ${sourceTag(s)}</label>
        <p class="set-help">${escHtml(HELP[s.key] || '')}</p>
      </div>
      <div class="set-control">
        <span class="set-num"><input id="rt-${s.key}" data-key="${s.key}" type="number"
          ${s.minimum != null ? `min="${s.minimum}"` : ''} step="1" value="${escHtml(String(s.value))}" />${unit}</span>
      </div>
    </div>`;
  }

  function render(data) {
    backend = data.backend || 'json';
    const items = data.settings || [];
    $('rt-node-rows').innerHTML = items.filter(s => s.scope === 'node').map(rowHtml).join('');
    $('rt-cluster-rows').innerHTML = items.filter(s => s.scope === 'cluster').map(rowHtml).join('');
    const cs = window.clusterState || {};
    const self = (cs.nodes || []).find(n => n.is_self);
    $('rt-node-title').textContent = self ? `This node (${self.node_name})` : 'This node';

    const fromEnv = items.filter(s => s.source === 'env');
    const banner = $('rt-env-banner');
    banner.hidden = fromEnv.length === 0;
    if (fromEnv.length) {
      const store = backend === 'mariadb' ? 'the database' : 'llamaMan’s JSON storage';
      banner.innerHTML = `<i class="fa-solid fa-triangle-exclamation"></i>
        <div><strong>${fromEnv.length === 1 ? 'One setting comes' : `${fromEnv.length} settings come`} from environment variables</strong>
        (${fromEnv.map(s => `<code>${escHtml(s.env)}</code>`).join(', ')}).
        Environment configuration will be deprecated. Save this page to store these values in ${store};
        after that the variables are ignored and can be removed from your compose file.</div>`;
    }
  }

  async function load() {
    try {
      const res = await apiFetch('/api/runtime-settings');
      if (res && res.ok) render(await res.json());
    } catch (e) { /* keep what is shown */ }
  }

  async function save() {
    const btn = $('btn-save-runtime');
    const status = $('runtime-status');
    const body = {};
    document.querySelectorAll('#settings-tab-runtime input[data-key]').forEach(input => {
      body[input.dataset.key] = input.value;
    });
    btn.disabled = true;
    try {
      const res = await apiFetch('/api/runtime-settings', {
        method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
      });
      const data = await readApiResponse(res);
      if (!res.ok) { toast(data.error || 'Could not save', 'error'); return; }
      render(data);
      status.textContent = 'Saved';
      setTimeout(() => { status.textContent = ''; }, 2500);
      toast('Limits and timeouts saved', 'success');
    } catch (e) {
      toast('Error saving: ' + e.message, 'error');
    } finally {
      btn.disabled = false;
    }
  }

  $('btn-save-runtime').addEventListener('click', save);
  load();
})();
