// Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

// -------------------------------------------------------------------------
// Log Modal (instances): SSE live log stream + auto-scroll. Downloads show
// their progress, per part, on their row instead.
// -------------------------------------------------------------------------
let logModalInstanceId = null;
let logRefreshTimer = null;
let logFetchUrl = null;       // current URL used by the log modal
let logEventSource = null;    // SSE EventSource for live log streaming

function shouldAutoScroll() {
  const cb = document.getElementById('log-autoscroll');
  return cb ? cb.checked : false;
}

function startLogStream(streamUrl, fallbackUrl) {
  const out = document.getElementById('log-output');
  out.textContent = '';

  try {
    logEventSource = new EventSource(streamUrl);
    logEventSource.onmessage = (evt) => {
      try {
        const data = JSON.parse(evt.data);
        if (data.lines) {
          out.textContent += data.lines.join('');
          if (shouldAutoScroll()) out.parentElement.scrollTop = out.parentElement.scrollHeight;
        }
      } catch (e) { /* ignore parse errors */ }
    };
    logEventSource.onerror = () => {
      if (logEventSource) { logEventSource.close(); logEventSource = null; }
      logFetchUrl = fallbackUrl;
      fetchLogsPoll();
      logRefreshTimer = setInterval(fetchLogsPoll, 3000);
    };
  } catch (e) {
    logFetchUrl = fallbackUrl;
    fetchLogsPoll();
    logRefreshTimer = setInterval(fetchLogsPoll, 3000);
  }
}

async function fetchLogsPoll() {
  if (!logFetchUrl) return;
  try {
    const res = await apiFetch(logFetchUrl);
    const data = await res.json();
    const out = document.getElementById('log-output');
    if (data.lines) {
      out.textContent = data.lines.join('');
      if (shouldAutoScroll()) out.parentElement.scrollTop = out.parentElement.scrollHeight;
    } else {
      out.textContent = data.error || '(empty)';
    }
  } catch (e) {
    document.getElementById('log-output').textContent = 'Error fetching logs';
  }
}

// ---- modal open/close ----

function openLogModal(type, id, nodeId) {
  // For a peer node, route through the cluster proxy. nodeId is empty/self for
  // this node, so the base is '' and behaviour is unchanged on single-node.
  const proxyBase = (typeof clusterProxyBase === 'function') ? clusterProxyBase(nodeId) : '';

  const inst = instances[id];
  document.getElementById('log-modal-title').textContent =
    inst ? `Logs - ${inst.model_name} :${inst.port}` : 'Logs';

  const out = document.getElementById('log-output');
  out.textContent = 'Loading…';

  document.getElementById('log-modal').classList.add('open');
  logModalInstanceId = id;
  if (proxyBase) {
    // The cluster proxy buffers the whole response, so an SSE stream would never
    // flush. Poll the peer's log endpoint through the proxy instead.
    logFetchUrl = `${proxyBase}/api/instances/${id}/logs`;
    fetchLogsPoll();
    logRefreshTimer = setInterval(fetchLogsPoll, 3000);
  } else {
    startLogStream(`/api/instances/${id}/logs/stream`, `/api/instances/${id}/logs`);
  }
}

function closeLogs() {
  document.getElementById('log-modal').classList.remove('open');
  logModalInstanceId = null;
  logFetchUrl = null;
  if (logEventSource) { logEventSource.close(); logEventSource = null; }
  if (logRefreshTimer) { clearInterval(logRefreshTimer); logRefreshTimer = null; }
}

const closeLogsBtn = document.getElementById('btn-close-logs');
const logModalEl = document.getElementById('log-modal');
if (closeLogsBtn && logModalEl) {
  closeLogsBtn.addEventListener('click', closeLogs);
  logModalEl.addEventListener('click', (e) => {
    if (e.target === logModalEl) closeLogs();
  });
}
