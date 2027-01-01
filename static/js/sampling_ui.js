// Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

// -------------------------------------------------------------------------
// The launch form's Proxy-Side Sampling Overrides (#232): a toggle per field
// under the main one. Only the fields switched on replace the client's
// values (proxy_sampling_fields); a field switched off keeps its value but
// can't be edited, and with the main toggle off nothing here can.
// `get` is document.getElementById (or a stand-in in the tests).
// -------------------------------------------------------------------------

// In the order the form lists them; `id` is the input's id after
// f-proxy-sampling-, and the field's toggle is that id plus -on.
const SAMPLING_FIELDS = [
  { name: 'temperature', id: 'temperature', value: 0.8, label: 'temperature', min: 0, max: 2 },
  { name: 'top_k', id: 'top-k', value: 40, label: 'top k', int: true },
  { name: 'top_p', id: 'top-p', value: 0.95, label: 'top p' },
  { name: 'min_p', id: 'min-p', value: 0.05, label: 'min p', min: 0, max: 1 },
  { name: 'presence_penalty', id: 'presence-penalty', value: 0.0, label: 'presence penalty', min: -2, max: 2 },
  { name: 'frequency_penalty', id: 'frequency-penalty', value: 0.0, label: 'frequency penalty', min: -2, max: 2 },
  { name: 'repeat_penalty', id: 'repeat-penalty', value: 0.0, label: 'repeat penalty', min: 0, max: 2 },
];

// Switched on for a preset saved before the list: the five fields the
// overrides always forced then.
const SAMPLING_FIELDS_BEFORE_THE_LIST = ['temperature', 'top_k', 'top_p', 'presence_penalty', 'repeat_penalty'];

function samplingFieldsOf(p) {
  const list = p && p.proxy_sampling_fields;
  if (!Array.isArray(list)) return [...SAMPLING_FIELDS_BEFORE_THE_LIST];
  return SAMPLING_FIELDS.map(f => f.name).filter(n => list.includes(n));
}

function readProxySampling(get) {
  const body = {
    proxy_sampling_override_enabled: !!get('f-proxy-sampling-override-enabled')?.checked,
  };
  const on = [];
  for (const f of SAMPLING_FIELDS) {
    const raw = get(`f-proxy-sampling-${f.id}`)?.value;
    body[`proxy_sampling_${f.name}`] = f.int ? parseInt(raw, 10) : parseFloat(raw);
    if (get(`f-proxy-sampling-${f.id}-on`)?.checked) on.push(f.name);
  }
  body.proxy_sampling_fields = on;
  return body;
}

function syncProxySamplingFields(get) {
  const main = !!get('f-proxy-sampling-override-enabled')?.checked;
  for (const f of SAMPLING_FIELDS) {
    const toggle = get(`f-proxy-sampling-${f.id}-on`);
    const input = get(`f-proxy-sampling-${f.id}`);
    if (toggle) toggle.disabled = !main;
    if (input) input.disabled = !main || !toggle?.checked;
  }
}

function fillProxySampling(p, get) {
  const main = get('f-proxy-sampling-override-enabled');
  if (main) main.checked = !!p.proxy_sampling_override_enabled;
  const on = samplingFieldsOf(p);
  for (const f of SAMPLING_FIELDS) {
    const input = get(`f-proxy-sampling-${f.id}`);
    if (input) input.value = p[`proxy_sampling_${f.name}`] ?? f.value;
    const toggle = get(`f-proxy-sampling-${f.id}-on`);
    if (toggle) toggle.checked = on.includes(f.name);
  }
  syncProxySamplingFields(get);
}

// The server's range checks, with the form's messages (llama.cpp and Strata
// launch bodies alike). Throws with the user-facing message.
function validateProxySamplingBody(body) {
  for (const f of SAMPLING_FIELDS) {
    const v = body[`proxy_sampling_${f.name}`];
    if (f.int) {
      if (!Number.isInteger(v) || v < 0) throw new Error(`Proxy-side ${f.label} must be an integer >= 0`);
    } else if (f.name === 'top_p') {
      if (!Number.isFinite(v) || v <= 0 || v > 1) {
        throw new Error('Proxy-side top p must be greater than 0 and no more than 1');
      }
    } else if (!Number.isFinite(v) || v < f.min || v > f.max) {
      throw new Error(`Proxy-side ${f.label} must be between ${f.min} and ${f.max}`);
    }
  }
}

// A field's toggle locks or unlocks its input.
if (typeof document !== 'undefined') {
  document.addEventListener('change', (e) => {
    if (e.target?.classList?.contains('sampling-field-toggle')) {
      syncProxySamplingFields(id => document.getElementById(id));
    }
  });
}

if (typeof module !== 'undefined') {
  module.exports = {
    SAMPLING_FIELDS, samplingFieldsOf, readProxySampling, syncProxySamplingFields,
    fillProxySampling, validateProxySamplingBody,
  };
}
