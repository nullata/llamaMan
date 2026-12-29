// Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

// -------------------------------------------------------------------------
// whisper.cpp's own launch-form code (core/engines/whisper.py on the server):
// its Language, Threads and CPU-only fields, the body it sends and the image
// it runs. It plugs into the shared form code (static/js/engines.js) through
// registerEngineUi at the bottom. The helpers at the top are plain functions,
// run under Node in tests/test_whisper_ui.py.
// -------------------------------------------------------------------------

// The Language dropdown: auto-detect, then whisper's languages by name (the
// browser's English names; a code it doesn't know is shown as it is).
function whisperLanguageChoices(codes) {
  let names = null;
  try { names = new Intl.DisplayNames(['en'], { type: 'language', fallback: 'none' }); } catch (e) { /* no Intl names */ }
  const label = code => {
    let name;
    try { name = names ? names.of(code) : undefined; } catch (e) { name = undefined; }
    return name && name.toLowerCase() !== code ? `${name} (${code})` : code;
  };
  const rows = (codes || []).map(code => ({ value: code, label: label(code) }));
  rows.sort((a, b) => a.label.localeCompare(b.label, 'en', { sensitivity: 'base' }));
  return [{ value: 'auto', label: 'Auto-detect' }, ...rows];
}

// The image a launch runs when none is picked: the node's GPU image, or the
// CPU image with CPU only ticked (WhisperEngine.image on the server).
function whisperDefaultImage(info, desc, cpuOnly) {
  if (!info) return '';
  return (cpuOnly && desc && desc.cpu_image) || info.image || '';
}

// The launch / preset body from the form's values: only what whisper.cpp
// reads. An image left on the automatic one is not sent, so the node picks
// its own (CUDA, Vulkan, CPU) wherever the preset runs.
function whisperLaunchBody(f, autoImage) {
  const threadsRaw = String(f.whisper_threads ?? '').trim();
  const threads = threadsRaw ? Number(threadsRaw) : 0;
  if (!Number.isInteger(threads) || threads < 0) {
    throw new Error("Threads must be a whole number (blank: half the node's cores)");
  }
  const body = {
    engine: 'whisper',
    gpu_devices: String(f.gpu_devices || '').trim(),
    idle_timeout_min: parseInt(f.idle_timeout_min, 10) || 0,
    // One request at a time: the rest queue in llamaMan.
    max_concurrent: 1,
    max_queue_depth: parseInt(f.max_queue_depth, 10) || 200,
    share_queue: !!f.share_queue,
    share_queue_group: String(f.share_queue_group || '').trim(),
    share_queue_fallback: !!f.share_queue_fallback,
    auto_restart_on_crash: !!f.auto_restart_on_crash,
    exclude_from_max_models: !!f.exclude_from_max_models,
    whisper_cpu_only: !!f.whisper_cpu_only,
    whisper_threads: threads,
    whisper_language: f.whisper_language || 'auto',
  };
  const memoryLimit = String(f.memory_limit || '').trim();
  if (memoryLimit) body.memory_limit = memoryLimit;
  if (f.image && f.image !== autoImage) body.image = f.image;
  return body;
}

if (typeof module !== 'undefined') {
  module.exports = { whisperLanguageChoices, whisperDefaultImage, whisperLaunchBody };
}

// ---- in the page ----

if (typeof document !== 'undefined' && typeof registerEngineUi === 'function') {
  const $ = id => document.getElementById(id);
  const whisperDesc = () => engineDesc(knownEngines, 'whisper');
  const cpuOnly = () => !!$('f-whisper-cpu-only')?.checked;

  const fillLanguages = () => {
    const sel = $('f-whisper-language');
    if (!sel || sel.options.length) return;
    sel.innerHTML = whisperLanguageChoices((whisperDesc() || {}).languages)
      .map(c => `<option value="${escHtml(c.value)}">${escHtml(c.label)}</option>`).join('');
    sel.value = sel.dataset.want || 'auto';
  };
  fillLanguages();

  const readWhisperLaunchForm = () => {
    const image = $('f-image');
    return whisperLaunchBody({
      gpu_devices: $('f-gpu-devices')?.value,
      memory_limit: $('f-memory-limit')?.value,
      idle_timeout_min: $('f-idle-timeout')?.value,
      max_queue_depth: $('f-max-queue-depth')?.value,
      share_queue: $('f-share-queue')?.checked,
      share_queue_group: $('f-share-queue-group')?.value,
      share_queue_fallback: $('f-share-queue-fallback')?.checked,
      auto_restart_on_crash: $('f-auto-restart')?.checked,
      exclude_from_max_models: $('f-exclude-max-models')?.checked,
      whisper_cpu_only: cpuOnly(),
      whisper_threads: $('f-whisper-threads')?.value,
      whisper_language: $('f-whisper-language')?.value,
      image: image?.value,
    }, image?.dataset.autoImage || '');
  };

  // Every engine's applyPreset runs on every preset: values it lacks reset.
  const applyWhisperPreset = (p) => {
    const lang = $('f-whisper-language');
    if (lang) {
      const want = String(p.whisper_language || 'auto').toLowerCase();
      lang.dataset.want = want;
      lang.value = [...lang.options].some(o => o.value === want) ? want : 'auto';
    }
    const threads = $('f-whisper-threads');
    if (threads) threads.value = p.whisper_threads ? p.whisper_threads : '';
    const cpu = $('f-whisper-cpu-only');
    if (cpu) cpu.checked = !!p.whisper_cpu_only;
  };

  // CPU only: GPU Devices has nothing to do, and an image left on the
  // automatic one follows to the CPU image (and back).
  $('f-whisper-cpu-only')?.addEventListener('change', () => {
    if (typeof updateGpuSettingsState === 'function') updateGpuSettingsState();
    if (typeof populateLaunchImageSelect === 'function') populateLaunchImageSelect();
  });

  registerEngineUi('whisper', {
    onSelect: fillLanguages,
    applyPreset: applyWhisperPreset,
    readLaunchForm: readWhisperLaunchForm,
    defaultImage: info => whisperDefaultImage(info, whisperDesc(), cpuOnly()),
    onGpuState() {
      if (currentLaunchEngine() !== 'whisper' || !cpuOnly()) return;
      const input = $('f-gpu-devices');
      if (input) input.disabled = true;
      input?.closest('.form-group')?.classList.add('gpu-field-disabled');
    },
    gpuHint(visibleCount) {
      if (cpuOnly()) return 'CPU only: runs the CPU image; GPU Devices is not used.';
      return visibleCount === 0 ? 'No GPU on the target node: whisper.cpp runs on the CPU.' : '';
    },
  });
}
