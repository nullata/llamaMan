// Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

// -------------------------------------------------------------------------
// Models page (#/models): the library as a searchable list with a details
// drawer, plus the Downloads section (rendered by downloads.js).
//
// Models are listed for one node at a time - the launch target node, which
// the page's node picker mirrors - so the existing actions in models.js and
// archive.js (favorite, pair, archive, delete) apply unchanged. Copies that
// only exist on other nodes are listed below, read-only.
// -------------------------------------------------------------------------

(function () {
  const $ = (id) => document.getElementById(id);
  if (!$('view-models')) return;

  let kind = 'all';       // all | favorites | vision | archived
  let search = '';
  let openKey = null;     // path of the model in the drawer ('ghost:' prefix for other-node copies)
  let sortKey = '';       // '' = favorites first, then name | name | engine | quant | capability | size
  let sortDir = 1;

  const esc = (s) => escHtml(String(s == null ? '' : s));
  const isVisible = () => !$('view-models').hidden;
  const sizeOf = (m) => m.size_display || '';
  const displayName = (m) => (typeof getModelPrettyName === 'function' && getModelPrettyName(m.path)) || m.name;

  function matches(m) {
    if (kind === 'favorites' && !isModelFavorited(m.path)) return false;
    if (kind === 'vision' && !(m.is_mmproj || (m.mmproj_paths || []).length)) return false;
    if (kind === 'archived' ? !m.archived : (kind !== 'all' && m.archived)) return false;
    const q = search.trim().toLowerCase();
    if (!q) return true;
    const hay = `${m.name} ${displayName(m)} ${m.path} ${m.quant || ''} ${m.repo_id || ''}`.toLowerCase();
    return q.split(/\s+/).every(w => hay.includes(w));
  }

  // ---- node picker (mirrors the launch form's Target node) ----
  function syncNodePicker() {
    const row = $('lib-node-row');
    const sel = $('lib-node');
    const target = $('f-node');
    const active = (typeof isClusterActive === 'function') && isClusterActive() && target && target.options.length;
    row.hidden = !active;
    if (!active) return;
    const opts = [...target.options].map(o => `<option value="${esc(o.value)}">${esc(o.textContent)}</option>`).join('');
    if (sel.dataset.opts !== opts) { sel.innerHTML = opts; sel.dataset.opts = opts; }
    sel.value = target.value;
  }

  // ---- list ----
  function tags(m) {
    const t = [];
    if (m.quant) t.push(`<span class="lib-tag is-quant">${esc(m.quant)}</span>`);
    if (m.type && m.type !== 'gguf') t.push(`<span class="lib-tag">${esc(m.type.toUpperCase())}</span>`);
    if (m.is_mmproj) {
      const paired = (m.paired_models || []).length;
      t.push(`<span class="lib-tag is-vision" title="${paired ? `Paired with ${paired} model${paired === 1 ? '' : 's'}` : 'Not paired with a model'}"><i class="fa-solid fa-eye"></i> projector${paired ? '' : ' · unpaired'}</span>`);
    } else if ((m.mmproj_paths || []).length) {
      t.push('<span class="lib-tag is-vision" title="Has a paired vision projector"><i class="fa-solid fa-eye"></i> vision</span>');
    }
    if (m.is_ple) t.push('<span class="lib-tag" title="Extra shard of a model, not a model of its own: launch the model with --ple and this file\'s path">PLE table</span>');
    if (m.engine_models && m.engine_models.strata) t.push('<span class="lib-tag is-strata">Strata</span>');
    if (m.archived) t.push('<span class="lib-tag"><i class="fa-solid fa-box-archive"></i> archived</span>');
    return t.join('');
  }

  // ---- columns ----
  function engines(m) {
    if (m.engine_only) return [m.engine_only];
    if (m.type !== 'gguf') return [];
    return ['llamacpp', ...(m.engine_models && m.engine_models.strata ? ['strata'] : [])];
  }
  const ENGINE_LABEL = { llamacpp: 'llama.cpp', strata: 'Strata' };

  function capability(m) {
    if (m.is_mmproj) return (m.paired_models || []).length ? 'projector' : 'projector-unpaired';
    if ((m.mmproj_paths || []).length) return 'vision';
    if (m.is_ple) return 'ple';
    return m.type === 'gguf' || m.engine_only ? 'text' : '';
  }

  function capabilityHtml(m) {
    const c = capability(m);
    if (c === 'vision') return '<span class="lib-cap is-vision" title="Has a paired vision projector"><i class="fa-solid fa-eye"></i> Vision</span>';
    if (c === 'projector') {
      const n = (m.paired_models || []).length;
      return `<span class="lib-cap is-projector" title="Vision projector, paired with ${n} model${n === 1 ? '' : 's'}"><i class="fa-solid fa-diagram-project"></i> Projector</span>`;
    }
    if (c === 'projector-unpaired') return '<span class="lib-cap is-unpaired" title="Vision projector not paired with any model"><i class="fa-solid fa-diagram-project"></i> Projector <small>unpaired</small></span>';
    if (c === 'ple') return '<span class="lib-cap" title="Per-layer embedding table, loaded with --ple"><i class="fa-solid fa-table"></i> PLE table</span>';
    if (c === 'text') return '<span class="lib-cap"><i class="fa-solid fa-align-left"></i> Text</span>';
    return '<span class="lib-dash">-</span>';
  }

  function engineHtml(m) {
    const list = engines(m);
    return list.length
      ? list.map(e => `<span class="badge badge-engine badge-engine-${e}">${ENGINE_LABEL[e] || esc(e)}</span>`).join('')
      : '<span class="lib-dash">-</span>';
  }

  const CAP_RANK = { text: 0, vision: 1, projector: 2, 'projector-unpaired': 3, ple: 4 };
  const SORTERS = {
    name: (a, b) => displayName(a).localeCompare(displayName(b)),
    engine: (a, b) => engines(a).join(',').localeCompare(engines(b).join(',')),
    quant: (a, b) => (a.quant || '~').localeCompare(b.quant || '~'),
    capability: (a, b) => (CAP_RANK[capability(a)] ?? 9) - (CAP_RANK[capability(b)] ?? 9),
    size: (a, b) => (a.size_bytes || 0) - (b.size_bytes || 0),
  };

  function headerHtml() {
    const col = (key, label, cls = '') => {
      const on = sortKey === key;
      const icon = on ? (sortDir > 0 ? 'fa-arrow-up' : 'fa-arrow-down') : 'fa-sort';
      return `<button type="button" class="lib-th${on ? ' is-sorted' : ''} ${cls}" data-sort="${key}" title="Sort by ${label.toLowerCase()}">${label} <i class="fa-solid ${icon}"></i></button>`;
    };
    return `<div class="lib-head" role="row">
      <span></span>
      ${col('name', 'Model', 'is-left')}
      ${col('engine', 'Engine', 'lib-col-engine')}
      ${col('quant', 'Quant')}
      ${col('capability', 'Capability', 'lib-col-cap')}
      ${col('size', 'Size', 'is-right')}
    </div>`;
  }

  function rowHtml(m, ghost) {
    const key = ghost ? `ghost:${m.path}` : m.path;
    const fav = !ghost && isModelFavorited(m.path);
    const pretty = displayName(m);
    const sub = ghost ? `on ${esc((m._onNodes || []).join(', '))}` : esc(m.repo_id || m.path);
    const archived = (m.archived ? ' <span class="lib-tag"><i class="fa-solid fa-box-archive"></i> archived</span>' : '')
      + (m._parts ? ` <span class="lib-tag" title="${esc(m._parts.map(p => p.split('/').pop()).join('\n'))}">${m._parts.length} parts${m._incomplete ? (m.ple_path ? ' · + PLE table' : ' · incomplete') : ''}</span>` : '');
    return `<button type="button" class="log-row lib-row${key === openKey ? ' is-open' : ''}${ghost ? ' is-ghost' : ''}${m.archived ? ' is-archived' : ''}${m.is_mmproj && !sortKey && (m.paired_models || []).length ? ' is-child' : ''}" data-key="${esc(key)}">
      <span class="lib-row-star${fav ? ' is-on' : ''}">${ghost ? '<i class="fa-solid fa-server"></i>' : `<i class="fa-${fav ? 'solid' : 'regular'} fa-star"></i>`}</span>
      <span class="log-row-main">
        <span class="log-row-title">${esc(pretty)}${pretty !== m.name ? ` <span class="lib-row-file">${esc(m.name)}</span>` : ''}${archived}</span>
        <span class="log-row-model">${sub}</span>
      </span>
      <span class="lib-cell lib-col-engine">${engineHtml(m)}</span>
      <span class="lib-cell">${m.quant ? `<span class="lib-quant">${esc(m.quant)}</span>` : '<span class="lib-dash">-</span>'}</span>
      <span class="lib-cell lib-col-cap">${capabilityHtml(m)}</span>
      <span class="lib-cell is-right lib-size">${esc(sizeOf(m)) || '<span class="lib-dash">-</span>'}</span>
    </button>`;
  }

  function renderLibrary() {
    if (!$('lib-list')) return;
    syncNodePicker();
    const sets = (typeof _modelSets === 'function') ? _modelSets() : { present: allModels || [], ghost: [] };
    const present = sets.present || [];
    const ghost = sets.ghost || [];
    $('lib-kind-archived').hidden = !present.some(m => m.archived);
    if (kind === 'archived' && !present.some(m => m.archived)) kind = 'all';
    $('lib-kind').querySelectorAll('button').forEach(b => b.classList.toggle('is-active', b.dataset.kind === kind));

    const list = present.filter(matches);
    const ghosts = (kind === 'all' || kind === 'vision') ? ghost.filter(matches) : [];
    let ordered;
    if (sortKey) {
      // A chosen column: archived still sink, everything else by that column.
      const by = SORTERS[sortKey];
      list.sort((a, b) => (a.archived ? 1 : 0) - (b.archived ? 1 : 0)
        || sortDir * by(a, b) || SORTERS.name(a, b));
      ghosts.sort((a, b) => sortDir * by(a, b) || SORTERS.name(a, b));
      ordered = list;
    } else {
      list.sort((a, b) => (a.archived ? 1 : 0) - (b.archived ? 1 : 0)
        || (isModelFavorited(a.path) ? 0 : 1) - (isModelFavorited(b.path) ? 0 : 1)
        || SORTERS.name(a, b));
      ghosts.sort(SORTERS.name);
      // Projectors sit under the model they serve.
      ordered = (typeof groupProjectors === 'function') ? groupProjectors(list) : list;
    }

    const filtering = !!(search.trim() || kind !== 'all');
    $('lib-meta').textContent = filtering ? `${list.length} of ${present.length}` : `${present.length}`;

    if (!ordered.length && !ghosts.length) {
      $('lib-list').innerHTML = `<div class="log-empty"><i class="fa-solid ${filtering ? 'fa-filter' : 'fa-cube'}"></i><span>${
        filtering ? 'No models match.' : 'No models yet. Download one to get started.'}</span></div>`;
      return;
    }
    $('lib-list').innerHTML = headerHtml() + ordered.map(m => rowHtml(m, false)).join('')
      + (ghosts.length ? `<div class="lib-group">On other nodes</div>${ghosts.map(m => rowHtml(m, true)).join('')}` : '');
    if (openKey) refreshDrawer();
  }
  window.renderLibrary = renderLibrary;

  // ---- drawer ----
  function findModel(key) {
    const sets = (typeof _modelSets === 'function') ? _modelSets() : { present: allModels || [], ghost: [] };
    if (key.startsWith('ghost:')) {
      const m = (sets.ghost || []).find(x => x.path === key.slice(6));
      return m ? { m, ghost: true } : null;
    }
    const m = (sets.present || []).find(x => x.path === key);
    return m ? { m, ghost: false } : null;
  }

  function setDrawerOpen(open) {
    const d = $('lib-drawer');
    d.classList.toggle('is-open', open);
    d.setAttribute('aria-hidden', open ? 'false' : 'true');
    $('view-models').classList.toggle('has-drawer', open);
    if (!open) openKey = null;
    document.querySelectorAll('#lib-list .lib-row').forEach(r => r.classList.toggle('is-open', r.dataset.key === openKey));
  }

  function kv(label, value) {
    return value == null || value === '' ? '' : `<div class="lib-kv"><span>${esc(label)}</span><span>${value}</span></div>`;
  }

  function presetSummary(path) {
    const p = (typeof allPresets === 'object' && allPresets[path]) || null;
    const keys = p ? Object.keys(p).filter(k => !['favorite', 'note', 'pretty_name', 'mmproj_pair'].includes(k)) : [];
    if (!keys.length) return '<div class="lib-muted">No saved preset - the launcher starts from defaults.</div>';
    const yes = (v) => (v ? 'on' : 'off');
    return [
      kv('Engine', p.engine ? esc(p.engine === 'llamacpp' ? 'llama.cpp' : p.engine) : ''),
      kv('Context', p.ctx_size ? esc(Number(p.ctx_size).toLocaleString()) : ''),
      kv('GPU layers', p.n_gpu_layers != null ? esc(p.n_gpu_layers) : ''),
      kv('Parallel slots', p.parallel ? esc(p.parallel) : ''),
      kv('KV unified', p.kv_unified && p.kv_unified !== 'auto' ? esc(p.kv_unified) : ''),
      kv('Flash attention', p.flash_attn ? esc(p.flash_attn) : ''),
      kv('Image input', p.mmproj_enabled != null ? yes(p.mmproj_enabled) : ''),
      kv('Port', p.port ? esc(p.port) : ''),
    ].join('') || '<div class="lib-muted">Saved preset with default settings.</div>';
  }

  async function loadDetails(m, ghost) {
    const box = $('lib-details');
    if (!box || ghost || m.type !== 'gguf' || m.archived) {
      if (box) box.innerHTML = '<div class="lib-muted">Available for GGUF files on this node.</div>';
      return;
    }
    try {
      const res = await _nf(_launchNode(), `/api/model-layers?path=${encodeURIComponent(m.path)}`);
      if (!res || !res.ok || openKey !== m.path) return;
      const d = await res.json();
      box.innerHTML = [
        kv('Architecture', d.architecture ? esc(d.architecture) : ''),
        kv('Layers', d.block_count != null ? esc(d.block_count) : ''),
        kv('Trained context', d.context_length ? esc(Number(d.context_length).toLocaleString()) : ''),
        kv('Embedding size', d.embedding_length ? esc(Number(d.embedding_length).toLocaleString()) : ''),
        kv('Attention heads', d.head_count ? esc(`${d.head_count}${d.head_count_kv && d.head_count_kv !== d.head_count ? ` (${d.head_count_kv} KV)` : ''}`) : ''),
        kv('Loops', d.loop_count ? esc(d.loop_count) : ''),
      ].join('') || '<div class="lib-muted">No architecture metadata in this file.</div>';
    } catch (e) {
      box.innerHTML = '<div class="lib-muted">Could not read this file.</div>';
    }
  }

  function refreshDrawer() {
    const found = findModel(openKey || '');
    if (!found) { setDrawerOpen(false); return; }
    const { m, ghost } = found;
    // The star and title can change from elsewhere; the body is redrawn only on open.
    const fav = !ghost && isModelFavorited(m.path);
    $('lib-drawer-star').hidden = ghost;
    $('lib-drawer-star').classList.toggle('is-active', fav);
    $('lib-drawer-star').innerHTML = `<i class="fa-${fav ? 'solid' : 'regular'} fa-star"></i>`;
    $('lib-drawer-title').textContent = displayName(m);
  }

  function openModel(key) {
    const found = findModel(key);
    if (!found) return;
    const { m, ghost } = found;
    openKey = key;
    setDrawerOpen(true);
    refreshDrawer();
    $('lib-drawer-sub').textContent = m.path;

    const repo = m.repo_id
      ? `<a href="https://huggingface.co/${encodeURI(m.repo_id)}" target="_blank" rel="noopener">${esc(m.repo_id)} <i class="fa-solid fa-arrow-up-right-from-square"></i></a>`
      : '<span class="lib-muted">Unknown - not downloaded through llamaMan</span>';
    const note = typeof getModelNote === 'function' ? getModelNote(m.path) : '';
    let vision = '';
    if (m.is_mmproj && !ghost) {
      const sets = _modelSets();
      vision = `<section class="lib-sec"><h4>Pairing</h4>
        <p class="lib-muted">Which model this projector gives image input to.</p>
        <div class="lib-pair">${mmprojPairHtml(m, sets.present || [])}</div></section>`;
    } else if (m.is_ple && !ghost) {
      const users = m.paired_models || [];
      vision = `<section class="lib-sec"><h4>PLE table</h4>
        <p class="lib-muted">An extra shard of a model, not a model of its own. ${users.length
          ? 'Filled into the PLE Table field (passed with --ple) for the models from the same repository that are missing a part:'
          : 'No model from the same repository needs it. To use it with another model, put this in its Extra Args:'}</p>
        ${users.length
          ? users.map(p => `<div class="lib-mono">${esc(p.split('/').pop())}</div>`).join('')
          : `<div class="lib-mono">--ple ${esc(m.path)}</div>`}</section>`;
    } else if ((m.mmproj_paths || []).length) {
      vision = `<section class="lib-sec"><h4>Vision projectors</h4>${m.mmproj_paths.map(p =>
        `<div class="lib-kv"><span><i class="fa-solid fa-eye"></i></span><span class="lib-mono">${esc(p.split('/').pop())}</span></div>`).join('')}</section>`;
    }

    // A split model whose missing part is a shared PLE table (core/ple_pairing.py).
    const pleSec = m.ple_path && !ghost
      ? `<section class="lib-sec"><h4>PLE table</h4>
        <p class="lib-muted">The repository keeps ${esc((m.missing_parts || []).join(', '))} as a shared table. The launch form fills this one into its PLE Table field, passed with --ple:</p>
        <div class="lib-mono">${esc(m.ple_path.split('/').pop())}</div></section>`
      : '';

    $('lib-drawer-body').innerHTML = `
      <div class="lib-tags-row">${tags(m)}<span class="lib-tag">${esc(sizeOf(m))}</span></div>
      ${ghost ? `<div class="lib-ghost-note"><i class="fa-solid fa-server"></i> This model is on ${esc((m._onNodes || []).join(', '))}, not on the node shown here.</div>` : ''}
      <section class="lib-sec"><h4>Source</h4>${kv('Repository', repo)}${m._parts
        ? kv(`Files (${m._parts.length}${m._incomplete ? ` of ${m._partsTotal}, incomplete` : ''})`, m._parts.map(p => `<span class="lib-mono">${esc(p.split('/').pop())}</span>`).join('<br>'))
        : kv('File', `<span class="lib-mono">${esc(m.name)}</span>`)}</section>
      ${note ? `<section class="lib-sec"><h4>Note</h4><p>${esc(note)}</p></section>` : ''}
      ${vision}
      ${pleSec}
      <section class="lib-sec"><h4>Saved preset</h4>${ghost ? '<div class="lib-muted">Shown on the node that has it.</div>' : presetSummary(m.path)}</section>
      <section class="lib-sec"><h4>File details</h4><div id="lib-details"><div class="lib-muted">Reading…</div></div></section>`;
    if (m.is_mmproj && !ghost) {
      const sel = $('lib-drawer-body').querySelector('.mmproj-pair select');
      if (sel) sel.addEventListener('change', (e) => saveMmprojPair(m.path, e.target.value));
    }
    loadDetails(m, ghost);

    // Footer actions
    let foot;
    if (ghost) {
      const nodeName = (m._onNodes || [])[0];
      const node = ((window.clusterState || {}).nodes || []).find(n => n.node_name === nodeName);
      const switchBtn = node
        ? `<button type="button" class="btn btn-primary" data-lib-act="switch" data-node="${esc(node.node_id)}"><i class="fa-solid fa-server"></i> Show ${esc(nodeName)}'s models</button>`
        : '';
      // Same one-click pull as the launcher's ghost rows (models.js): copies the
      // file onto the node picked in the picker. Needs no remote node entry.
      const targetName = (typeof nodeNameById === 'function' && nodeNameById(_launchNode())) || 'this node';
      const dlBtn = `<button type="button" class="btn btn-secondary" data-lib-act="ghost-download" title="Download to ${esc(targetName)}"><i class="fa-solid fa-download"></i> Download to ${esc(targetName)}</button>`;
      foot = switchBtn + dlBtn;
    } else if (m.archived) {
      foot = `<button type="button" class="btn btn-primary" data-lib-act="restore"><i class="fa-solid fa-box-open"></i> Restore to the models volume</button>
        <span class="lib-foot-spacer"></span>`;
    } else {
      const arch = typeof archiveStateFor === 'function' ? archiveStateFor(_archiveNode()) : {};
      const canArchive = arch.enabled && !m.engine;
      const archiveOff = canArchive && !arch.available;
      foot = `<button type="button" class="btn btn-primary" data-lib-act="launch"><i class="fa-solid fa-rocket"></i> Open in launcher</button>
        <span class="lib-foot-spacer"></span>
        ${canArchive ? `<button type="button" class="btn btn-secondary" data-lib-act="archive"${archiveOff ? ` disabled title="${esc(arch.reason || 'Archive unavailable')}"` : ''}><i class="fa-solid fa-box-archive"></i> Archive</button>` : ''}
        <button type="button" class="btn btn-danger" data-lib-act="delete"><i class="fa-solid fa-trash"></i> Delete</button>`;
    }
    $('lib-drawer-foot').innerHTML = foot;
    $('lib-drawer-body').scrollTop = 0;
  }

  // A multipart model: delete every part, after one confirmation.
  async function deleteParts(m) {
    const names = m._parts.map(p => p.split('/').pop());
    const ok = await showConfirm('Delete Model',
      `Delete "${m.name}" (${m.size_display}, ${names.length} parts) from disk?\n\n${names.join('\n')}\n\nThis cannot be undone.`);
    if (!ok) return;
    let failed = '';
    for (const path of m._parts) {
      try {
        const res = await _nf(_launchNode(), '/api/models/delete', {
          method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ path }),
        });
        if (!res.ok) { failed = (await res.json().catch(() => ({}))).error || `HTTP ${res.status}`; break; }
      } catch (e) { failed = e.message; break; }
    }
    toast(failed ? `Cannot delete: ${failed}` : 'Model deleted', failed ? 'error' : 'info');
    if (selectedModelPath && m._parts.includes(selectedModelPath)) selectedModelPath = null;
    if (typeof loadModels === 'function') await loadModels();
  }

  // ---- wiring ----
  $('lib-list').addEventListener('click', (e) => {
    const th = e.target.closest('.lib-th');
    if (th) {
      // Click: sort by this column; again: reverse; a third time: back to the default.
      if (sortKey !== th.dataset.sort) { sortKey = th.dataset.sort; sortDir = th.dataset.sort === 'size' ? -1 : 1; }
      else if ((sortDir > 0) === (th.dataset.sort !== 'size')) sortDir = -sortDir;
      else sortKey = '';
      renderLibrary();
      return;
    }
    const row = e.target.closest('.lib-row');
    if (!row) return;
    if (row.dataset.key === openKey) setDrawerOpen(false);
    else openModel(row.dataset.key);
  });
  $('lib-search').addEventListener('input', (e) => { search = e.target.value; renderLibrary(); });
  $('lib-search').addEventListener('keydown', (e) => {
    if (e.key === 'Escape') { e.target.value = ''; search = ''; renderLibrary(); e.target.blur(); e.stopPropagation(); }
  });
  $('lib-kind').addEventListener('click', (e) => {
    const b = e.target.closest('button[data-kind]');
    if (!b) return;
    kind = b.dataset.kind;
    renderLibrary();
  });
  $('lib-node').addEventListener('change', async (e) => {
    const target = $('f-node');
    if (!target) return;
    target.value = e.target.value;
    setDrawerOpen(false);
    if (typeof onLaunchNodeChanged === 'function') await onLaunchNodeChanged();
    if (typeof loadModels === 'function') await loadModels();
  });
  $('lib-rescan').addEventListener('click', () => { if (typeof rescanModels === 'function') rescanModels($('lib-rescan')); });
  $('lib-drawer-close').addEventListener('click', () => setDrawerOpen(false));
  $('lib-drawer-star').addEventListener('click', async () => {
    const found = findModel(openKey || '');
    if (!found || found.ghost) return;
    await toggleFavorite(found.m.path);
    renderLibrary();
    if (typeof renderModels === 'function') renderModels();
  });
  $('lib-drawer-foot').addEventListener('click', async (e) => {
    const b = e.target.closest('[data-lib-act]');
    if (!b) return;
    const found = findModel(openKey || '');
    if (!found) return;
    const { m } = found;
    const act = b.dataset.libAct;
    if (act === 'launch') { setDrawerOpen(false); openInstanceConfig(m.path, _launchNode()); }
    else if (act === 'archive') archiveModel(m);
    else if (act === 'restore') restoreModel(m);
    else if (act === 'delete') {
      if (m._parts) await deleteParts(m); else await deleteModel(m);
      if (!findModel(m.path)) setDrawerOpen(false);
    }
    else if (act === 'switch') { $('lib-node').value = b.dataset.node; $('lib-node').dispatchEvent(new Event('change')); }
    else if (act === 'ghost-download') ghostDownload(m);
  });
  document.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape' || !isVisible() || !openKey) return;
    if (document.querySelector('.modal-overlay.open') || (typeof isLauncherOpen === 'function' && isLauncherOpen())) return;
    setDrawerOpen(false);
  });
  window.addEventListener('hashchange', () => { if (!/^#\/models\b/.test(location.hash)) setDrawerOpen(false); });

  renderLibrary();
})();
