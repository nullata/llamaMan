// Release notes modal (api/release_notes.py). Opens by itself once per user
// per version; the footer link reopens it without recording anything. The
// repo link row carries links that walk the release chains (newer left,
// previous right); browsing never marks seen.
(function () {
  const modal = document.getElementById('release-notes-modal');
  if (!modal) return;
  let autoShown = false;
  let requestSeq = 0; // only the newest fetch may touch the DOM

  async function load(forVersion) {
    const url = forVersion
      ? `/api/release-notes?for=${encodeURIComponent(forVersion)}`
      : '/api/release-notes';
    const res = await apiFetch(url);
    return (res && res.ok) ? res.json() : null;
  }

  function navButton(label, version) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'app-footer-link';
    btn.textContent = label;
    btn.addEventListener('click', () => showFor(version));
    return btn;
  }

  function renderNav(data) {
    const newerSlot = document.getElementById('release-notes-newer');
    const olderSlot = document.getElementById('release-notes-older');
    if (!newerSlot || !olderSlot) return;
    newerSlot.innerHTML = '';
    olderSlot.innerHTML = '';
    if (data.next) newerSlot.append(navButton(`Newer: v${data.next}`, data.next));
    if (data.prev) {
      olderSlot.append(navButton(`Previous: v${data.prev}`, data.prev));
    } else {
      // Oldest chain in the file: send people to the repo for more history.
      const more = document.createElement('a');
      more.className = 'app-footer-link';
      more.href = 'https://github.com/nullata/llamaman/releases';
      more.target = '_blank';
      more.rel = 'noopener noreferrer';
      more.textContent = 'Earlier on GitHub';
      olderSlot.append(more);
    }
  }

  function show(data) {
    document.getElementById('release-notes-title').textContent = `Release notes - v${data.version}`;
    const body = document.getElementById('release-notes-body');
    if (data.html) body.innerHTML = data.html;  // escaped server-side
    else body.textContent = 'No notes for this version.';
    renderNav(data);
    body.scrollTop = 0;
    modal.classList.add('open');
  }

  async function showFor(version) {
    const seq = ++requestSeq;
    const data = await load(version);
    if (seq !== requestSeq) return; // a newer click won the race
    if (data) show(data);
    else toast('Could not load the release notes', 'error');
  }

  async function close() {
    if (!modal.classList.contains('open')) return;
    modal.classList.remove('open');
    if (!autoShown) return;
    autoShown = false;
    await apiFetch('/api/release-notes/seen', { method: 'POST' });
  }

  document.getElementById('btn-release-notes').addEventListener('click', async () => {
    // Always reopens on the running version, even after browsing back.
    ++requestSeq;
    const data = await load();
    if (data) show(data);
    else toast('Could not load the release notes', 'error');
  });
  document.getElementById('btn-close-release-notes').addEventListener('click', close);
  modal.addEventListener('click', (e) => { if (e.target === modal) close(); });
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') close(); });

  load().then((data) => {
    if (data && data.unseen) {
      autoShown = true;
      show(data);
    }
  }).catch(() => { /* the footer link still works */ });
})();
