// Release notes modal (api/release_notes.py). Opens by itself once per user
// per version; the footer link reopens it without recording anything.
(function () {
  const modal = document.getElementById('release-notes-modal');
  if (!modal) return;
  let autoShown = false;

  async function load() {
    const res = await apiFetch('/api/release-notes');
    return (res && res.ok) ? res.json() : null;
  }

  function show(data) {
    document.getElementById('release-notes-title').textContent = `Release notes - v${data.version}`;
    const body = document.getElementById('release-notes-body');
    if (data.html) body.innerHTML = data.html;  // escaped server-side
    else body.textContent = 'No notes for this version.';
    modal.classList.add('open');
  }

  async function close() {
    if (!modal.classList.contains('open')) return;
    modal.classList.remove('open');
    if (!autoShown) return;
    autoShown = false;
    await apiFetch('/api/release-notes/seen', { method: 'POST' });
  }

  document.getElementById('btn-release-notes').addEventListener('click', async () => {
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
