// Mount prefix of this workspace (/w/scratch), '' for the single app.
const ROOT = (document.body && document.body.dataset.root) || '';
// Compute controls for the study page: POST a job, then stream its log over SSE.
(function () {
  const section = document.querySelector('section.compute');
  if (!section) return;
  const base = section.dataset.base;
  const wrap = document.getElementById('joblog-wrap');
  const logEl = document.getElementById('joblog');
  const statusEl = document.getElementById('jobstatus');

  function setBusy(on) {
    section.querySelectorAll('button.run').forEach(b => (b.disabled = on));
  }

  function stream(id) {
    wrap.hidden = false;
    logEl.textContent = '';
    statusEl.textContent = 'starting…';
    statusEl.className = 'jobstatus running';
    const es = new EventSource(`${ROOT}/jobs/${id}/stream`);
    es.onmessage = (e) => {
      logEl.textContent += e.data + '\n';
      logEl.scrollTop = logEl.scrollHeight;
    };
    es.addEventListener('status', (e) => { statusEl.textContent = e.data; });
    es.addEventListener('end', (e) => {
      const [state] = e.data.split(':');
      statusEl.textContent = state;
      statusEl.className = 'jobstatus ' + state;
      es.close();
      setBusy(false);
      if (state === 'done') {
        // new results/figures — reload so Results and Figures pick them up.
        setTimeout(() => location.reload(), 1200);
      }
    });
    es.onerror = () => { statusEl.textContent += ' (stream lost)'; es.close(); setBusy(false); };
  }

  async function submit(url, form) {
    setBusy(true);
    try {
      const r = await fetch(url, { method: 'POST', body: form });
      if (!r.ok) {
        const t = await r.text();
        statusEl.className = 'jobstatus failed';
        wrap.hidden = false;
        statusEl.textContent = 'error: ' + (t || r.status);
        setBusy(false);
        return;
      }
      const { id } = await r.json();
      stream(id);
    } catch (err) {
      wrap.hidden = false;
      statusEl.textContent = 'error: ' + err;
      setBusy(false);
    }
  }

  // A job for this study is still queued or running (the page was left and
  // re-opened, or reloaded): re-attach to its log and keep the buttons disabled
  // until it ends, instead of showing an idle page over a live job.
  if (section.dataset.active) {
    setBusy(true);
    stream(section.dataset.active);
  }

  section.addEventListener('click', (e) => {
    const btn = e.target.closest('button.run');
    if (btn) {
      const action = btn.dataset.action;
      const form = new FormData();
      form.append('base', base);
      if (action === 'segment') {
        if (btn.dataset.resegment === 'true') form.append('resegment', 'true');
        submit(ROOT + '/jobs/segment', form);
      } else if (action === 'fit-mrsi') {
        section.querySelectorAll('input[name=ident]:checked').forEach(c => form.append('idents', c.value));
        submit(ROOT + '/jobs/fit', form);
      } else if (action === 'fit-svs') {
        form.append('svs', 'true');
        submit(ROOT + '/jobs/fit', form);
      }
      return;
    }
    const view = e.target.closest('a.jobview');
    if (view) { e.preventDefault(); stream(view.dataset.id); }
  });
})();
