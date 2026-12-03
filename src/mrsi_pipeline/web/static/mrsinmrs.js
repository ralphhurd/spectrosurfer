// ROOT (the workspace mount prefix) comes from app.js, loaded first by base.html.
// MRSinMRS builder page: edit cells, pick columns / figures / extras, save, generate .docx.
(function () {
  const root = document.querySelector('section.mrsinmrs');
  if (!root) return;
  const base = root.dataset.base;
  const status = document.getElementById('mi-status');
  const methodsEl = document.getElementById('mi-methods');

  // columns: hide unticked ones on the page as they will be in the document
  function applyColumns() {
    root.querySelectorAll('input.mi-col').forEach(cb => {
      root.querySelectorAll('.mi-c' + cb.dataset.i).forEach(el => el.classList.toggle('mi-off', !cb.checked));
    });
  }
  root.querySelectorAll('input.mi-col').forEach(cb => cb.addEventListener('change', applyColumns));
  applyColumns();

  // mark edited cells as you type
  root.querySelectorAll('.mi-cell').forEach(el => {
    el.addEventListener('input', () => el.classList.toggle('mi-edited', el.innerText.trim() !== el.dataset.orig));
  });

  function payload() {
    const edits = {};
    root.querySelectorAll('.mi-cell').forEach(el => {
      const now = el.innerText.trim();
      if (now === el.dataset.orig) return;          // untouched
      (edits[el.dataset.key] = edits[el.dataset.key] || {})[el.dataset.item] = now;  // '' = revert
    });
    const site_items = [];
    root.querySelectorAll('.mi-site input:checked').forEach(cb => {
      site_items.push([cb.dataset.key, cb.dataset.item]);
      // a site-ticked cell sends its text even when unchanged in this visit
      const cell = root.querySelector(`.mi-cell[data-key="${cb.dataset.key}"][data-item="${cb.dataset.item}"]`);
      if (cell && cell.innerText.trim())
        (edits[cb.dataset.key] = edits[cb.dataset.key] || {})[cb.dataset.item] = cell.innerText.trim();
    });
    const figures = {};
    root.querySelectorAll('input.mi-fig:checked').forEach(cb => {
      const k = cb.dataset.key, i = cb.dataset.item;
      figures[k] = figures[k] || {};
      (figures[k][i] = figures[k][i] || []).push(cb.value);
    });
    const methodsNow = methodsEl ? methodsEl.innerText.trim() : '';
    return {
      edits, site_items,
      methods_text: methodsNow,
      methods_edited: !!methodsEl && methodsNow !== methodsEl.dataset.orig,
      selection: {
        columns: [...root.querySelectorAll('input.mi-col:checked')].map(cb => cb.value),
        figures,
        composition: [...root.querySelectorAll('input.mi-vox:checked')].map(cb => cb.value),
        svs_voxels: svsVoxels(),
        methods: document.getElementById('mi-methods-on').checked,
      },
    };
  }

  function svsVoxels() {
    const out = {};
    root.querySelectorAll('input.mi-svsv').forEach(cb => {
      out[cb.dataset.key] = out[cb.dataset.key] || [];
      if (cb.checked) out[cb.dataset.key].push(cb.value);
    });
    return out;
  }

  // a single-voxel column's voxels: tick freely, then "Apply" saves and recomputes its cells
  function pending(key) {
    const btn = root.querySelector(`button.mi-vapply[data-key="${key}"]`);
    if (btn) btn.hidden = false;
    say('voxel choice changed: Apply to recompute that column');
  }
  root.querySelectorAll('input.mi-svsv').forEach(cb => cb.addEventListener('change', () => pending(cb.dataset.key)));
  root.querySelectorAll('button.mi-vall, button.mi-vnone').forEach(b => b.addEventListener('click', () => {
    const on = b.classList.contains('mi-vall');
    root.querySelectorAll(`input.mi-svsv[data-key="${b.dataset.key}"]`).forEach(cb => (cb.checked = on));
    pending(b.dataset.key);
  }));
  root.querySelectorAll('button.mi-vapply').forEach(b => b.addEventListener('click', async () => {
    if (!root.querySelector(`input.mi-svsv[data-key="${b.dataset.key}"]:checked`)) {
      say('pick at least one voxel', 'err'); return;
    }
    say('updating the single-voxel column…');
    try { await post(`${ROOT}/study/${encodeURIComponent(base)}/mrsinmrs/save`); location.reload(); }
    catch (e) { say('error: ' + e.message, 'err'); }
  }));

  function say(text, cls) { status.textContent = text; status.className = 'hint ' + (cls || ''); }

  async function post(url) {
    const r = await fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json'},
                                body: JSON.stringify(payload())});
    if (!r.ok) throw new Error((await r.text()) || r.statusText);
    return r;
  }

  document.getElementById('mi-save').addEventListener('click', async () => {
    say('saving…');
    try { await post(`${ROOT}/study/${encodeURIComponent(base)}/mrsinmrs/save`); say('saved', 'ok'); location.reload(); }
    catch (e) { say('error: ' + e.message, 'err'); }
  });

  document.getElementById('mi-generate').addEventListener('click', async () => {
    say('building the document…');
    try {
      const r = await post(`${ROOT}/study/${encodeURIComponent(base)}/mrsinmrs.docx`);
      const blob = await r.blob();
      const m = /filename="?([^";]+)"?/.exec(r.headers.get('Content-Disposition') || '');
      const name = m ? m[1] : `${base}_MRSinMRS.docx`;
      const a = Object.assign(document.createElement('a'), {href: URL.createObjectURL(blob), download: name});
      document.body.appendChild(a); a.click(); a.remove();
      say(`saved ${name} (also in the output folder)`, 'ok');
    } catch (e) { say('error: ' + e.message, 'err'); }
  });
})();
