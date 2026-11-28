/* GGT-AES dashboard — vanilla JS, no build step. All data comes from the FastAPI JSON API. */
(() => {
  'use strict';

  // ------------------------------------------------------------------ helpers
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => [...el.querySelectorAll(s)];
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const num = (x) => (x === null || x === undefined || Number.isNaN(Number(x)) ? null : Number(x));
  const fmt = (x, d = 4) => (num(x) === null ? '—' : Number(x).toFixed(d));
  const sfmt = (x, d = 4) => (num(x) === null ? '—' : (Number(x) >= 0 ? '+' : '') + Number(x).toFixed(d));
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

  async function api(url, opts) {
    const r = await fetch(url, opts);
    if (!r.ok) {
      let msg = r.statusText;
      try { msg = (await r.json()).detail || msg; } catch (_) { /* ignore */ }
      throw new Error(msg);
    }
    return r.json();
  }

  function toast(msg, ms = 3200) {
    const t = $('#toast');
    t.textContent = msg; t.hidden = false;
    clearTimeout(toast._t); toast._t = setTimeout(() => { t.hidden = true; }, ms);
  }

  function md(text) {  // tiny, safe subset: **bold**, `code`, paragraphs
    return String(text ?? '').split(/\n{2,}/).map((p) =>
      '<p>' + esc(p).replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>').replace(/`(.+?)`/g, '<code>$1</code>').replace(/\n/g, '<br>') + '</p>').join('');
  }

  function runTime(runId) {
    const m = /^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})Z/.exec(runId || '');
    if (!m) return runId;
    const d = new Date(Date.UTC(+m[1], +m[2] - 1, +m[3], +m[4], +m[5], +m[6]));
    return d.toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' });
  }

  const STATUS = {
    positive_exploratory_signal: ['ok', 'positive signal'],
    negative_exploratory_signal: ['bad', 'negative signal'],
    inconclusive: ['warn', 'inconclusive'],
    failed: ['bad', 'failed'], experiment_failed: ['bad', 'failed'],
    control: ['info', 'control'], untested: ['mute', 'untested'],
  };
  const pill = (status) => { const [c, t] = STATUS[status] || ['mute', String(status).replace(/_/g, ' ')]; return `<span class="pill ${c}">${esc(t)}</span>`; };
  const statusColor = (status) => ({ ok: css('--ok'), bad: css('--bad'), warn: css('--warn'), info: css('--info'), mute: css('--muted') }[(STATUS[status] || ['mute'])[0]]);

  const state = { runs: [], run: null, project: null, ckpts: null, folds: null, job: null, upload: null, source: 'demo' };

  // ------------------------------------------------------------------ SVG dot / forest plot
  function niceTicks(lo, hi, n = 5) {
    const span = hi - lo || 1, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= step0) || mag * 10;
    const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-12; v += step) out.push(Number(v.toFixed(10)));
    return out;
  }

  function dotPlot({ rows, ref = null, band = null, domain, tickDigits = 3 }) {
    const W = 560, L = 150, R = 18, T = 10, rowH = 36, B = 30, H = T + rows.length * rowH + B;
    const [d0, d1] = domain, x = (v) => L + ((v - d0) / (d1 - d0)) * (W - L - R);
    let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="plot">`;
    for (const t of niceTicks(d0, d1)) {
      s += `<line class="grid-l" x1="${x(t)}" x2="${x(t)}" y1="${T}" y2="${H - B}"/><text x="${x(t)}" y="${H - B + 16}" text-anchor="middle">${t.toFixed(tickDigits)}</text>`;
    }
    if (band) s += `<rect x="${x(band[0])}" y="${T}" width="${Math.max(1, x(band[1]) - x(band[0]))}" height="${rows.length * rowH}" fill="${css('--brand')}" opacity=".13"/>`;
    if (ref !== null) s += `<line class="zero" x1="${x(ref)}" x2="${x(ref)}" y1="${T}" y2="${H - B}"/>`;
    rows.forEach((r, i) => {
      const y = T + i * rowH + rowH / 2;
      s += `<text class="lbl" x="${L - 12}" y="${y + 4}" text-anchor="end">${esc(r.label.length > 20 ? r.label.slice(0, 19) + '…' : r.label)}</text>`;
      if (r.v === null) { s += `<text x="${L + 6}" y="${y + 4}">no result (failed)</text>`; return; }
      if (r.lo !== null && r.hi !== null) {
        s += `<line x1="${x(r.lo)}" x2="${x(r.hi)}" y1="${y}" y2="${y}" stroke="${r.color}" stroke-width="2.6" stroke-linecap="round" opacity=".85"/>`;
        s += `<line x1="${x(r.lo)}" x2="${x(r.lo)}" y1="${y - 5}" y2="${y + 5}" stroke="${r.color}" stroke-width="2"/><line x1="${x(r.hi)}" x2="${x(r.hi)}" y1="${y - 5}" y2="${y + 5}" stroke="${r.color}" stroke-width="2"/>`;
      }
      s += `<circle class="dot" cx="${x(r.v)}" cy="${y}" r="6" fill="${r.color}" stroke="${css('--bg')}" stroke-width="2"><title>${esc(r.tip)}</title></circle>`;
    });
    return s + '</svg>';
  }

  function renderScores(run) {
    const ms = run.models;
    const ok = ms.filter((m) => m.success);
    $('#metricName').textContent = run.pre_registration.primary_metric || '';
    if (!ok.length) { $('#chartScores').innerHTML = '<p class="muted">No successful runs.</p>'; return; }
    const lows = ok.map((m) => m.mean_score - (m.std_score || 0)), highs = ok.map((m) => m.mean_score + (m.std_score || 0));
    const pad = (Math.max(...highs) - Math.min(...lows)) * 0.12 || 0.01;
    const rows = ms.map((m) => ({
      label: m.experiment_id, v: m.success ? m.mean_score : null, lo: m.success ? m.mean_score - (m.std_score || 0) : null,
      hi: m.success ? m.mean_score + (m.std_score || 0) : null, color: statusColor(m.status),
      tip: `${m.experiment_id}: mean ${fmt(m.mean_score)} ± ${fmt(m.std_score)} (${m.fold_scores.length} CV scores)`,
    }));
    const ctrl = ms.find((m) => m.role === 'control');
    $('#chartScores').innerHTML = dotPlot({ rows, ref: ctrl && ctrl.success ? ctrl.mean_score : null, domain: [Math.min(...lows) - pad, Math.max(...highs) + pad] });
  }

  function renderForest(run) {
    const tr = run.models.filter((m) => m.role === 'treatment');
    if (!tr.length) { $('#chartForest').innerHTML = '<p class="muted">No treatments executed.</p>'; return; }
    const ok = tr.filter((m) => m.success && m.ci);
    const minEff = Math.max(...ok.map((m) => m.min_effect || 0), 0);
    const ext = Math.max(minEff, ...ok.flatMap((m) => [Math.abs(m.ci[0]), Math.abs(m.ci[1]), Math.abs(m.delta)]), 0.005) * 1.15;
    const rows = tr.map((m) => ({
      label: m.experiment_id, v: m.success ? m.delta : null, lo: m.ci ? m.ci[0] : null, hi: m.ci ? m.ci[1] : null, color: statusColor(m.status),
      tip: m.success ? `${m.experiment_id}: Δ ${sfmt(m.delta)} (95% CI ${sfmt(m.ci[0])} … ${sfmt(m.ci[1])}), exploratory p=${fmt(m.p, 3)}` : `${m.experiment_id}: failed`,
    }));
    $('#chartForest').innerHTML = dotPlot({ rows, ref: 0, band: minEff ? [-minEff, minEff] : null, domain: [-ext, ext] });
  }

  // ------------------------------------------------------------------ Chart.js: fold-level strip
  function renderFolds(run) {
    if (state.folds) { state.folds.destroy(); state.folds = null; }
    const ok = run.models.filter((m) => m.success && m.fold_scores.length);
    if (!ok.length || typeof Chart === 'undefined') return;
    const text = css('--muted'), line = css('--line');
    const datasets = ok.map((m, i) => ({
      label: m.experiment_id, backgroundColor: statusColor(m.status) + 'cc', borderColor: statusColor(m.status), pointRadius: 4, pointHoverRadius: 6,
      data: m.fold_scores.map((v, k) => ({ x: i + (((k * 2654435761) % 1000) / 1000 - 0.5) * 0.5, y: v, fold: k + 1 })),
    }));
    state.folds = new Chart($('#chartFolds'), {
      type: 'scatter', data: { datasets },
      options: {
        responsive: true, maintainAspectRatio: false, animation: { duration: 450 },
        plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => `${c.dataset.label} · fold ${c.raw.fold}: ${c.raw.y.toFixed(4)}` } } },
        scales: {
          x: { min: -0.6, max: ok.length - 0.4, grid: { display: false }, ticks: { color: text, stepSize: 1, callback: (v) => (Number.isInteger(v) && ok[v] ? ok[v].experiment_id : ''), maxRotation: 30 } },
          y: { grid: { color: line }, ticks: { color: text }, title: { display: true, text: run.pre_registration.primary_metric, color: text } },
        },
      },
    });
  }

  // ------------------------------------------------------------------ cards
  function renderChips(run) {
    const m = run.meta || {}, a = run.audit || {}, ds = run.dataset_profile || {};
    const chips = [];
    chips.push([run.llm_calls === 0 ? 'ok' : 'bad', `External LLM calls: ${run.llm_calls}`]);
    const g = m.ggt_status;
    chips.push(g === 'active' ? ['ok', 'Frozen GGT ranker active'] : g === 'unavailable_fallback' ? ['warn', 'GGT checkpoints not found → deterministic selector'] : ['info', 'GGT ranking off']);
    chips.push([run.gGT_retrained ? 'bad' : 'ok', run.gGT_retrained ? 'GGT retrained' : 'GGT never retrained']);
    chips.push([a.workflow_audit_status === 'PASS' ? 'ok' : 'bad', `Workflow audit: ${a.workflow_audit_status}`]);
    chips.push(['info', `Scientific claim: ${String(run.scientific_claim_status || '').replace(/_/g, ' ')}`]);
    if (ds.source && ds.source.demo_only) chips.push(['warn', 'Demo dataset — mechanics test only']);
    $('#honesty').innerHTML = chips.map(([c, t]) => `<span class="chip ${c}"><i></i>${esc(t)}</span>`).join('');
  }

  function renderKpis(run) {
    const ds = run.dataset_profile || {}, a = run.audit || {}, ms = run.models;
    const ctrl = ms.find((m) => m.role === 'control');
    const tr = ms.filter((m) => m.role === 'treatment' && m.success && m.delta !== null);
    const best = tr.length ? tr.reduce((p, c) => (c.delta > p.delta ? c : p)) : null;
    const checks = Object.values(a.checks || {}), passed = checks.filter(Boolean).length;
    const src = (ds.source && (ds.source.name || ds.source.kind)) || '';
    const k = [
      ['Dataset', `${ds.usable_rows ?? '—'} × ${ds.usable_features ?? '—'}`, `${ds.task_type || ''} · ${src}`],
      ['Control score', fmt(ctrl && ctrl.mean_score), `${run.pre_registration.primary_metric || ''} (linear_scaled)`],
      ['Best Δ vs control', best ? sfmt(best.delta) : '—', best ? `${best.experiment_id} · ${(STATUS[best.status] || [0, best.status])[1]}` : 'no successful treatment'],
      ['Treatments', `${a.attempted_treatments - a.failed_treatments} / ${a.attempted_treatments}`, `${a.failed_treatments} failure(s) recorded`],
      ['Audit checks', `${passed} / ${checks.length}`, a.workflow_audit_status || ''],
      ['Wall clock', run.meta && run.meta.wall_clock_seconds != null ? `${Number(run.meta.wall_clock_seconds).toFixed(1)} s` : '—', `${run.lineage_records} lineage record(s)`],
    ];
    $('#kpis').innerHTML = k.map(([a1, v, s]) => `<div class="kpi"><div class="k">${esc(a1)}</div><div class="v">${esc(v)}</div><div class="s">${esc(s)}</div></div>`).join('');
  }

  function renderAudit(run) {
    const a = run.audit || {}, entries = Object.entries(a.checks || {});
    const passed = entries.filter(([, v]) => v).length, total = entries.length || 1, frac = passed / total;
    const r = 46, c = 2 * Math.PI * r, col = frac === 1 ? css('--ok') : css('--warn');
    $('#auditRing').innerHTML = `<svg viewBox="0 0 118 118"><circle cx="59" cy="59" r="${r}" fill="none" stroke="${css('--line')}" stroke-width="10"/>` +
      `<circle cx="59" cy="59" r="${r}" fill="none" stroke="${col}" stroke-width="10" stroke-linecap="round" stroke-dasharray="${c * frac} ${c}" transform="rotate(-90 59 59)"/>` +
      `<text x="59" y="58" text-anchor="middle" font-size="22">${passed}/${total}</text><text x="59" y="76" text-anchor="middle" font-size="10" style="fill:${css('--muted')};font-weight:500">checks</text></svg>`;
    $('#auditList').innerHTML = entries.map(([k, v]) => `<li><span class="mk ${v ? 'ok' : 'bad'}">${v ? '✓' : '✕'}</span><span>${esc(k.replace(/_/g, ' '))}</span></li>`).join('');
    $('#auditPill').innerHTML = `<span class="pill ${a.workflow_audit_status === 'PASS' ? 'ok' : 'bad'}">${esc(a.workflow_audit_status || '')}</span>`;
    $('#auditNote').textContent = a.interpretation || '';
  }

  function renderTrace(run) {
    const t = run.trace;
    if (!t.length) { $('#trace').innerHTML = '<li class="muted">No selection decisions executed.</li>'; return; }
    $('#trace').innerHTML = t.map((d) => {
      const max = Math.max(...d.ranking.map((r) => r.score), 1e-9);
      const rank = d.ranking.map((r) => `<div class="r ${r.experiment_id === d.experiment_id ? 'sel' : ''}"><b>${esc(r.experiment_id)}</b><div class="bar"><i style="width:${(r.score / max) * 100}%"></i></div><span>${fmt(r.score, 3)}</span></div>`).join('');
      const aff = d.ggt_affinity != null ? ` · GGT affinity ${fmt(d.ggt_affinity, 3)}` : '';
      return `<li><span class="n">${d.cycle}</span><div><div class="t">${esc(d.experiment_id)} <span class="muted">→ ${esc(d.hypothesis_id)}</span></div>` +
        `<div class="sub">${esc((d.selector || '').replace(/_/g, ' '))}${aff}</div><div class="rank">${rank}</div></div></li>`;
    }).join('');
  }

  function renderHypos(run) {
    $('#hypos').innerHTML = run.hypotheses.map((h) => `<div class="hypo"><div class="top"><b>${esc(h.hypothesis_id)}</b>${pill(h.status)}</div>` +
      `<p>${esc(h.description)}</p><p>Δ ${sfmt(h.mean_paired_delta)} · exploratory p ${fmt(h.p_value_exploratory_only, 3)} · evidence: ${esc((h.evidence_experiment_ids || []).join(', ') || 'none')}</p></div>`).join('');
  }

  function renderTable(run) {
    const head = ['Experiment', 'Role', 'Hypothesis', 'Mean', 'SD', 'Δ vs control', '95% CI (fold)', 'p (expl.)', 'p (BH)', 'dz', 'Status', 'Time'];
    const numCols = new Set([3, 4, 5, 7, 8, 9, 11]);
    const th = head.map((h, i) => `<th class="${numCols.has(i) ? 'num' : ''}">${h}</th>`).join('');
    const rows = run.models.map((m) => {
      const cls = (v) => (v > 0 ? 'pos' : v < 0 ? 'neg' : '');
      const cells = [
        `<span class="id">${esc(m.experiment_id)}</span>`, esc(m.role || ''), esc(m.hypothesis_id || '—'), fmt(m.mean_score), fmt(m.std_score),
        m.delta === null ? '—' : `<span class="${cls(m.delta)}">${sfmt(m.delta)}</span>`, m.ci ? `[${fmt(m.ci[0])}, ${fmt(m.ci[1])}]` : '—',
        fmt(m.p, 3), fmt(m.p_bh, 3), fmt(m.dz, 2), pill(m.status), m.elapsed_seconds != null ? `${Number(m.elapsed_seconds).toFixed(2)} s` : '—',
      ];
      return `<tr data-id="${esc(m.experiment_id)}">${cells.map((c, i) => `<td class="${numCols.has(i) ? 'num' : ''}">${c}</td>`).join('')}</tr>`;
    }).join('');
    $('#expTable').innerHTML = `<thead><tr>${th}</tr></thead><tbody>${rows}</tbody>`;
    $('#explainBox').hidden = true;
    $$('#expTable tbody tr').forEach((tr) => tr.addEventListener('click', () => explain(tr.dataset.id, tr)));
  }

  async function explain(id, tr) {
    $$('#expTable tbody tr').forEach((r) => r.classList.toggle('active', r === tr));
    const box = $('#explainBox'); box.hidden = false; box.innerHTML = '<p class="muted">Loading…</p>';
    try {
      const out = await api(`/api/runs/${state.run.run_id}/explain/${encodeURIComponent(id)}`);
      box.innerHTML = md(out.text) + `<p class="muted">Generated by ${esc(out.generated_by)}.</p>`;
    } catch (e) { box.innerHTML = `<p class="error">${esc(e.message)}</p>`; }
  }

  function renderCkpts() {
    const c = state.ckpts; if (!c) return;
    $('#ckpts').innerHTML = c.checkpoints.map((k) => `<div class="ck ${k.present ? 'on' : ''}"><span class="f">${esc(k.file)}</span>` +
      (k.present ? `<span class="pill ok">${k.size_mb} MB</span>` : '<span class="pill mute">not provided</span>') + '</div>').join('');
    $('#ggtPill').innerHTML = `<span class="pill ${c.all_present ? 'ok' : 'warn'}">${c.present}/${c.expected} present</span>`;
    $('#ckptNote').innerHTML = `${esc(c.note)}<br>Folder: <code>${esc(c.directory)}</code>`;
  }

  function renderPrereg(run) {
    const p = run.pre_registration, cv = p.cv || {}, m = run.meta || {};
    const kv = [
      ['Protocol SHA-256', `<span class="hash" title="${esc(p.protocol_sha256)}">${esc((p.protocol_sha256 || '').slice(0, 24))}…</span>`],
      ['Dataset fingerprint', `<span class="hash" title="${esc(p.dataset_fingerprint_sha256)}">${esc((p.dataset_fingerprint_sha256 || '').slice(0, 24))}…</span>`],
      ['Primary metric', `${esc(p.primary_metric)} (${esc((p.metric_direction || '').replace(/_/g, ' '))})`],
      ['CV design', `${esc((cv.design || '').replace(/_/g, ' '))}: ${cv.n_splits_per_repeat}×${cv.n_repeats} = ${cv.n_score_pairs} shared pairs, seed ${cv.seed}`],
      ['Min. meaningful effect', esc(String(p.minimum_meaningful_effect))],
      ['Multiple testing', 'Benjamini–Hochberg (exploratory)'],
      ['Registered (UTC)', esc((p.registered_at_utc || '').replace('T', ' ').slice(0, 19))],
      ['Run', esc(run.run_id)],
    ];
    $('#prereg').innerHTML = kv.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('');
    $('#downloads').innerHTML = (run.files || []).map((f) => `<a href="/api/runs/${run.run_id}/files/${f}" download>${esc(f)}</a>`).join('');
  }

  function renderAbout() {
    const p = state.project; if (!p) return;
    $('#about').innerHTML =
      `<div><h3>Architecture</h3><p>${esc(p.architecture)}</p><p class="muted" style="margin-top:6px">d_model ${p.ggt_config.d_model} · ${p.ggt_config.layers} layers · ${p.ggt_config.heads} heads · seq ${p.ggt_config.max_seq_len} · vocab ${p.ggt_config.vocab_size}</p></div>` +
      `<div><h3>Training data (author-reported)</h3><p>${esc(p.training_dataset)}</p><p class="muted" style="margin-top:6px">Reported size: ${esc(p.training_dataset_size_gb)} GB · checkpoint seeds ${p.checkpoint_seeds.join(', ')}</p></div>` +
      `<div><h3>Policy</h3><ul>${p.policy.map((x) => `<li>${esc(x)}</li>`).join('')}</ul></div>` +
      `<div><h3>Author</h3><p>${esc(p.author)}</p><p class="muted">${esc(p.institution)}</p></div>`;
  }

  // ------------------------------------------------------------------ chat
  function chatPush(kind, text) {
    const d = document.createElement('div'); d.className = `msg ${kind}`; d.textContent = text;
    const box = $('#chat'); box.appendChild(d); box.scrollTop = box.scrollHeight;
  }
  async function ask(q) {
    if (!state.run || !q.trim()) return;
    chatPush('me', q);
    try {
      const out = await api(`/api/runs/${state.run.run_id}/ask`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ question: q }) });
      chatPush('bot', out.answer.replace(/\*\*/g, ''));
    } catch (e) { chatPush('bot', `Error: ${e.message}`); }
  }

  // ------------------------------------------------------------------ run selection / rendering
  function renderRun(run) {
    state.run = run;
    $('#grid').hidden = false; $('#emptyState').hidden = true;
    renderChips(run); renderKpis(run); renderScores(run); renderForest(run); renderFolds(run);
    renderAudit(run); renderTrace(run); renderHypos(run); renderTable(run); renderPrereg(run); renderCkpts(); renderAbout();
    $('#chat').innerHTML = ''; chatPush('bot', 'Ask about this run. I answer from templates over the saved results — I am not a language model.');
  }

  function fillRunSelect(selectedId) {
    const sel = $('#runSelect');
    sel.innerHTML = state.runs.map((r) => `<option value="${esc(r.run_id)}">${esc((r.label || 'run').slice(0, 34))} · ${esc(runTime(r.run_id))} · ${esc(r.audit || '')}</option>`).join('');
    if (selectedId) sel.value = selectedId;
  }

  async function selectRun(id, push = true) {
    try {
      const run = await api(`/api/runs/${id}`);
      renderRun(run);
      if (push) history.replaceState(null, '', `?run=${id}`);
    } catch (e) { toast(`Could not load run: ${e.message}`); }
  }

  async function refreshRuns(selectId) {
    state.runs = await api('/api/runs');
    if (!state.runs.length) {
      $('#grid').hidden = true; $('#emptyState').hidden = false; $('#kpis').innerHTML = ''; $('#honesty').innerHTML = ''; fillRunSelect();
      return;
    }
    const wanted = selectId || new URLSearchParams(location.search).get('run');
    const id = state.runs.some((r) => r.run_id === wanted) ? wanted : state.runs[0].run_id;
    fillRunSelect(id); await selectRun(id, false);
  }

  // ------------------------------------------------------------------ new-run dialog
  const dlg = () => $('#runDialog');
  function resetDialog() {
    $('#runProgress').hidden = true; $('#runError').hidden = true; $('#btnStart').disabled = false; $('#barFill').style.width = '0%';
  }
  function setSource(src) {
    state.source = src;
    $$('.seg-b').forEach((b) => { const on = b.dataset.src === src; b.classList.toggle('active', on); b.setAttribute('aria-selected', on); });
    $('#uploadBox').hidden = src !== 'upload'; $('#srcHintDemo').hidden = src !== 'demo';
  }

  async function uploadFile(file) {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith('.csv')) { toast('Please choose a .csv file'); return; }
    $('#dropText').textContent = `Uploading ${file.name}…`;
    try {
      const out = await api(`/api/uploads?filename=${encodeURIComponent(file.name)}`, { method: 'POST', body: file });
      state.upload = out;
      $('#dropText').textContent = `${out.filename} · ${(out.bytes / 1048576).toFixed(2)} MB · ${out.columns.length} columns`;
      const t = $('#targetSelect'); t.disabled = false;
      t.innerHTML = out.columns.map((c) => `<option value="${esc(c.name)}" ${c.name === out.suggested_target ? 'selected' : ''}>${esc(c.name)} (${esc(c.dtype)})</option>`).join('');
    } catch (e) { state.upload = null; $('#dropText').textContent = 'Drop a .csv here or click to choose (max 200 MB)'; $('#runError').textContent = e.message; $('#runError').hidden = false; }
  }

  async function startRun() {
    $('#runError').hidden = true;
    const body = {
      source: state.source, task_type: $('#fTask').value, n_repeats: +$('#fRepeats').value, max_experiments: +$('#fMaxExp').value,
      max_rows: +$('#fMaxRows').value, seed: +$('#fSeed').value, use_ggt_ranking: $('#fGgt').checked, label: $('#fLabel').value.trim() || null,
    };
    if (state.source === 'upload') {
      if (!state.upload) { $('#runError').textContent = 'Upload a CSV first.'; $('#runError').hidden = false; return; }
      body.upload_id = state.upload.upload_id; body.target_column = $('#targetSelect').value;
    }
    $('#btnStart').disabled = true; $('#runProgress').hidden = false; $('#progressText').textContent = 'Queued…';
    try {
      let job = await api('/api/jobs', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
      while (job.status === 'queued' || job.status === 'running') {
        const done = job.treatments_done || 0, total = job.total_treatments || 1;
        $('#barFill').style.width = `${Math.min(95, 8 + (done / total) * 87)}%`;
        const stage = { profiling: 'Profiling dataset…', loading_ggt: 'Looking for GGT checkpoints…', running: `Running ${job.current || 'control'}…`, ranked: 'Ranking candidate experiments…', finished: 'Recording evidence…' }[job.stage] || job.stage;
        $('#progressText').textContent = `${stage} (${done}/${total} treatments)`;
        await new Promise((r) => setTimeout(r, 700));
        job = await api(`/api/jobs/${job.job_id}`);
      }
      if (job.status === 'failed') throw new Error(job.error || 'Run failed');
      $('#barFill').style.width = '100%'; $('#progressText').textContent = 'Done — loading results…';
      await refreshRuns(job.run_id);
      setTimeout(() => { dlg().close(); resetDialog(); toast('Run finished — audit ' + (job.summary ? job.summary.workflow_audit_status : '')); }, 500);
    } catch (e) {
      $('#runError').textContent = e.message; $('#runError').hidden = false; $('#btnStart').disabled = false; $('#runProgress').hidden = true;
    }
  }

  // ------------------------------------------------------------------ theme + wiring
  function applyTheme(t) {
    document.documentElement.dataset.theme = t; localStorage.setItem('ggt-theme', t);
    if (state.run) { renderScores(state.run); renderForest(state.run); renderFolds(state.run); renderAudit(state.run); }
  }

  function wire() {
    $('#btnTheme').addEventListener('click', () => applyTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark'));
    $('#runSelect').addEventListener('change', (e) => selectRun(e.target.value));
    const open = () => { resetDialog(); dlg().showModal(); };
    $('#btnNewRun').addEventListener('click', open); $('#btnEmptyRun').addEventListener('click', open);
    $$('.seg-b').forEach((b) => b.addEventListener('click', () => setSource(b.dataset.src)));
    $('#btnStart').addEventListener('click', startRun);
    const dz = $('#dropZone'), fi = $('#fileInput');
    dz.addEventListener('click', (e) => { if (e.target !== fi) { e.preventDefault(); fi.click(); } });
    fi.addEventListener('change', () => uploadFile(fi.files[0]));
    ['dragenter', 'dragover'].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add('over'); }));
    ['dragleave', 'drop'].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove('over'); }));
    dz.addEventListener('drop', (e) => uploadFile(e.dataTransfer.files[0]));
    $('#askForm').addEventListener('submit', (e) => { e.preventDefault(); const i = $('#askInput'); ask(i.value); i.value = ''; });
    $('#suggest').innerHTML = ['summary', 'best model', 'audit', 'hypotheses', 'ggt', 'next step'].map((q) => `<button type="button" data-q="${q}">${q}</button>`).join('');
    $$('#suggest button').forEach((b) => b.addEventListener('click', () => ask(b.dataset.q)));
  }

  async function init() {
    const saved = localStorage.getItem('ggt-theme'); if (saved) document.documentElement.dataset.theme = saved;
    wire();
    try {
      [state.project, state.ckpts] = await Promise.all([api('/api/project'), api('/api/checkpoints')]);
      await refreshRuns();
    } catch (e) { toast(`Failed to load dashboard data: ${e.message}`, 6000); }
  }
  init();
})();
