/* Pearl web app: plain JS, no build step. */
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const fmtP = p => p == null ? "–" : p < 1e-3 ? p.toExponential(1) : p.toPrecision(2);
const NODE_LABEL = {N1_gene_to_cell: "N1 gene → cell", N2_cell_to_niche: "N2 cell → niche", N3_niche_to_phenotype: "N3 niche → endpoint"};

async function api(path, opts = {}) {
  const r = await fetch(path, {headers: {"Content-Type": "application/json"}, ...opts, body: opts.body && typeof opts.body !== "string" && !(opts.body instanceof FormData) ? JSON.stringify(opts.body) : opts.body});
  const txt = await r.text(); let j; try { j = JSON.parse(txt); } catch { j = txt; }
  if (!r.ok) throw new Error((j && j.detail) || txt || r.statusText);
  return j;
}

const S = {datasets: [], ds: null, dsInfo: null, status: null, run: null, es: null, arm: "POS", openChains: new Set(), history: {}};

/* ------------------------------------------------------------------ tabs */
$$(".tab").forEach(b => b.onclick = () => {
  $$(".tab").forEach(x => x.classList.toggle("active", x === b));
  $$(".tabpane").forEach(p => p.classList.toggle("active", p.id === "tab-" + b.dataset.tab));
  if (b.dataset.tab === "results") loadResults();
  if (b.dataset.tab === "skills") loadSkills();
  if (b.dataset.tab === "ask") syncAskDs();
});

/* ------------------------------------------------------------------ settings + skills */
async function loadStatus() {
  S.status = await api("/api/status");
  $("#modelBadge").textContent = `${S.status.provider} · ${S.status.model}`;
  $("#keyDot").classList.toggle("ok", S.status.key_set);
  $("#settingsBtn").title = S.status.key_set ? `API key: ${S.status.key_source}` : "No API key yet: click to add one";
  const cur = $("#skillSelect").value || localStorageGet("pearl.skill") || "default";
  const keys = [...new Set(["default", ...S.status.skills])];
  $("#skillSelect").innerHTML = keys.map(k => `<option ${k === cur ? "selected" : ""}>${esc(k)}</option>`).join("") + `<option value="">(none: do not learn)</option>`;
}
function localStorageGet(k) { try { return localStorage.getItem(k); } catch { return null; } }
function localStorageSet(k, v) { try { localStorage.setItem(k, v); } catch {} }
$("#skillSelect").onchange = e => localStorageSet("pearl.skill", e.target.value);

$("#settingsBtn").onclick = () => {
  const s = S.status; $("#sProvider").value = s.provider; $("#sModel").value = s.model || ""; $("#sKey").value = ""; $("#sBase").value = s.base_url || "";
  $("#sStatus").textContent = s.key_set ? `A key is set (${s.key_source}). Leave the field empty to keep it.` : "No key set. The key is kept in this server's memory only and is never written to disk.";
  $("#settingsDlg").showModal();
};
$("#sProvider").onchange = e => { $("#sModel").value = S.status.default_models[e.target.value]; };
$("#sSave").onclick = async ev => {
  ev.preventDefault();
  const body = {provider: $("#sProvider").value, model: $("#sModel").value || null, base_url: $("#sBase").value || null, api_key: $("#sKey").value || null};
  try { await api("/api/settings", {method: "POST", body}); await loadStatus(); $("#settingsDlg").close(); }
  catch (e) { $("#sStatus").textContent = e.message; }
};

/* ------------------------------------------------------------------ datasets */
async function loadDatasets(select) {
  S.datasets = await api("/api/datasets");
  const opts = S.datasets.map(d => `<option value="${esc(d.name)}">${esc(d.name)}${d.kind === "demo" ? " (demo)" : ""}</option>`).join("");
  $("#dsSelect").innerHTML = opts; $("#askDs").innerHTML = opts;
  $("#resFilter").innerHTML = `<option value="">all</option>` + S.datasets.map(d => `<option>${esc(d.name)}</option>`).join("");
  const pick = select || localStorageGet("pearl.ds") || (S.datasets[0] && S.datasets[0].name);
  if (pick) { $("#dsSelect").value = pick; await selectDataset(pick); }
}
async function selectDataset(name) {
  S.ds = name; localStorageSet("pearl.ds", name);
  $("#dsInfo").innerHTML = `<span class="spinner"></span>Loading ${esc(name)}…`;
  try { S.dsInfo = await api(`/api/datasets/${encodeURIComponent(name)}`); }
  catch (e) { $("#dsInfo").innerHTML = `<span class="msg err">${esc(e.message)}</span>`; return; }
  const d = S.dsInfo;
  const ep = {A: "niche", B: `phenotype (${d.phenotype_up} vs ${d.phenotype_down})`, C: "time", S: "species"}[d.task];
  const chain = ["gene", "cell type", d.task === "S" ? "trajectory" : "niche"].concat(d.task === "A" ? [] : [d.task === "S" ? "species" : d.task === "B" ? "phenotype" : "time"]);
  $("#dsInfo").innerHTML = `<div>${esc(d.task_name)} · ${d.resolution} · ${d.n_obs.toLocaleString()} ${d.resolution === "spot" ? "spots" : "cells"} · ${d.n_genes.toLocaleString()} genes · ${d.n_units} units</div>
    <div class="chainline">${chain.map(c => `<span class="tag">${c}</span>`).join("→")}</div>
    <div class="muted">Cell types: ${d.cell_types.map(c => `<span class="tag">${esc(c)}</span>`).join("")}</div>
    <div class="muted">${d.task === "S" ? "Species" : "Niches"}: ${d.niches.map(c => `<span class="tag">${esc(c)}</span>`).join("")}</div>
    <div class="muted small" style="margin-top:4px">Endpoint: ${esc(ep)} · stored evidence for ${d.library_genes.length} genes</div>`;
  $("#nicheWrap").hidden = d.task !== "A";
  $("#niche").innerHTML = `<option value="">(let Pearl find it)</option>` + d.niches.map(n => `<option>${esc(n)}</option>`).join("");
  $("#ctlNames").textContent = d.controls.length ? `(${d.controls.join(", ")})` : "";
  const ex = d.examples || [];
  $("#examples").innerHTML = ex.length ? `<h3>Example hypotheses (literature)</h3>` + ex.slice(0, 8).map((h, i) =>
    `<button class="ex" data-i="${i}"><b>${esc(h.gene)}</b> ${esc(h.direction)} · ${esc(h.text)}</button>`).join("") : "";
  $$(".ex").forEach(b => b.onclick = () => { const h = ex[+b.dataset.i]; $("#hypText").value = h.text; $("#gene").value = h.gene; $("#direction").value = h.direction; $("#niche").value = h.niche || ""; });
  const genes = await api(`/api/datasets/${encodeURIComponent(name)}/genes?limit=50000`);
  $("#geneList").innerHTML = genes.slice(0, 5000).map(g => `<option value="${esc(g)}">`).join("");
}
$("#dsSelect").onchange = e => selectDataset(e.target.value);

/* add dataset */
let INSPECT = null;
$("#addDsBtn").onclick = () => { $("#dsMap").hidden = true; $("#dsSave").disabled = true; $("#dsMsg").textContent = ""; $("#dsDlg").showModal(); };
$("#dsFile").onchange = async e => {
  const f = e.target.files[0]; if (!f) return;
  $("#dsMsg").innerHTML = `<span class="spinner"></span>Uploading ${esc(f.name)}…`;
  const fd = new FormData(); fd.append("file", f);
  try { const r = await fetch("/api/datasets/upload", {method: "POST", body: fd}); const j = await r.json(); if (!r.ok) throw new Error(j.detail); $("#dsPath").value = j.path; await inspect(); }
  catch (err) { $("#dsMsg").innerHTML = `<span class="msg err">${esc(err.message)}</span>`; }
};
$("#dsInspect").onclick = () => inspect();
async function inspect() {
  $("#dsMsg").innerHTML = `<span class="spinner"></span>Reading obs columns…`;
  try { INSPECT = await api("/api/datasets/inspect", {method: "POST", body: {path: $("#dsPath").value}}); }
  catch (e) { $("#dsMsg").innerHTML = `<span class="msg err">${esc(e.message)}</span>`; return; }
  const I = INSPECT, cols = I.obs.map(c => c.name);
  const sel = (id, label, guess, opt = true, list = cols) => `<label>${label}<select data-k="${id}">${opt ? `<option value="">none</option>` : ""}${list.map(c => `<option ${c === guess ? "selected" : ""}>${esc(c)}</option>`).join("")}</select></label>`;
  $("#dsShape").textContent = `${I.n_obs.toLocaleString()} cells × ${I.n_vars.toLocaleString()} genes · obsm: ${I.obsm.join(", ") || "none"} · layers: ${I.layers.join(", ") || "none"}`;
  const name = I.path.split("/").pop().replace(".h5ad", "").replace(/[^A-Za-z0-9_-]/g, "_").slice(0, 40);
  $("#dsFields").innerHTML = `<label>Name<input data-k="name" value="${esc(name)}"></label>` +
    sel("cell_type", "Cell type *", I.guess.cell_type, false) + sel("niche", "Niche / compartment", I.guess.niche) +
    sel("unit", "Replicate unit (patient / animal)", I.guess.unit) + sel("section", "Section (spatial)", I.guess.section) +
    sel("group", "Phenotype group", I.guess.group) +
    `<label>Phenotype 'up' level<input data-k="phenotype_up" placeholder="e.g. disease"></label><label>Phenotype 'down' level<input data-k="phenotype_down" placeholder="e.g. control"></label>` +
    sel("time", "Time / age (numeric)", I.guess.time) + sel("species", "Species (cross-species task)", null) + sel("batch", "Batch covariate", null) +
    sel("spatial_key", "Coordinates (obsm)", I.obsm.includes("spatial") ? "spatial" : null, true, I.obsm) +
    sel("counts_layer", "Raw counts layer", I.layers.includes("counts") ? "counts" : null, true, I.layers) +
    `<label>Max cells per unit<input data-k="max_cells_per_unit" type="number" placeholder="all"></label><label>Description<input data-k="description" placeholder="optional"></label>`;
  $("#dsMap").hidden = false; $("#dsSave").disabled = false; $("#dsMsg").textContent = "";
}
$("#dsSave").onclick = async () => {
  const m = {}; $$("#dsFields [data-k]").forEach(el => { if (el.value) m[el.dataset.k] = el.value; });
  const name = m.name; delete m.name;
  if (!m.spatial_key) m.spatial_key = null;
  $("#dsMsg").innerHTML = `<span class="spinner"></span>Loading the dataset (this can take a minute for large files)…`; $("#dsSave").disabled = true;
  try { await api("/api/datasets/register", {method: "POST", body: {name, path: INSPECT.path, mapping: m}}); $("#dsDlg").close(); await loadDatasets(name); }
  catch (e) { $("#dsMsg").innerHTML = `<span class="msg err">${esc(e.message)}</span>`; $("#dsSave").disabled = false; }
};

/* ------------------------------------------------------------------ hypothesis */
$("#parseBtn").onclick = async () => {
  const t = $("#hypText").value.trim(); if (!t) return;
  $("#runMsg").innerHTML = `<span class="spinner"></span>Reading the hypothesis…`;
  try { const h = await api("/api/parse", {method: "POST", body: {dataset: S.ds, text: t}}); $("#gene").value = h.gene; $("#direction").value = h.direction; $("#niche").value = h.niche || ""; $("#runMsg").textContent = `Gene ${h.gene}, direction ${h.direction}${h.niche ? ", niche " + h.niche : ""}.`; }
  catch (e) { $("#runMsg").innerHTML = `<span class="msg err">${esc(e.message)}</span>`; }
};
$("#runBtn").onclick = async () => {
  const gene = $("#gene").value.trim(), text = $("#hypText").value.trim();
  if (!gene && !text) { $("#runMsg").innerHTML = `<span class="msg err">Type a hypothesis or a gene.</span>`; return; }
  const body = {dataset: S.ds, gene: gene || null, direction: $("#direction").value, niche: $("#niche").value || null, text: text || null,
                controls: $("#controls").checked, iterations: +$("#iters").value || 5, skill: $("#skillSelect").value || null};
  $("#runBtn").disabled = true; $("#runMsg").innerHTML = `<span class="spinner"></span>Starting…`;
  try { const r = await api("/api/runs", {method: "POST", body}); $("#runMsg").textContent = `Run ${r.run_id}`; startLive(r.run_id); }
  catch (e) { $("#runMsg").innerHTML = `<span class="msg err">${esc(e.message)}</span>`; $("#runBtn").disabled = false; }
};

/* ------------------------------------------------------------------ run state (built from events) */
function newRun(id) { return {id, arms: {}, armOrder: [], hyp: null, dataset: null, status: "running", final: null, log: []}; }
function arm(R, a) { if (!R.arms[a]) { R.arms[a] = {chains: {}, order: [], endpoint: "", done: null}; R.armOrder.push(a); } return R.arms[a]; }
function reduce(R, e) {
  const A = e.arm ? arm(R, e.arm) : null;
  switch (e.event) {
    case "run_start": R.hyp = e.hypothesis; R.dataset = e.dataset; R.cfg = e.config; R.llm = e.llm; R.planned = e.arms_planned; break;
    case "arm_start": A.endpoint = e.endpoint; A.nodes = e.chain_nodes; break;
    case "chain_start": A.chains[e.chain] = {i: e.chain, cell_type: e.cell_type, niche: e.niche, hypothesis: e.hypothesis, reasoning: e.reasoning, nodes: {}, rounds: [], live: true}; A.order.push(e.chain); break;
    case "node_start": { const c = A.chains[e.chain]; c.nodes[e.node] = {tests: [], p: null, live: true, goal: e.goal}; c.cur = e.node; break; }
    case "plan": A.chains[e.chain].rounds.push({node: e.node, round: e.round, reasoning: e.reasoning}); break;
    case "test": { const n = A.chains[e.chain].nodes[e.node]; n.tests.push(e); if (e.p_node != null) n.p = e.p_node; break; }
    case "node_done": { const n = A.chains[e.chain].nodes[e.node]; n.p = e.p_node; n.live = false; break; }
    case "abandon": A.chains[e.chain].abandoned = true; break;
    case "chain_done": Object.assign(A.chains[e.chain], {CES: e.CES, p_chain: e.p_chain, abandoned: e.abandoned, weakest: e.weakest_node, live: false}); break;
    case "arm_done": A.done = e; break;
    case "run_done": R.final = e; R.status = "done"; break;
    case "error": R.status = "error"; R.error = e.message; break;
  }
  R.log.push(e);
}

function startLive(id) {
  if (S.es) S.es.close();
  S.run = newRun(id); S.arm = "POS"; S.openChains = new Set(); showRun();
  const es = new EventSource(`/api/runs/${id}/events`); S.es = es; let pending = false;
  es.onmessage = m => {
    const e = JSON.parse(m.data);
    if (e.event === "stream_end") { es.close(); $("#runBtn").disabled = false; loadStatus(); render(); return; }
    reduce(S.run, e);
    if (!pending) { pending = true; requestAnimationFrame(() => { pending = false; render(); }); }
  };
  es.onerror = () => { es.close(); $("#runBtn").disabled = false; };
}
async function openSaved(id) {
  const r = await api(`/api/runs/${id}`);
  S.run = newRun(id); S.arm = "POS"; S.openChains = new Set();
  (r.events || []).forEach(e => reduce(S.run, e));
  if (r.result && !S.run.final) S.run.final = {CES: r.result.CES, margin: r.result.margin, cost_usd: r.result.cost_usd, best_chain: r.result.best_chain};
  S.run.status = r.status;
  $$(".tab").find(b => b.dataset.tab === "verify").click(); showRun(); render();
}

/* ------------------------------------------------------------------ rendering */
function showRun() { $("#emptyState").hidden = true; $("#runView").hidden = false; }
function colorFor(p) {               // -log10 p -> sea ramp; >= 3 is full
  if (p == null) return "var(--line2)";
  const x = Math.max(0, Math.min(1, -Math.log10(Math.max(p, 1e-10)) / 3));
  const a = [230, 237, 241], b = [36, 110, 106];
  return `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * x)).join(",")})`;
}
function render() {
  const R = S.run; if (!R) return;
  const h = R.hyp || {};
  $("#rhDataset").textContent = `${R.dataset || ""} · run ${R.id}${R.llm ? " · " + R.llm.model : ""}`;
  $("#rhTitle").innerHTML = h.gene ? `<i>${esc(h.gene)}</i> ${esc(h.direction)}${h.niche ? " in " + esc(h.niche) : ""}` : "…";
  const A0 = R.arms.POS; $("#rhEndpoint").textContent = (h.text ? `“${h.text}” · ` : "") + (A0 ? "endpoint: " + A0.endpoint : "");
  const pos = R.arms.POS, done = pos && pos.done;
  const doneC = pos ? Object.values(pos.chains).filter(c => c.CES != null) : [];
  $("#kCES").textContent = R.final ? R.final.CES.toFixed(2) : (doneC.length ? Math.max(...doneC.map(c => c.CES)).toFixed(2) : "–");
  $("#kMargin").textContent = R.final && R.final.margin != null ? (R.final.margin >= 0 ? "+" : "") + R.final.margin.toFixed(2) : (R.planned && R.planned.length > 1 ? "pending" : "no controls");
  $("#kCost").textContent = R.final ? "$" + R.final.cost_usd.toFixed(2) : done ? "$" + done.cost_usd.toFixed(2) : "…";
  $("#kStatus").innerHTML = R.status === "running" ? `<span class="spinner"></span>${esc(currentStep(R))}` : R.status === "error" ? "error" : "done";
  $("#dlBtn").hidden = R.status !== "done"; $("#dlBtn").onclick = () => { location.href = `/api/runs/${R.id}/download`; };
  // arm tabs
  $("#armTabs").innerHTML = R.armOrder.length > 1 ? R.armOrder.map(a => `<button class="armtab ${a === S.arm ? "active" : ""}" data-a="${a}">${a === "POS" ? "Real data" : esc(a)}${R.arms[a].done ? " · " + R.arms[a].done.CES.toFixed(2) : ""}</button>`).join("") : "";
  $$(".armtab").forEach(b => b.onclick = () => { S.arm = b.dataset.a; render(); });
  drawTrajectory(R); drawChains(R); drawLog(R);
}
function currentStep(R) {
  const a = R.arms[R.armOrder[R.armOrder.length - 1]]; if (!a || !a.order.length) return "proposing";
  const c = a.chains[a.order[a.order.length - 1]];
  return `${R.armOrder[R.armOrder.length - 1]} · iter ${c.i}` + (c.cur ? ` · ${c.cur.slice(0, 2)}` : "");
}
function drawTrajectory(R) {
  const arms = R.armOrder; if (!arms.length) { $("#traj").innerHTML = ""; return; }
  const T = (R.cfg && R.cfg.iterations) || 5, W = 640, H = 210, ml = 40, mr = 14, mt = 14, mb = 34;
  const all = arms.flatMap(a => Object.values(R.arms[a].chains).map(c => c.CES || 0));
  const ymax = Math.max(1, Math.ceil(Math.max(...all, 0) + 0.3));
  const gw = (W - ml - mr) / T, bw = Math.min(26, (gw - 8) / arms.length);
  const y = v => mt + (H - mt - mb) * (1 - v / ymax);
  let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${W}px" role="img" aria-label="Chain evidence score per iteration">`;
  for (let t = 0; t <= ymax; t += ymax > 6 ? 2 : 1) s += `<line x1="${ml}" x2="${W - mr}" y1="${y(t)}" y2="${y(t)}" stroke="#eceff0"/><text x="${ml - 6}" y="${y(t) + 4}" text-anchor="end">${t}</text>`;
  s += `<text x="12" y="${mt + (H - mt - mb) / 2}" transform="rotate(-90 12 ${mt + (H - mt - mb) / 2})" text-anchor="middle">CES</text>`;
  s += `<defs><pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="6" height="6" fill="#fff"/><rect width="3" height="6" fill="#cfe6e3"/></pattern></defs>`;
  const shades = ["#3f8f8c", "#9aa6b2", "#c9922e", "#b5562f"];
  arms.forEach((a, ai) => {
    const A = R.arms[a]; let best = null; const pts = [];
    for (let t = 1; t <= T; t++) {
      const c = A.chains[t]; const x0 = ml + gw * (t - 1) + (gw - bw * arms.length) / 2 + ai * bw;
      if (ai === 0) s += `<text x="${ml + gw * (t - 0.5)}" y="${H - mb + 16}" text-anchor="middle">${t}</text>`;
      if (!c) continue;
      const v = c.CES == null ? 0 : c.CES, col = shades[ai % shades.length];
      if (c.live) s += `<rect x="${x0 + 1}" y="${y(0) - 4}" width="${bw - 2}" height="4" fill="${col}" opacity=".4"><title>${esc(a)} iteration ${t}: testing</title></rect>`;
      else s += `<rect x="${x0 + 1}" y="${y(v)}" width="${bw - 2}" height="${Math.max(1, y(0) - y(v))}" rx="2" fill="${c.abandoned ? "url(#hatch)" : col}" stroke="${col}" stroke-width="${c.abandoned ? 1 : 0}"><title>${esc(a)} · iteration ${t}: ${esc(c.cell_type)} → ${esc(c.niche)} · CES ${v.toFixed(2)}${c.abandoned ? " (abandoned, partial)" : ""}</title></rect>`;
      if (c.CES != null) { best = best == null ? v : Math.max(best, v); pts.push([ml + gw * (t - 0.5), y(best)]); }
    }
    if (a === "POS" && pts.length) s += `<polyline points="${pts.map(p => p.join(",")).join(" ")}" fill="none" stroke="#b5562f" stroke-width="2"/>` + pts.map(p => `<circle cx="${p[0]}" cy="${p[1]}" r="3.5" fill="#b5562f" stroke="#fff" stroke-width="1.5"/>`).join("");
  });
  s += `<text x="${ml + (W - ml - mr) / 2}" y="${H - 4}" text-anchor="middle">iteration</text></svg>`;
  $("#traj").innerHTML = s;
  $("#armLegend").innerHTML = arms.length > 1 ? arms.map((a, i) => `<span><i class="sw" style="background:${shades[i % 4]}"></i>${a === "POS" ? "real data" : esc(a)}</span>`).join(" ") : "";
}
function drawChains(R) {
  const A = R.arms[S.arm]; if (!A) { $("#chains").innerHTML = ""; return; }
  const done = Object.values(A.chains).filter(c => c.CES != null);
  const bestI = done.length ? done.reduce((a, b) => (b.CES > a.CES ? b : a)).i : null;
  const nodes = A.nodes || ["N1_gene_to_cell", "N2_cell_to_niche"];
  const gene = (R.hyp || {}).gene || "gene";
  const endLabel = (A.endpoint || "").split(" (")[0].replace(/^the /, "");
  $("#chains").innerHTML = A.order.slice().reverse().map(i => {
    const c = A.chains[i], open = S.openChains.has(S.arm + i);
    const boxes = [`<span class="nodebox gene">${esc(gene)}</span>`, `<span class="nodebox">${esc(c.cell_type)}</span>`, `<span class="nodebox">${esc(c.niche)}</span>`];
    if (nodes.length > 2) boxes.push(`<span class="nodebox">${esc(endLabel.length > 28 ? endLabel.slice(0, 28) + "…" : endLabel)}</span>`);
    let flow = boxes[0];
    nodes.forEach((n, k) => {
      const nd = c.nodes[n]; const st = !nd ? "" : nd.live ? "pending" : (c.weakest === n ? "weak" : "");
      const lab = !nd ? (c.abandoned ? "not reached" : "") : `${n.slice(0, 2)} P=${fmtP(nd.p)}${nd.live ? " …" : ""}`;
      flow += `<span class="link ${st}"><span class="bar" style="background:${nd && !nd.live ? colorFor(nd.p) : ""}"></span><span class="lab">${lab}</span></span>` + boxes[k + 1];
    });
    const status = c.live ? `<span class="spinner"></span>testing` : `CES <span class="ces">${c.CES.toFixed(2)}</span>` + (c.abandoned ? " · abandoned (partial)" : "") + (c.i === bestI ? " · best" : "");
    let det = "";
    if (open) {
      det = `<div class="details">` + (c.reasoning ? `<p class="why"><b>Why this chain:</b> ${esc(c.reasoning)}</p>` : "") +
        nodes.filter(n => c.nodes[n]).map(n => {
          const nd = c.nodes[n];
          const rounds = c.rounds.filter(r => r.node === n).map(r => `<div class="round">Round ${r.round}: ${esc(r.reasoning)}</div>`).join("");
          const rows = nd.tests.map(t => `<tr><td>${esc(t.tool)}</td><td class="small">${esc(t.test || "")}${t.skipped ? "" : ""}</td>` +
            (t.skipped ? `<td class="skip" colspan="2">skipped: ${esc(t.note)}</td>` : `<td class="p">${fmtP(t.p)}</td><td class="p">${t.stat == null ? "" : (+t.stat).toPrecision(3)}</td>`) +
            `<td class="small muted">${esc(t.why || "")}</td></tr>`).join("");
          return `<h4>${NODE_LABEL[n] || n} · node P = ${fmtP(nd.p)}</h4>${rounds}<div class="tablewrap"><table><thead><tr><th>Tool</th><th>Test</th><th>P</th><th>Stat</th><th>Why</th></tr></thead><tbody>${rows}</tbody></table></div>`;
        }).join("") + `</div>`;
    }
    return `<div class="chain ${c.i === bestI ? "best" : ""} ${c.live ? "live" : ""}" data-k="${S.arm + i}">
      <div class="chain-top"><b>Iteration ${i}</b><span class="meta">${status}</span></div><div class="flow">${flow}</div>${det}</div>`;
  }).join("") || `<p class="muted"><span class="spinner"></span>The agent is proposing the first chain…</p>`;
  $$(".chain").forEach(el => el.onclick = ev => { if (ev.target.closest(".details")) return; const k = el.dataset.k; S.openChains.has(k) ? S.openChains.delete(k) : S.openChains.add(k); render(); });
}
function drawLog(R) {
  const lines = R.log.map(e => {
    switch (e.event) {
      case "run_start": return `<div>Run started on ${esc(e.dataset)} with ${esc(e.llm.model)}; arms: ${e.arms_planned.join(", ")}</div>`;
      case "chain_start": return `<div class="t-chain">[${e.arm}] iteration ${e.chain}: ${esc(e.cell_type)} → ${esc(e.niche)}</div>` + (e.reasoning ? `<div>    ${esc(e.reasoning)}</div>` : "");
      case "plan": return `<div>  ${e.node.slice(0, 2)} round ${e.round}: ${esc(e.reasoning)}</div>`;
      case "test": return `<div>    ${e.node.slice(0, 2)} ${esc(e.tool)} → ${e.skipped ? "skipped (" + esc(e.note) + ")" : "P=" + fmtP(e.p)}</div>`;
      case "abandon": return `<div class="t-warn">  abandoned at ${e.node.slice(0, 2)}: node P ${fmtP(e.p_node)} is weaker than the best chain P ${fmtP(e.best_p)}</div>`;
      case "chain_done": return `<div>  chain CES ${e.CES.toFixed(2)} (weakest ${e.weakest_node.slice(0, 2)})</div>`;
      case "lessons": return `<div>  lessons saved to skill memory: ${e.lessons.map(esc).join(" | ")}</div>`;
      case "arm_done": return `<div class="t-done">[${e.arm}] done: CES ${e.CES.toFixed(2)}, best ${esc(e.best_chain)}</div>`;
      case "run_done": return `<div class="t-done">Finished. CES ${e.CES.toFixed(2)}${e.margin != null ? ", margin " + e.margin.toFixed(2) : ""}, cost $${e.cost_usd.toFixed(2)}</div>`;
      case "warning": case "error": return `<div class="t-warn">${esc(e.message)}</div>`;
      default: return "";
    }
  }).join("");
  const el = $("#log"), atEnd = el.scrollTop + el.clientHeight >= el.scrollHeight - 30;
  el.innerHTML = lines; if (atEnd) el.scrollTop = el.scrollHeight;
}

/* ------------------------------------------------------------------ results */
async function loadResults() {
  const ds = $("#resFilter").value;
  const r = await api("/api/runs" + (ds ? `?dataset=${encodeURIComponent(ds)}` : ""));
  const live = r.running.map(x => `<tr class="clickable" data-live="${x.run_id}"><td>${esc(x.created)}</td><td>${esc(x.dataset)}</td><td><i>${esc(x.gene)}</i></td><td></td><td colspan="4"><span class="spinner"></span>running</td><td></td></tr>`).join("");
  $("#resTable tbody").innerHTML = live + r.saved.map(x => `<tr class="clickable" data-id="${x.run_id}"><td>${esc(x.created.replace("T", " "))}</td><td>${esc(x.dataset)}</td><td><i>${esc(x.gene)}</i></td><td>${esc(x.direction)}</td><td>${esc(x.best_chain || "")}</td><td class="num">${x.CES.toFixed(2)}</td><td class="num">${x.margin == null ? "–" : x.margin.toFixed(2)}</td><td class="small">${esc(x.model)}</td><td><a href="/api/runs/${x.run_id}/download" onclick="event.stopPropagation()">JSON</a></td></tr>`).join("")
    || `<tr><td colspan="9" class="muted">No saved results yet.</td></tr>`;
  $$("#resTable tr[data-id]").forEach(tr => tr.onclick = () => openSaved(tr.dataset.id));
  $$("#resTable tr[data-live]").forEach(tr => tr.onclick = () => { $$(".tab").find(b => b.dataset.tab === "verify").click(); startLive(tr.dataset.live); });
}
$("#resFilter").onchange = loadResults;

/* ------------------------------------------------------------------ follow-up */
function syncAskDs() { if (S.ds) $("#askDs").value = S.ds; renderChat(); }
function md(s) {   // small markdown: paragraphs, bullets, bold, italics, code
  const inline = t => esc(t).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/(^|[^*])\*([^*]+)\*/g, "$1<i>$2</i>").replace(/`([^`]+)`/g, "<code>$1</code>");
  const out = []; let list = null, tbl = null;
  const flushT = () => { if (!tbl) return; const rows = tbl.filter(r => !/^\s*\|?\s*:?-{2,}/.test(r)).map(r => r.trim().replace(/^\||\|$/g, "").split("|").map(c => c.trim()));
    out.push(`<div class="tablewrap"><table><thead><tr>${rows[0].map(c => `<th>${inline(c)}</th>`).join("")}</tr></thead><tbody>${rows.slice(1).map(r => `<tr>${r.map(c => `<td>${inline(c)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`); tbl = null; };
  String(s || "").split(/\n/).forEach(line => {
    if (/^\s*\|.*\|\s*$/.test(line)) { if (list) { out.push(`<ul>${list.join("")}</ul>`); list = null; } (tbl = tbl || []).push(line); return; }
    flushT();
    const m = line.match(/^\s*[-*]\s+(.*)/) || line.match(/^\s*\d+\.\s+(.*)/);
    if (m) { if (!list) { list = []; } list.push(`<li>${inline(m[1])}</li>`); return; }
    if (list) { out.push(`<ul>${list.join("")}</ul>`); list = null; }
    if (line.trim()) out.push(`<p>${inline(line.replace(/^#+\s*/, ""))}</p>`);
  });
  if (list) out.push(`<ul>${list.join("")}</ul>`);
  flushT();
  return out.join("");
}
function renderChat() {
  const ds = $("#askDs").value || S.ds; const H = S.history[ds] || [];
  $("#chat").innerHTML = H.map(h => `<div class="bubble q">${esc(h.question)}</div>` + (h.pending ? `<div class="bubble a"><span class="spinner"></span>Querying Pearl's evidence…</div>` :
    `<div class="bubble a"><h5>With Pearl evidence</h5><div class="md">${md(h.answer)}</div>` +
    (h.queries && h.queries.length ? `<details><summary>${h.queries.length} evidence look-ups · $${(h.cost_usd || 0).toFixed(3)}</summary>${h.queries.map(q => `<pre>${esc(q.tool)}(${esc(JSON.stringify(q.args))})\n${esc(q.result)}</pre>`).join("")}</details>` : "") + `</div>` +
    (h.prior_answer ? `<div class="bubble p"><h5>Same model, no Pearl evidence</h5><div class="md">${md(h.prior_answer)}</div></div>` : ""))).join("");
}
$("#askDs").onchange = renderChat;
$("#askBtn").onclick = async () => {
  const q = $("#askText").value.trim(); if (!q) return;
  const ds = $("#askDs").value; S.history[ds] = S.history[ds] || [];
  const prev = S.history[ds].filter(h => !h.pending).map(h => ({question: h.question, answer: h.answer}));
  const item = {question: q, pending: true}; S.history[ds].push(item); $("#askText").value = ""; renderChat(); $("#askBtn").disabled = true;
  try { Object.assign(item, await api("/api/ask", {method: "POST", body: {dataset: ds, question: q, history: prev, compare_prior: $("#askPrior").checked, skill: $("#skillSelect").value || null}}), {pending: false}); }
  catch (e) { Object.assign(item, {pending: false, answer: "Error: " + e.message}); }
  $("#askBtn").disabled = false; renderChat();
};

/* ------------------------------------------------------------------ skills */
async function loadSkills() {
  const rows = await api("/api/skills");
  $("#skillTable tbody").innerHTML = rows.map(s => `<tr><td><b>${esc(s.key)}</b></td><td>${esc((s.created || "").replace("T", " "))}</td><td class="num">${s.n_runs}</td><td class="num">${s.n_lessons}</td>
    <td class="row end" style="margin:0"><button class="ghost" data-v="${esc(s.key)}">View</button><button class="ghost" data-r="${esc(s.key)}">Reset</button><button class="ghost" data-d="${esc(s.key)}">Delete</button></td></tr>`).join("")
    || `<tr><td colspan="5" class="muted">No skill memories yet; one is created on the first run.</td></tr>`;
  $$("[data-v]").forEach(b => b.onclick = async () => { const d = await api(`/api/skills/${b.dataset.v}`); $("#skillDetail").hidden = false;
    $("#skillDetail").textContent = `Skill memory '${d.key}'\n\nLessons by data shape:\n` + Object.entries(d.lessons).map(([k, v]) => `  ${k}\n` + v.map(l => "    - " + l).join("\n")).join("\n") +
      `\n\nTest track record:\n` + Object.entries(d.stats).map(([k, v]) => `  ${k}: run ${v.n_run}, skipped ${v.n_skip}, mean -log10 P ${(v.sum_neglogp / Math.max(1, v.n_run)).toFixed(2)}`).join("\n") +
      (Object.keys(d.investigator || {}).length ? `\n\nInvestigator lessons:\n` + Object.entries(d.investigator).map(([k, v]) => `  ${k}\n` + v.map(l => "    - " + l).join("\n")).join("\n") : ""); });
  $$("[data-r]").forEach(b => b.onclick = async () => { if (!confirm(`Reset skill memory '${b.dataset.r}'? Its stats and lessons are cleared (the history log is kept).`)) return; await api(`/api/skills/${b.dataset.r}/reset`, {method: "POST"}); loadSkills(); });
  $$("[data-d]").forEach(b => b.onclick = async () => { if (!confirm(`Delete skill memory '${b.dataset.d}' and its history? This cannot be undone.`)) return; await api(`/api/skills/${b.dataset.d}`, {method: "DELETE"}); await loadStatus(); loadSkills(); });
}
$("#newSkillBtn").onclick = async () => {
  const k = $("#newSkill").value.trim(); if (!k) return;
  try { await api("/api/skills", {method: "POST", body: {key: k}}); $("#newSkill").value = ""; await loadStatus(); $("#skillSelect").value = k; localStorageSet("pearl.skill", k); loadSkills(); }
  catch (e) { alert(e.message); }
};

/* ------------------------------------------------------------------ boot */
(async () => { await loadStatus(); await loadDatasets(); })();
