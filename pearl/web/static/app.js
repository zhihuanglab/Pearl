/* Pearl web app. Plain JS, no build step. */
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const SUP = "⁰¹²³⁴⁵⁶⁷⁸⁹";
const fmtP = p => { if (p == null) return "–"; if (p >= 1e-3) return p.toPrecision(2); const [m, e] = p.toExponential(1).split("e-"); return `${m}×10⁻${[...String(+e)].map(d => SUP[d]).join("")}`; };
const NODE = {N1_gene_to_cell: "gene to cell type", N2_cell_to_niche: "cell type to niche", N3_niche_to_phenotype: "niche to endpoint"};
const lsGet = k => { try { return localStorage.getItem(k); } catch { return null; } };
const lsSet = (k, v) => { try { localStorage.setItem(k, v); } catch {} };

async function api(path, opts = {}) {
  const body = opts.body && typeof opts.body !== "string" && !(opts.body instanceof FormData) ? JSON.stringify(opts.body) : opts.body;
  const r = await fetch(path, {headers: {"Content-Type": "application/json"}, ...opts, body});
  const txt = await r.text(); let j; try { j = JSON.parse(txt); } catch { j = txt; }
  if (!r.ok) throw new Error((j && j.detail) || txt || r.statusText);
  return j;
}

const S = {ds: null, info: null, status: null, run: null, es: null, arm: "POS", open: new Set(), chats: {}};

/* ------------------------------------------------------------ navigation */
function go(v) {
  $$(".nav button").forEach(b => b.classList.toggle("on", b.dataset.go === v));
  $$(".view").forEach(x => x.classList.toggle("on", x.id === "v-" + v));
  if (v === "results") loadResults();
  if (v === "memory") loadMemory();
  if (v === "ask") { $("#askDs").value = S.ds; renderAsk(); }
}
$$("[data-go]").forEach(b => b.onclick = e => { e.preventDefault(); go(b.dataset.go); });

/* ------------------------------------------------------------ model + memory key */
async function loadStatus() {
  S.status = await api("/api/status");
  $("#modelBadge").textContent = S.status.model;
  $("#keyDot").classList.toggle("ok", S.status.key_set);
  $("#settingsBtn").title = S.status.key_set ? `${S.status.provider}, key from ${S.status.key_source}` : "Add an API key";
  const cur = $("#skillSelect").value || lsGet("pearl.skill") || "default";
  const keys = [...new Set(["default", ...S.status.skills])];
  $("#skillSelect").innerHTML = keys.map(k => `<option ${k === cur ? "selected" : ""}>${esc(k)}</option>`).join("") + `<option value="">none (do not learn)</option>`;
}
$("#skillSelect").onchange = e => lsSet("pearl.skill", e.target.value);
$("#settingsBtn").onclick = () => {
  const s = S.status; $("#sProvider").value = s.provider; $("#sModel").value = s.model || ""; $("#sKey").value = ""; $("#sBase").value = s.base_url || "";
  $("#sStatus").textContent = s.key_set ? `A key is set (from the ${s.key_source}). Leave the field empty to keep it.` : "No key yet. The key stays in this server's memory and is never written to disk.";
  $("#settingsDlg").showModal();
};
$("#sProvider").onchange = e => { $("#sModel").value = S.status.default_models[e.target.value]; };
$("#sSave").onclick = async ev => {
  ev.preventDefault();
  try { await api("/api/settings", {method: "POST", body: {provider: $("#sProvider").value, model: $("#sModel").value || null, base_url: $("#sBase").value || null, api_key: $("#sKey").value || null}}); await loadStatus(); $("#settingsDlg").close(); }
  catch (e) { $("#sStatus").textContent = e.message; }
};

/* ------------------------------------------------------------ datasets */
async function loadDatasets(pick) {
  const list = await api("/api/datasets");
  const opts = list.map(d => `<option value="${esc(d.name)}">${esc(d.name === "AD" ? "the AD mouse brain (demo)" : d.name)}</option>`).join("");
  $("#dsSelect").innerHTML = opts; $("#askDs").innerHTML = opts;
  $("#resFilter").innerHTML = `<option value="">all</option>` + list.map(d => `<option>${esc(d.name)}</option>`).join("");
  const name = pick || lsGet("pearl.ds") || (list[0] && list[0].name);
  if (name) { $("#dsSelect").value = name; await selectDataset(name); }
}
async function selectDataset(name) {
  S.ds = name; lsSet("pearl.ds", name); $("#dsInfo").innerHTML = `<span class="spin"></span>Loading ${esc(name)}`;
  try { S.info = await api(`/api/datasets/${encodeURIComponent(name)}`); }
  catch (e) { $("#dsInfo").innerHTML = `<span class="msg err">${esc(e.message)}</span>`; return; }
  const d = S.info;
  const ep = {A: "a niche", B: `${d.phenotype_up} versus ${d.phenotype_down}`, C: "age or time", S: "species"}[d.task];
  $("#dsName").textContent = d.name === "AD" ? "AD mouse brain, STARmap PLUS" : d.name;
  $("#dsInfo").textContent = `${d.n_obs.toLocaleString()} ${d.resolution === "spot" ? "spots" : "cells"}, ${d.n_genes.toLocaleString()} genes, ${d.n_units} ${d.n_units === 1 ? "unit" : "units"}. The endpoint is ${ep}. Pearl has stored evidence for ${d.library_genes.length} genes here.`;
  $("#dsLabels").innerHTML = `<b>Cell types</b> ${d.cell_types.map(c => `<span class="lab">${esc(c)}</span>`).join("")}<br><b>${d.task === "S" ? "Species" : "Niches"}</b> ${d.niches.map(c => `<span class="lab">${esc(c)}</span>`).join("")}`;
  $("#ctlNames").textContent = d.controls.length ? `(${d.controls.join(", ")})` : "";
  const ex = d.examples || [];
  $("#examples").innerHTML = ex.map((h, i) => `<button class="ex ${i === 0 ? "featured" : ""}" data-i="${i}"><span class="t">${esc(h.text)}</span><span class="n">${esc(h.note || "")}</span></button>`).join("")
    || `<p class="quiet">Write a sentence that names one gene and where you expect it to matter.</p>`;
  $$("#examples .ex").forEach(b => b.onclick = () => { $("#hypText").value = ex[+b.dataset.i].text; $("#hypText").focus(); });
}
$("#dsSelect").onchange = e => selectDataset(e.target.value);

/* add a dataset */
let INSPECT = null;
$("#addDsBtn").onclick = () => { $("#dsMap").hidden = true; $("#dsSave").disabled = true; $("#dsMsg").textContent = ""; $("#dsDlg").showModal(); };
$("#dsFile").onchange = async e => {
  const f = e.target.files[0]; if (!f) return;
  $("#dsMsg").innerHTML = `<span class="spin"></span>Uploading ${esc(f.name)}`;
  const fd = new FormData(); fd.append("file", f);
  try { const r = await fetch("/api/datasets/upload", {method: "POST", body: fd}); const j = await r.json(); if (!r.ok) throw new Error(j.detail); $("#dsPath").value = j.path; await inspect(); }
  catch (err) { $("#dsMsg").innerHTML = `<span class="msg err">${esc(err.message)}</span>`; }
};
$("#dsInspect").onclick = () => inspect();
async function inspect() {
  $("#dsMsg").innerHTML = `<span class="spin"></span>Reading obs columns`;
  try { INSPECT = await api("/api/datasets/inspect", {method: "POST", body: {path: $("#dsPath").value}}); }
  catch (e) { $("#dsMsg").innerHTML = `<span class="msg err">${esc(e.message)}</span>`; return; }
  const I = INSPECT, cols = I.obs.map(c => c.name);
  const sel = (k, label, guess, opt = true, list = cols) => `<label>${label}<select data-k="${k}">${opt ? `<option value="">none</option>` : ""}${list.map(c => `<option ${c === guess ? "selected" : ""}>${esc(c)}</option>`).join("")}</select></label>`;
  $("#dsShape").textContent = `${I.n_obs.toLocaleString()} cells and ${I.n_vars.toLocaleString()} genes. obsm: ${I.obsm.join(", ") || "none"}. Layers: ${I.layers.join(", ") || "none"}.`;
  const name = I.path.split("/").pop().replace(".h5ad", "").replace(/[^A-Za-z0-9_-]/g, "_").slice(0, 40);
  $("#dsFields").innerHTML = `<label>Name<input data-k="name" value="${esc(name)}"></label>` +
    sel("cell_type", "Cell type", I.guess.cell_type, false) + sel("niche", "Niche or compartment", I.guess.niche) +
    sel("unit", "Replicate (patient, animal)", I.guess.unit) + sel("section", "Tissue section", I.guess.section) +
    sel("group", "Phenotype group", I.guess.group) +
    `<label>Phenotype level expected higher<input data-k="phenotype_up" placeholder="disease"></label><label>Reference level<input data-k="phenotype_down" placeholder="control"></label>` +
    sel("time", "Age or time (numeric)", I.guess.time) + sel("species", "Species (cross-species)", null) + sel("batch", "Batch covariate", null) +
    sel("spatial_key", "Coordinates (obsm)", I.obsm.includes("spatial") ? "spatial" : null, true, I.obsm) +
    sel("counts_layer", "Raw counts layer", I.layers.includes("counts") ? "counts" : null, true, I.layers) +
    `<label>Cells per replicate (cap)<input data-k="max_cells_per_unit" type="number" placeholder="all"></label><label>Description<input data-k="description" placeholder="optional"></label>`;
  $("#dsMap").hidden = false; $("#dsSave").disabled = false; $("#dsMsg").textContent = "";
}
$("#dsSave").onclick = async () => {
  const m = {}; $$("#dsFields [data-k]").forEach(el => { if (el.value) m[el.dataset.k] = el.value; });
  const name = m.name; delete m.name; if (!m.spatial_key) m.spatial_key = null;
  $("#dsMsg").innerHTML = `<span class="spin"></span>Loading the dataset. Large files can take a minute.`; $("#dsSave").disabled = true;
  try { await api("/api/datasets/register", {method: "POST", body: {name, path: INSPECT.path, mapping: m}}); $("#dsDlg").close(); await loadDatasets(name); }
  catch (e) { $("#dsMsg").innerHTML = `<span class="msg err">${esc(e.message)}</span>`; $("#dsSave").disabled = false; }
};

/* ------------------------------------------------------------ verify */
$("#runBtn").onclick = async () => {
  const text = $("#hypText").value.trim();
  if (!text) { $("#runMsg").innerHTML = `<span class="msg err">Write a hypothesis first: one gene and where you expect it to matter.</span>`; $("#hypText").focus(); return; }
  $("#runBtn").disabled = true; $("#runMsg").innerHTML = `<span class="spin"></span>Starting`;
  try {
    const r = await api("/api/runs", {method: "POST", body: {dataset: S.ds, text, controls: $("#controls").checked, iterations: +$("#iters").value || 5, skill: $("#skillSelect").value || null}});
    $("#runMsg").textContent = ""; live(r.run_id, text);
  } catch (e) { $("#runMsg").innerHTML = `<span class="msg err">${esc(e.message)}</span>`; $("#runBtn").disabled = false; }
};
$("#hypText").addEventListener("keydown", e => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) $("#runBtn").click(); });
$("#newBtn").onclick = () => { if (S.es) S.es.close(); $("#stage").hidden = true; $("#composer").hidden = false; $("#runBtn").disabled = false; window.scrollTo({top: 0}); };

function fresh(id, text) { return {id, text, arms: {}, order: [], hyp: null, status: "running", final: null, log: []}; }
function arm(R, a) { if (!R.arms[a]) { R.arms[a] = {chains: {}, order: [], endpoint: "", done: null, nodes: null}; R.order.push(a); } return R.arms[a]; }
function reduce(R, e) {
  const A = e.arm ? arm(R, e.arm) : null;
  switch (e.event) {
    case "parsed": R.hyp = {gene: e.gene, direction: e.direction, niche: e.niche, text: e.text}; break;
    case "run_start": R.hyp = e.hypothesis; R.dataset = e.dataset; R.cfg = e.config; R.llm = e.llm; R.planned = e.arms_planned; break;
    case "arm_start": A.endpoint = e.endpoint; A.nodes = e.chain_nodes; break;
    case "chain_start": A.chains[e.chain] = {i: e.chain, cell_type: e.cell_type, niche: e.niche, reasoning: e.reasoning, nodes: {}, rounds: [], live: true}; A.order.push(e.chain); break;
    case "node_start": A.chains[e.chain].nodes[e.node] = {tests: [], p: null, live: true}; break;
    case "plan": A.chains[e.chain].rounds.push({node: e.node, round: e.round, reasoning: e.reasoning}); break;
    case "test": { const n = A.chains[e.chain].nodes[e.node]; n.tests.push(e); if (e.p_node != null) n.p = e.p_node; break; }
    case "node_done": Object.assign(A.chains[e.chain].nodes[e.node], {p: e.p_node, live: false}); break;
    case "chain_done": Object.assign(A.chains[e.chain], {CES: e.CES, abandoned: e.abandoned, weakest: e.weakest_node, live: false}); break;
    case "arm_done": A.done = e; break;
    case "run_done": R.final = e; R.status = "done"; break;
    case "error": R.status = "error"; R.error = e.message; break;
  }
  R.log.push(e);
}
function showStage() { $("#composer").hidden = true; $("#stage").hidden = false; window.scrollTo({top: 0}); }
function live(id, text) {
  if (S.es) S.es.close();
  S.run = fresh(id, text); S.arm = "POS"; S.open = new Set(); showStage(); render();
  const es = new EventSource(`/api/runs/${id}/events`); S.es = es; let queued = false;
  es.onmessage = m => {
    const e = JSON.parse(m.data);
    if (e.event === "stream_end") { es.close(); $("#runBtn").disabled = false; loadStatus(); render(); return; }
    reduce(S.run, e);
    if (!queued) { queued = true; requestAnimationFrame(() => { queued = false; render(); }); }
  };
  es.onerror = () => { es.close(); $("#runBtn").disabled = false; };
}
async function openSaved(id) {
  const r = await api(`/api/runs/${id}`);
  S.run = fresh(id, r.result && r.result.hypothesis.text); S.arm = "POS"; S.open = new Set();
  (r.events || []).forEach(e => reduce(S.run, e)); S.run.status = r.status;
  if (r.result && !S.run.final) S.run.final = {CES: r.result.CES, margin: r.result.margin, cost_usd: r.result.cost_usd};
  go("verify"); showStage(); render();
}

/* ------------------------------------------------------------ drawing a run */
const mix = (a, b, x) => `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * x)).join(",")})`;
function threadStyle(p) {
  if (p == null) return "";
  const x = Math.max(0, Math.min(1, -Math.log10(Math.max(p, 1e-10)) / 3));
  return `background:${mix([207, 216, 224], [11, 111, 113], x)};height:${(2 + 4 * x).toFixed(1)}px`;
}
function render() {
  const R = S.run; if (!R) return;
  const h = R.hyp;
  $("#quote").textContent = R.text || (h && h.text) || (h ? `${h.gene} ${h.direction}` : "");
  $("#parsed").innerHTML = h ? `Pearl read this as <span class="lab"><i>${esc(h.gene)}</i> ${h.direction === "down" ? "down" : "up"}</span>` +
    (h.niche ? ` with the endpoint <span class="lab">${esc(h.niche)}</span>` : (R.arms.POS && R.arms.POS.endpoint ? ` with the endpoint ${esc(R.arms.POS.endpoint.replace(/ \(.*$/, ""))}` : "")) +
    (R.llm ? `, using ${esc(R.llm.model)}.` : ".") : `<span class="spin"></span>Reading your hypothesis`;
  const pos = R.arms.POS, doneC = pos ? Object.values(pos.chains).filter(c => c.CES != null) : [];
  $("#kCES").textContent = R.final ? R.final.CES.toFixed(2) : doneC.length ? Math.max(...doneC.map(c => c.CES)).toFixed(2) : "–";
  $("#kMargin").textContent = R.final && R.final.margin != null ? (R.final.margin >= 0 ? "+" : "") + R.final.margin.toFixed(2)
    : R.planned && R.planned.length > 1 ? "after the controls" : "controls not run";
  $("#kCost").textContent = R.final ? `$${R.final.cost_usd.toFixed(2)}` : "running";
  $("#kStatus").innerHTML = R.status === "running" ? `<span class="spin"></span>${esc(step(R))}` : R.status === "error" ? `<span class="msg err">${esc(R.error || "error")}</span>` : "finished";
  $("#dlBtn").hidden = R.status !== "done"; $("#dlBtn").onclick = () => { location.href = `/api/runs/${R.id}/download`; };
  $("#armTabs").innerHTML = R.order.length > 1 ? R.order.map(a => `<button class="armtab ${a === S.arm ? "on" : ""}" data-a="${a}">${a === "POS" ? "Real data" : esc(a.replace("NC_", "Control: "))}${R.arms[a].done ? ` ${R.arms[a].done.CES.toFixed(2)}` : ""}</button>`).join("") : "";
  $$(".armtab").forEach(b => b.onclick = () => { S.arm = b.dataset.a; render(); });
  spark(R); strands(R); notebook(R);
}
function step(R) {
  const a = R.order[R.order.length - 1]; const A = R.arms[a];
  if (!A || !A.order.length) return R.hyp ? "proposing the first chain" : "reading the hypothesis";
  const c = A.chains[A.order[A.order.length - 1]]; const lv = Object.entries(c.nodes).find(([, n]) => n.live);
  return `${a === "POS" ? "" : a.replace("NC_", "control ") + ", "}iteration ${c.i}` + (lv ? `, testing ${NODE[lv[0]]}` : c.live ? ", choosing tests" : "");
}
function spark(R) {
  const A = R.arms[S.arm]; const T = (R.cfg && R.cfg.iterations) || 5;
  if (!A) { $("#spark").innerHTML = ""; return; }
  const W = 620, H = 96, ml = 30, mr = 10, mt = 10, mb = 22;
  const vals = []; for (let t = 1; t <= T; t++) { const c = A.chains[t]; vals.push(c && c.CES != null ? c.CES : null); }
  const ymax = Math.max(2, Math.ceil(Math.max(0, ...vals.filter(v => v != null)) + .2));
  const x = t => ml + (W - ml - mr) * (t - 1) / Math.max(1, T - 1), y = v => mt + (H - mt - mb) * (1 - v / ymax);
  let best = null; const pts = []; let dots = "";
  let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${W}px" role="img" aria-label="Best chain score so far by iteration">`;
  [0, ymax].forEach(v => s += `<line x1="${ml}" x2="${W - mr}" y1="${y(v)}" y2="${y(v)}" stroke="#edf1f4"/><text x="${ml - 6}" y="${y(v) + 4}" text-anchor="end">${v}</text>`);
  for (let t = 1; t <= T; t++) {
    s += `<text x="${x(t)}" y="${H - 5}" text-anchor="middle">${t}</text>`;
    const v = vals[t - 1]; if (v == null) continue;
    best = best == null ? v : Math.max(best, v); pts.push([x(t), y(best)]);
    const c = A.chains[t];
    dots += `<circle cx="${x(t)}" cy="${y(v)}" r="4.5" fill="${c.abandoned ? "#fff" : "#6b5ca5"}" stroke="#6b5ca5" stroke-width="1.5"><title>Iteration ${t}: ${esc(c.cell_type)}, CES ${v.toFixed(2)}${c.abandoned ? " (stopped early)" : ""}</title></circle>`;
  }
  if (pts.length) s += `<polyline points="${pts.map(p => p.join(",")).join(" ")}" fill="none" stroke="#0b6f71" stroke-width="2.5" stroke-linejoin="round"/>`;
  $("#spark").innerHTML = s + dots + `</svg><p class="quiet small" style="margin:0">Line: best score so far. Dots: each chain's score, hollow when the chain was stopped early.</p>`;
}
function bead([kind, name], dim) { return `<span class="bead ${kind} ${dim ? "dim" : ""}"><span class="orb"></span><span class="nm">${esc(name).replace(/_/g, "_<wbr>")}</span></span>`; }
function strands(R) {
  const A = R.arms[S.arm]; if (!A) { $("#strands").innerHTML = `<p class="quiet"><span class="spin"></span>Waiting for the first chain</p>`; return; }
  const done = Object.values(A.chains).filter(c => c.CES != null);
  const bestI = done.length ? done.reduce((a, b) => (b.CES > a.CES ? b : a)).i : null;
  const nodes = A.nodes || ["N1_gene_to_cell", "N2_cell_to_niche"]; const gene = (R.hyp || {}).gene || "gene";
  const endLab = (A.endpoint || "").replace(/^the (niche|organ\/compartment) /, "").replace(/ \(.*$/, "").replace(/'/g, "");
  const order = A.order.slice().reverse(); if (bestI != null) { order.splice(order.indexOf(bestI), 1); order.unshift(bestI); }
  $("#strands").innerHTML = order.map(i => {
    const c = A.chains[i], key = S.arm + i, open = S.open.has(key);
    const beads = [["gene", gene], ["", c.cell_type], ["", c.niche]]; if (nodes.length > 2) beads.push(["end", endLab.length > 26 ? endLab.slice(0, 26) + "…" : endLab]);
    let th = bead(beads[0], false);
    nodes.forEach((n, k) => {
      const nd = c.nodes[n]; const reached = !!nd;
      const cls = !reached ? (c.live ? "" : "cut") : nd.live ? "live" : (c.weakest === n && !c.abandoned ? "weakest" : "");
      const lab = !reached ? (c.live ? "" : "not reached") : nd.live ? (nd.p != null ? `P ${fmtP(nd.p)} so far` : "testing") : `P ${fmtP(nd.p)}`;
      th += `<span class="link ${cls}"><span class="ln" style="${reached && !nd.live ? threadStyle(nd.p) : ""}"></span><span class="p">${lab}</span></span>` + bead(beads[k + 1], !reached && !c.live);
    });
    const sc = c.CES == null ? `<b>…</b><span>testing</span>` : `<b>${c.CES.toFixed(2)}</b><span>${c.abandoned ? "stopped early" : i === bestI ? "best chain" : "CES"}</span>`;
    let det = "";
    if (open) det = `<div class="tests">` + nodes.filter(n => c.nodes[n]).map(n => {
      const nd = c.nodes[n];
      return `<h4>${esc(NODE[n])}, node P ${fmtP(nd.p)}</h4>` + c.rounds.filter(r => r.node === n).map(r => `<p class="round">Round ${r.round}: ${esc(r.reasoning)}</p>`).join("") +
        `<div class="twrap"><table><thead><tr><th>Test</th><th>What it compared</th><th class="n">P</th><th>Why the agent chose it</th></tr></thead><tbody>` +
        nd.tests.map(t => `<tr><td>${esc(t.tool.replace(/_/g, " "))}</td><td>${esc(t.test || "")}</td>` + (t.skipped ? `<td class="skip" colspan="2">not run: ${esc(t.note)}</td>` : `<td class="n">${fmtP(t.p)}</td><td>${esc(t.why || "")}</td>`) + `</tr>`).join("") + `</tbody></table></div>`;
    }).join("") + `</div>`;
    return `<div class="strand ${i === bestI ? "best" : ""}" data-k="${key}"><div class="it">${sc}</div><div class="thread">${th}</div>` +
      (c.reasoning ? `<p class="why ${open ? "full" : ""}"><b>Iteration ${i}.</b> ${esc(c.reasoning)}</p>` : "") + det + `</div>`;
  }).join("") || `<p class="quiet"><span class="spin"></span>The agent is choosing the first chain</p>`;
  $$(".strand").forEach(el => el.onclick = ev => { if (ev.target.closest(".tests")) return; const k = el.dataset.k; S.open.has(k) ? S.open.delete(k) : S.open.add(k); render(); });
}
function notebook(R) {
  const out = []; let cur = null;
  const push = html => { if (cur) cur.body.push(html); else out.push({h: "", body: [html]}); };
  for (const e of R.log) {
    const armTag = e.arm && e.arm !== "POS" ? `<span class="arm">${esc(e.arm.replace("NC_", "Control "))}, </span>` : "";
    switch (e.event) {
      case "parsing": push(`<p><span class="spin"></span>Reading the hypothesis</p>`); break;
      case "parsed": out.length && out[out.length - 1].body[0].includes("Reading the hypothesis") && out.pop(); push(`<p>Target: <b><i>${esc(e.gene)}</i></b> ${esc(e.direction)}${e.niche ? `, endpoint ${esc(e.niche)}` : ""}.</p>`); break;
      case "chain_start": cur = {h: `<h5>${armTag}Iteration ${e.chain}: ${esc(e.cell_type)} in ${esc(e.niche)}</h5>`, body: []}; out.push(cur); if (e.reasoning) cur.body.push(`<p>${esc(e.reasoning)}</p>`); break;
      case "plan": push(`<p><i>${esc(NODE[e.node])}, round ${e.round}.</i> ${esc(e.reasoning)}</p>`); break;
      case "test": push(`<div class="t"><b>${esc(e.tool.replace(/_/g, " "))}</b><span>${e.skipped ? "not run" : "P " + fmtP(e.p)}</span></div>`); break;
      case "abandon": push(`<p class="warn">Stopped here: this node (P ${fmtP(e.p_node)}) is already weaker than the best chain (P ${fmtP(e.best_p)}).</p>`); break;
      case "chain_done": push(`<p><b>Chain score ${e.CES.toFixed(2)}.</b> Weakest link: ${esc(NODE[e.weakest_node])}.</p>`); cur = null; break;
      case "lessons": out.push({h: "<h5>Saved to memory</h5>", body: e.lessons.map(l => `<p class="lesson">${esc(l)}</p>`)}); break;
      case "run_done": out.push({h: "<h5>Finished</h5>", body: [`<p>CES ${e.CES.toFixed(2)} for ${esc((e.best_chain || "no chain").replace("->", " in "))}${e.margin != null ? `, ${e.margin >= 0 ? "+" : ""}${e.margin.toFixed(2)} over the best control` : ""}. Cost $${e.cost_usd.toFixed(2)}.</p>`]}); break;
      case "warning": case "error": push(`<p class="warn">${esc(e.message)}</p>`); break;
    }
  }
  const el = $("#notebook"), atEnd = el.scrollTop + el.clientHeight >= el.scrollHeight - 40;
  el.innerHTML = out.map(o => `<div class="ent">${o.h}${o.body.join("")}</div>`).join("") || `<p class="quiet">The agent's reasoning and every test appear here as it works.</p>`;
  if (atEnd) el.scrollTop = el.scrollHeight;
}

/* ------------------------------------------------------------ results */
async function loadResults() {
  const ds = $("#resFilter").value;
  const r = await api("/api/runs" + (ds ? `?dataset=${encodeURIComponent(ds)}` : ""));
  const lv = r.running.map(x => `<div class="r" data-live="${x.run_id}"><div class="h"><span class="spin"></span>${esc(x.gene || "A hypothesis")} is running</div><div class="m">${esc(x.dataset)}, started ${esc(x.created.replace("T", " "))}</div></div>`).join("");
  $("#resList").innerHTML = lv + r.saved.map(x => `<div class="r" data-id="${x.run_id}"><div class="h"><i>${esc(x.gene)}</i> ${esc(x.direction)}, best chain ${esc((x.best_chain || "none").replace("->", " in "))}</div>
    <div class="s">${x.CES.toFixed(2)}<small>${x.margin == null ? "no controls" : (x.margin >= 0 ? "+" : "") + x.margin.toFixed(2) + " margin"}</small></div>
    <div class="m">${esc(x.dataset)}, ${esc(x.created.replace("T", " "))}, ${esc(x.model)}. <a href="/api/runs/${x.run_id}/download" onclick="event.stopPropagation()">Download JSON</a></div></div>`).join("")
    || (lv ? "" : `<p class="quiet">No results yet. Verify a hypothesis and it is kept here.</p>`);
  $$("#resList [data-id]").forEach(el => el.onclick = () => openSaved(el.dataset.id));
  $$("#resList [data-live]").forEach(el => el.onclick = () => { go("verify"); live(el.dataset.live); });
}
$("#resFilter").onchange = loadResults;

/* ------------------------------------------------------------ ask */
function md(s) {
  const inline = t => esc(t).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/(^|[^*])\*([^*]+)\*/g, "$1<i>$2</i>").replace(/`([^`]+)`/g, "<code>$1</code>");
  const out = []; let list = null, tbl = null;
  const flushT = () => { if (!tbl) return; const rows = tbl.filter(r => !/^\s*\|?\s*:?-{2,}/.test(r)).map(r => r.trim().replace(/^\||\|$/g, "").split("|").map(c => c.trim()));
    out.push(`<div class="twrap"><table><thead><tr>${rows[0].map(c => `<th>${inline(c)}</th>`).join("")}</tr></thead><tbody>${rows.slice(1).map(r => `<tr>${r.map(c => `<td>${inline(c)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`); tbl = null; };
  String(s || "").split(/\n/).forEach(line => {
    if (/^\s*\|.*\|\s*$/.test(line)) { if (list) { out.push(`<ul>${list.join("")}</ul>`); list = null; } (tbl = tbl || []).push(line); return; }
    flushT();
    const m = line.match(/^\s*[-*]\s+(.*)/) || line.match(/^\s*\d+\.\s+(.*)/);
    if (m) { (list = list || []).push(`<li>${inline(m[1])}</li>`); return; }
    if (list) { out.push(`<ul>${list.join("")}</ul>`); list = null; }
    if (line.trim()) out.push(`<p>${inline(line.replace(/^#+\s*/, ""))}</p>`);
  });
  if (list) out.push(`<ul>${list.join("")}</ul>`); flushT();
  return out.join("");
}
async function renderAsk() {
  const ds = $("#askDs").value || S.ds;
  let info = S.info && S.info.name === ds ? S.info : null;
  if (!info) { try { info = await api(`/api/datasets/${encodeURIComponent(ds)}`); } catch { info = {followups: {}}; } }
  const H = S.chats[ds] || [];
  $("#askExamples").innerHTML = H.length ? "" : Object.entries(info.followups || {}).map(([g, qs]) => `<div><h3>${esc(g)}</h3>${qs.map(q => `<button class="ex" data-q="${esc(q)}"><span class="t">${esc(q)}</span></button>`).join("")}</div>`).join("");
  $$("#askExamples .ex").forEach(b => b.onclick = () => { $("#askText").value = b.dataset.q; $("#askText").focus(); });
  $("#chat").innerHTML = H.map(h => `<div class="q">${esc(h.question)}</div>` + (h.pending ? `<div class="a"><span class="spin"></span>Looking up Pearl's stored evidence</div>` :
    `<div class="a"><h4>With Pearl's evidence</h4><div class="md">${md(h.answer)}</div>` +
    (h.queries && h.queries.length ? `<details><summary>${h.queries.length} look-ups in the evidence library, $${(h.cost_usd || 0).toFixed(3)}</summary>${h.queries.map(q => `<pre>${esc(q.tool)}(${esc(JSON.stringify(q.args))})\n${esc(q.result)}</pre>`).join("")}</details>` : "") + `</div>` +
    (h.prior_answer ? `<div class="a prior"><h4>Same model, without Pearl's evidence</h4><div class="md">${md(h.prior_answer)}</div></div>` : ""))).join("");
}
$("#askDs").onchange = renderAsk;
$("#askBtn").onclick = async () => {
  const q = $("#askText").value.trim(); if (!q) return;
  const ds = $("#askDs").value; const H = S.chats[ds] = S.chats[ds] || [];
  const prev = H.filter(h => !h.pending).map(h => ({question: h.question, answer: h.answer}));
  const item = {question: q, pending: true}; H.push(item); $("#askText").value = ""; renderAsk(); $("#askBtn").disabled = true;
  try { Object.assign(item, await api("/api/ask", {method: "POST", body: {dataset: ds, question: q, history: prev, compare_prior: $("#askPrior").checked, skill: $("#skillSelect").value || null}}), {pending: false}); }
  catch (e) { Object.assign(item, {pending: false, answer: e.message}); }
  $("#askBtn").disabled = false; renderAsk();
};

/* ------------------------------------------------------------ memory */
async function loadMemory() {
  const rows = await api("/api/skills");
  $("#memList").innerHTML = rows.map(s => `<div class="m"><div><b>${esc(s.key)}</b><div class="quiet small">Created ${esc((s.created || "").replace("T", " "))}. ${s.n_runs} tests recorded, ${s.n_lessons} lessons.</div></div>
    <div class="acts"><button class="textbtn" data-v="${esc(s.key)}">Open</button><button class="textbtn" data-r="${esc(s.key)}">Clear</button><button class="textbtn" data-d="${esc(s.key)}">Delete</button></div></div>`).join("")
    || `<p class="quiet">No memory keys yet. The first run creates the one selected at the top right.</p>`;
  $$("[data-v]").forEach(b => b.onclick = async () => { const d = await api(`/api/skills/${b.dataset.v}`); $("#skillDetail").hidden = false;
    $("#skillDetail").textContent = `Memory key "${d.key}"\n\nLessons\n` + (Object.entries(d.lessons).map(([k, v]) => `  ${k.replace(/\|/g, ", ")}\n` + v.map(l => "    " + l).join("\n")).join("\n") || "  none yet") +
      `\n\nTest record (times run, mean −log10 P)\n` + (Object.entries(d.stats).map(([k, v]) => `  ${k.split("|").slice(2).join(", ")}: ${v.n_run}, ${(v.sum_neglogp / Math.max(1, v.n_run)).toFixed(2)}`).join("\n") || "  none yet") +
      (Object.keys(d.investigator || {}).length ? `\n\nWhat the investigator learnt\n` + Object.entries(d.investigator).map(([k, v]) => `  ${k}\n` + v.map(l => "    " + l).join("\n")).join("\n") : ""); });
  $$("[data-r]").forEach(b => b.onclick = async () => { if (!confirm(`Clear memory key "${b.dataset.r}"? Its lessons and test record are removed; the history log is kept.`)) return; await api(`/api/skills/${b.dataset.r}/reset`, {method: "POST"}); loadMemory(); });
  $$("[data-d]").forEach(b => b.onclick = async () => { if (!confirm(`Delete memory key "${b.dataset.d}" and its history? This cannot be undone.`)) return; await api(`/api/skills/${b.dataset.d}`, {method: "DELETE"}); await loadStatus(); loadMemory(); });
}
$("#newSkillBtn").onclick = async () => {
  const k = $("#newSkill").value.trim(); if (!k) return;
  try { await api("/api/skills", {method: "POST", body: {key: k}}); $("#newSkill").value = ""; await loadStatus(); $("#skillSelect").value = k; lsSet("pearl.skill", k); loadMemory(); }
  catch (e) { alert(e.message); }
};

(async () => { await loadStatus(); await loadDatasets(); })();
