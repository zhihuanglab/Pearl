"""Pearl: verify a hypothesis by searching for its hidden evidence chain and testing every link.

Per hypothesis, for t = 1..T iterations:
  1. the agent proposes ONE chain (cell type -> niche) from biology, the labels that exist in the dataset (no counts, no
     expression values), its earlier iterations on this hypothesis and the skill memory;
  2. the chain is tested node by node (N1 gene -> cell type, N2 cell type -> niche, N3 niche -> phenotype/time/species).
     Inside a node the agent chooses tests and comparison objects over up to 3 rounds (3-6 tests per node); every executed
     test counts, failures included;
  3. node p  = harmonic mean p (Wilson 2019) of all executed tests at the node (p floored at 1e-10)
     chain p = max node p (intersection-union test: the weakest link decides)
     a chain is abandoned as soon as one node is weaker than the best chain so far.
CES (chain evidence score) = -log10 of the best chain p over the T iterations.
"""
from __future__ import annotations

import hashlib
import json
import time
import uuid
import zlib
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from . import tools as T
from .controls import controls_for
from .data import PearlDataset, gene_vec, in_celltype, to_json
from .llm import PearlLLMError, parse_json

P_FLOOR = 1e-10
FEATURE_TOOLS = ("unit_feature_vs_phenotype", "unit_feature_vs_time", "feature_vs_phenotype_adjusted", "feature_vs_time_adjusted")


def hmp(ps):
    p = np.maximum(np.asarray(ps, float), P_FLOOR)
    return float(min(1.0, len(p) / np.sum(1 / p)))


# ----------------------------------------------------------------------------- inputs and settings

@dataclass
class PearlHypothesis:
    """gene + direction (+ the endpoint niche for a niche-endpoint dataset). The cell type and niche are found by Pearl."""
    gene: str
    direction: str = "up"                 # 'up' | 'down' (| 'change')
    niche: str | None = None              # task A: the niche/compartment endpoint, e.g. 'plaque_adjacent'
    text: str | None = None               # the hypothesis as the user wrote it (kept for the record)
    id: str | None = None
    outcome: str | None = None

    def __post_init__(self):
        if self.direction not in ("up", "down", "change"): raise ValueError("direction must be 'up', 'down' or 'change'")
        self.id = self.id or f"{self.gene}_{self.direction}" + (f"_{self.niche}" if self.niche else "")


@dataclass
class PearlConfig:
    iterations: int = 5          # T: chains tried per hypothesis
    max_rounds: int = 3          # planning rounds per node
    min_tests: int = 3           # executed tests per node (lower bound, topped up with defaults)
    max_tests: int = 6           # hard cap per node
    seed: int | None = None      # default: derived from the gene name


# ----------------------------------------------------------------------------- dataset views shown to the agent

def endpoint_text(d, c):
    if d.task == "A":
        kind = d.meta.get("compartment_kind") or ("organ/compartment" if d.resolution == "sc" else "niche")
        if not c.get("niche"): return f"a {kind} to be discovered: in which {kind} does this gene's cell state live? (direction {c['direction']} there)"
        return f"the {kind} '{c['niche']}' (claimed direction: {c['direction']} in that {kind})"
    if d.task == "B":
        return f"phenotype {d.meta['phenotype_up']} vs {d.meta['phenotype_down']} across units (claimed direction '{c['direction']}' = higher in {d.meta['phenotype_up']})"
    if d.task == "S":
        sps = d.niches; cl = c.get("species_claim")
        tail = (f" — this chain claims: {'CONSERVED across species' if cl == 'conserved' else 'DIVERGENT in ' + str(cl)}" if cl else "")
        return (f"SPECIES: is this gene's developmental program in its cell type conserved across {', '.join(sps)}, or divergent in one species? "
                f"(claimed direction over development: {c['direction']}; individuals are the units){tail}")
    return f"{'a non-monotone course over' if d.meta.get('time_kind') == 'nonmonotone' else 'monotone change with'} time/age across units (direction {c['direction']})"


def vocab_text(d):
    obs = d.obs
    lines = [f"resolution: {d.resolution}", "cell-type labels present: " + ", ".join(d.cell_types),
             ("species present: " if d.task == "S" else "niche labels present: ") + ", ".join(d.niches)]
    if d.resolution == "spot": lines.append("spot data: cell_type = dominant deconvolved type; proportion columns exist for: " + ", ".join(d.props.columns))
    if d.meta.get("niche_notes"): lines.append("niche notes: " + d.meta["niche_notes"])
    if "group" in obs.columns: lines.append("phenotype groups present: " + ", ".join(sorted(map(str, obs.group.unique()))))
    if "time" in obs.columns: lines.append(f"a time/age covariate exists; kind: {d.meta.get('time_kind') or 'monotone'}")
    if "batch" in obs.columns: lines.append("covariate column available: 'batch'")
    if "cell_type_L2" in obs.columns:
        lines.append("L2 subtype labels per cell type: " + "; ".join(
            f"{ct}: " + ", ".join(sorted(map(str, obs.cell_type_L2[obs.cell_type == ct].unique()))[:8]) for ct in sorted(obs.cell_type.unique())))
    return "\n".join(lines)


def shape_qc(d, ct, ni):
    inX = in_celltype(d, ct)
    if d.task == "S":
        per = pd.Series(inX).groupby(d.obs.niche.values).sum()
        ok = bool(inX.sum() >= 30 and ((per >= 30).sum() >= 2 if ni == "conserved" else (per.get(ni, 0) >= 30 and (per >= 30).sum() >= 2)))
        return dict(n_celltype=int(inX.sum()), ok=ok)
    inN = (d.obs.niche == ni).values
    return dict(n_celltype=int(inX.sum()), n_niche=int(inN.sum()), n_ct_in_niche=int((inX & inN).sum()),
                ok=bool(inX.sum() >= 30 and inN.sum() >= 30 and (inX & inN).sum() >= 10))


def node_text(d, c):
    q = shape_qc(d, c["cell_type"], c["niche"])
    return (f"chain under test: {c['gene']} -> {c['cell_type']} -> {c['niche']}\n"
            f"gene on panel: yes; cell type present: yes; cell type present in niche: {'yes' if q.get('ok') else 'too few'}")


# ----------------------------------------------------------------------------- prompts

SCORING = """HOW YOUR WORK IS SCORED (read this before choosing anything)
* Each test returns a p-value. Every test you run counts, failures included; nothing can be removed.
* Node score = the HARMONIC MEAN p-value of ALL tests run at that node (smaller = stronger). Repeating near-identical tests does not
  help; an off-target test that comes back null (p ~ 0.5) weakens the node. Each node has its own budget ({MIN}-{MAX} tests); you may stop early.
* Chain score = the WEAKEST node (the largest node p): a chain is only as strong as its weakest link.
* Hypothesis score (CES) = -log10 of the BEST chain's p over all iterations. You get {T} iterations, ONE chain each.
  A chain whose node is already weaker than the best chain so far is abandoned (it can no longer win), so spend early iterations on
  your most plausible hypothesis and use later ones to refine it or test a genuinely different mechanism."""

RULES = """RULES (adaptive choice is allowed, accounting is strict)
* Every applicable test you propose WILL be executed and its p-value enters this node's harmonic-mean p — including failures. Results cannot be removed. Propose tests you expect to be informative for THIS hypothesis; fishing is costly.
* Round 1: propose at least {MIN} tests including >= 1 gene-involving test. Later rounds: 0-3 more, or "stop": true. Hard cap {MAX} executed tests per node.
* Aim for the strongest HONEST evidence for the mechanism: prefer explanations that DISTINGUISH it from alternatives (state vs abundance; niche-specific vs everywhere; this cell type vs others).
* Choose comparison objects deliberately (reference cell types, alternative regions as region_out, thresholds, features). Use only labels from the vocabulary.
* EACH EXPLANATION (tool; for per-unit feature tools each feature) RUNS AT MOST ONCE PER NODE — choose its comparison objects carefully the first time. Re-running a tool with different parameters is refused. Applicability (too few cells/units, wrong resolution) is checked before running and does not count.
* Output ONLY JSON: {{"reasoning": "<2-4 sentences>", "tests": [{{"tool": "<name>", "params": {{...}}, "why": "<1 sentence>"}}], "stop": false}}
"""


def _ekey(tool, params):
    return tool + (":" + str(params.get("feature")) if tool in FEATURE_TOOLS else "")


def plan_prompt(d, c, node, vocab, nsum, history, prior_nodes, skill_text, round_no, cfg):
    hist = "\n".join((f"  [{i + 1}] {r['tool']} {json.dumps(r.get('params', {}), default=str)} -> "
                      + (f"SKIPPED ({r['note']})" if r.get("skipped") else f"p={r['p']:.3g} stat={r.get('stat', float('nan')):+.3g} gene_involving={r['gene_involving']}"))
                     for i, r in enumerate(history)) or "  (none yet)"
    ex = [r for r in history if not r.get("skipped")]
    p_now = hmp([r["p"] for r in ex]) if ex else 1.0
    prior = "\n".join(f"  {n}: node p={v['p_node']:.3g}; " + "; ".join(f"{t['tool']} p={t['p']:.2g}" for t in v["executed"]) for n, v in prior_nodes.items()) or "  (first node)"
    return f"""You are the Pearl mechanism agent. Chain structure is FIXED; you chose the intermediate nodes earlier. Now decide WHICH explanation tests to run inside the current node and WHAT to compare against.

YOUR HYPOTHESIS: {c['hypothesis']}
  gene {c['gene']} | cell type {c['cell_type']} | niche {c['niche']} | endpoint: {endpoint_text(d, c)}

DATASET VOCABULARY
{vocab}
{nsum}

CURRENT NODE: {node} (round {round_no} of {cfg.max_rounds})
GOAL: {T.node_goal(d, node)}

TOOLS AT THIS NODE
{T.toolkit(d).catalogue_text(node, d)}
Nulls are supplied by the engine: unit-level paired/rank tests when >= 4 units, otherwise spin (rotation) nulls within section.

EARLIER NODES OF THIS CHAIN
{prior}

THIS NODE SO FAR (node harmonic-mean p = {p_now:.3g}; {len(ex)} executed of max {cfg.max_tests})
{hist}
EXPLANATIONS ALREADY EXECUTED AT THIS NODE — these can NOT be proposed again (choose different tools): {sorted({_ekey(r['tool'], r['params']) for r in ex}) or 'none'}

SKILL MEMORY (evolving)
{skill_text}

{RULES.format(MIN=cfg.min_tests, MAX=cfg.max_tests)}
{SCORING.format(T=cfg.iterations, MIN=cfg.min_tests, MAX=cfg.max_tests)}"""


def history_text(chains):
    if not chains: return "  (none yet: this is iteration 1)"
    out = []
    for i, ch in enumerate(chains, 1):
        out.append(f"  iteration {i}: {ch['cell_type']} -> {ch['niche']}  chain p = {ch['p_chain']:.3g} (score {ch['CES']:+.2f})" + ("  (abandoned early)" if ch.get("abandoned") else ""))
        for n, v in ch["nodes"].items():
            out.append(f"    {n}: node p = {v['p_node']:.3g}")
            for r in v["executed"]: out.append(f"       {r['tool']} {json.dumps(r.get('params', {}), default=str)[:120]} p={r['p']:.3g} gene_involving={r['gene_involving']}")
    return "\n".join(out)


def reflect_prompt(d, chains):
    traj = []
    for ch in chains:
        traj.append(f"chain {ch['cell_type']} -> {ch['niche']}: chain p={ch['p_chain']:.3g}")
        for n, v in ch["nodes"].items():
            traj.append(f"  {n}: node p={v['p_node']:.3g}")
            for r in v["executed"]: traj.append(f"     {r['tool']} {json.dumps(r.get('params', {}), default=str)} p={r['p']:.3g} gene={r['gene_involving']}")
            for r in v["skipped"]: traj.append(f"     {r['tool']} SKIPPED: {r['note']}")
    return f"""You just finished testing one gene on a dataset of this shape: task {d.task}, resolution {d.resolution}, {d.obs.unit.nunique()} units, {d.obs.section.nunique()} sections.
Trajectory:
{chr(10).join(traj)}

Write at most 3 short general lessons (one line each) about which tools / comparison choices / chain choices were informative, uninformative or inapplicable FOR THIS DATA SHAPE, for future genes on similar data. Do not mention the gene name and do not state whether this gene's claim is true. Output ONLY JSON: {{"lessons": ["...", "..."]}}"""


# ----------------------------------------------------------------------------- the agent

def _canon(v):
    if isinstance(v, bool): return v
    if isinstance(v, float): return int(v) if v.is_integer() else v
    if isinstance(v, (list, tuple)): return sorted(str(x) for x in v)
    return v


class PearlAgent:
    """One verification run of one hypothesis on one dataset arm. Emits events through `emit(dict)`."""

    def __init__(self, d: PearlDataset, llm, skill, cfg: PearlConfig, emit=None, arm="POS"):
        self.d, self.llm, self.skill, self.cfg, self.arm = d, llm, skill, cfg, arm
        self._emit = emit or (lambda e: None); self.cost = 0.0

    def emit(self, kind, **kw):
        self._emit(dict(event=kind, arm=self.arm, t=round(time.time(), 2), **kw))

    def ask(self, prompt):
        txt, cost = self.llm(prompt); self.cost += cost
        return txt

    # -- parameters -----------------------------------------------------------------------------------
    def normalise(self, node, tool, params, c):
        d = self.d
        p = {k: _canon(v) for k, v in (params or {}).items() if v not in ("", "null", None)}
        TT = T.toolkit(d).tools_for(d)
        if tool in TT[node]:
            schema = TT[node][tool][2]
            if "compartment" in schema:
                if d.task == "S": p.setdefault("compartment", c.get("species") or d.obs.groupby("niche").unit.nunique().idxmax())
                else: p.setdefault("compartment", c["niche"])
            if "species" in schema and c.get("species"): p.setdefault("species", c["species"])
            if "target" in schema: p.setdefault("target", c["cell_type"])
            if "region_in" in schema: p.setdefault("region_in", c["niche"])
            if "region_out" in schema: p.setdefault("region_out", "all_other")
            if "reference" in schema and tool != "state_vs_reference_type_in_region": p.setdefault("reference", "all_other")
        return p

    # -- one node -------------------------------------------------------------------------------------
    def run_node(self, c, node, rng, vocab, nsum, prior_nodes, chain_idx):
        d, cfg = self.d, self.cfg
        history, rounds, exec_keys, used, fails = [], [], set(), set(), 0
        TK = T.toolkit(d)

        def execute(tool, params, why, rd):
            if tool not in TK.tools_for(d)[node]:
                r = dict(tool=str(tool), params=params, skipped=True, note="unknown tool for this node")
            else:
                key = tool + json.dumps(params, sort_keys=True, default=str); ek = _ekey(tool, params)
                if key in exec_keys: r = dict(tool=tool, params=params, skipped=True, note="duplicate of an executed test")
                elif ek in used: r = dict(tool=tool, params=params, skipped=True, note="explanation already executed at this node (vary the TOOL, not its parameters)")
                else:
                    t0 = time.time(); r = TK.run_tool(node, tool, d, c, rng, params); r["secs"] = round(time.time() - t0, 1)
                    if not r.get("skipped") and not (isinstance(r.get("p"), (int, float)) and np.isfinite(r["p"])):
                        r["skipped"] = True; r["note"] = "test returned a non-finite p (treated as not applicable)"
                    if not r.get("skipped"): exec_keys.add(key); used.add(ek)
            r["why"] = why; r.setdefault("gene_involving", False); history.append(r); rd["results"].append(r)
            self.emit("test", chain=chain_idx, node=node, tool=r["tool"], params=r.get("params", params), why=why,
                      skipped=bool(r.get("skipped")), note=r.get("note"), p=None if r.get("skipped") else float(r["p"]),
                      stat=None if r.get("skipped") or not np.isfinite(r.get("stat", np.nan)) else float(r["stat"]),
                      test=r.get("test"), gene_involving=bool(r.get("gene_involving")), secs=r.get("secs"),
                      p_node=hmp([x["p"] for x in history if not x.get("skipped")]) if exec_keys else None)

        self.emit("node_start", chain=chain_idx, node=node, goal=T.node_goal(d, node))
        for rno in range(1, cfg.max_rounds + 1):
            if len(exec_keys) >= cfg.max_tests: break
            skill_txt = self.skill.text(d.task, d.resolution, node) if self.skill else "(no skill memory)"
            try:
                plan = parse_json(self.ask(plan_prompt(d, c, node, vocab, nsum, history, prior_nodes, skill_txt, rno, cfg)))
            except PearlLLMError as e:
                plan = None; self.emit("warning", message=str(e))
            if not plan or "tests" not in plan:
                fails += 1
                plan = ({"reasoning": "planner failed - default tests", "tests": [{"tool": t, "params": p, "why": "fallback"} for t, p in T.default_tests(d)[node]], "stop": True}
                        if rno == 1 else {"reasoning": "planner failed", "tests": [], "stop": True})
            rd = dict(round=rno, reasoning=plan.get("reasoning", ""), proposed=plan.get("tests") or [], results=[])
            self.emit("plan", chain=chain_idx, node=node, round=rno, reasoning=rd["reasoning"],
                      tests=[dict(tool=t.get("tool"), params=t.get("params"), why=t.get("why")) for t in rd["proposed"]], stop=bool(plan.get("stop")))
            for t in rd["proposed"]:
                if len(exec_keys) >= cfg.max_tests: break
                execute(t.get("tool"), self.normalise(node, t.get("tool"), t.get("params"), c), t.get("why", ""), rd)
            if rno == cfg.max_rounds and len(exec_keys) < cfg.min_tests:
                for tool, p in T.default_tests(d)[node]:
                    if len(exec_keys) >= cfg.min_tests: break
                    execute(tool, self.normalise(node, tool, p, c), "top-up to minimum", rd)
            rounds.append(rd)
            if plan.get("stop") and len(exec_keys) >= cfg.min_tests: break
        executed = [r for r in history if not r.get("skipped")]; skipped = [r for r in history if r.get("skipped")]
        p_node = hmp([r["p"] for r in executed]) if executed else 1.0
        self.emit("node_done", chain=chain_idx, node=node, p_node=p_node, n_tests=len(executed))
        return dict(p_node=p_node, n_exec=len(executed), gene_evidence=any(r["gene_involving"] and r["p"] < 0.05 for r in executed),
                    executed=executed, skipped=skipped, rounds=rounds, planner_failures=fails)

    # -- one chain ------------------------------------------------------------------------------------
    def run_chain(self, c, rng, best_p, chain_idx):
        d = self.d; vocab = vocab_text(d); nsum = node_text(d, c); nodes = {}; abandoned = False
        for node in d.chain:
            nodes[node] = self.run_node(c, node, rng, vocab, nsum, nodes, chain_idx)
            if nodes[node]["p_node"] > best_p and node != d.chain[-1]:
                abandoned = True
                self.emit("abandon", chain=chain_idx, node=node, p_node=nodes[node]["p_node"], best_p=best_p); break
        p_chain = max(v["p_node"] for v in nodes.values())
        return dict(cell_type=c["cell_type"], niche=c["niche"], hypothesis=c["hypothesis"], species_claim=c.get("species_claim"),
                    nodes=nodes, p_chain=p_chain, CES=float(-np.log10(max(p_chain, P_FLOOR))), abandoned=abandoned,
                    complete=len(nodes) == len(d.chain), weakest_node=max(nodes, key=lambda n: nodes[n]["p_node"]))

    # -- one chain proposal ---------------------------------------------------------------------------
    def propose(self, c0, chains, t):
        d, cfg = self.d, self.cfg
        fixed_niche = d.task == "A" and bool(c0.get("niche"))
        tried = {(ch["cell_type"], ch["niche"]) for ch in chains}
        ask = (f"Propose ONE cell type (the niche is fixed: {c0['niche']})." if fixed_niche else "Propose ONE (cell_type, niche) pair.")
        if d.task == "S":
            ask = (f"Propose ONE chain = a CELL TYPE (the trajectory direction is GIVEN: '{c0['direction']}' over development) and a SPECIES CLAIM: "
                   f"'conserved' (same program in all of {d.niches}) or the name of ONE species in which the program is divergent. Put the species claim in 'niche'.")
        skill_txt = self.skill.text(d.task, d.resolution, d.chain[0]) if self.skill else "(no skill memory)"
        prompt = f"""You are the Pearl mechanism agent. The chain structure is fixed: gene -> cell type -> niche -> endpoint.
You are told only the gene and the endpoint. You have NOT seen expression data and you will not: you see only which labels exist,
your biological knowledge, and the outcomes of the experiments you have already run on this hypothesis.

GENE: {c0['gene']}
ENDPOINT: {endpoint_text(d, c0)}{(chr(10) + 'HYPOTHESIS AS STATED BY THE USER: ' + c0['text']) if c0.get('text') else ''}
DATASET VOCABULARY (labels that exist; no counts)
{vocab_text(d)}

{SCORING.format(T=cfg.iterations, MIN=cfg.min_tests, MAX=cfg.max_tests)}

YOUR EARLIER ITERATIONS ON THIS HYPOTHESIS
{history_text(chains)}

SKILL MEMORY (lessons from earlier hypotheses)
{skill_txt}

ITERATION {t} of {cfg.iterations}. {ask} Do not repeat a chain already tested: {sorted(tried) or 'none'}. Use ONLY labels from the vocabulary, exactly as written.
Reason from biology and from what your earlier experiments showed (which node failed and why), then commit.
Output ONLY JSON: {{"reasoning": "<2-4 sentences>", "cell_type": "...", "niche": "...", "hypothesis": "<one sentence>"}}"""
        cts = set(d.cell_types); nis = set(d.niches); raw = []
        for _ in range(3):
            try: j = parse_json(self.ask(prompt)) or {}
            except PearlLLMError as e: self.emit("warning", message=str(e)); return None, raw
            raw.append(j.get("reasoning", ""))
            ct = str(j.get("cell_type", "")); ni = c0["niche"] if fixed_niche else str(j.get("niche", "")).strip()
            if ct in cts and (ni in nis or (d.task == "S" and ni == "conserved")) and (ct, ni) not in tried:
                if shape_qc(d, ct, ni)["ok"]:
                    return dict(cell_type=ct, niche=ni, hypothesis=str(j.get("hypothesis", ""))[:300], reasoning=j.get("reasoning", "")), raw
                prompt += f"\n\n{ct} -> {ni} is not testable here (too few target cells in the niche). Choose another."
            else:
                prompt += "\n\nPREVIOUS ANSWER WAS INVALID (label not in the vocabulary, or a repeat). Choose again."
        return None, raw

    # -- one hypothesis -------------------------------------------------------------------------------
    def run(self, h: PearlHypothesis, learn=True):
        d, cfg = self.d, self.cfg
        seed = cfg.seed if cfg.seed is not None else zlib.crc32(h.gene.encode()) % (2 ** 31)
        rng = np.random.default_rng(seed); t0 = time.time(); chains = []; props = []
        c0 = dict(gene=h.gene, direction=h.direction, niche=h.niche if d.task == "A" else None, text=h.text,
                  _pheno_up=d.meta.get("phenotype_up"), _pheno_down=d.meta.get("phenotype_down"))
        self.emit("arm_start", gene=h.gene, endpoint=endpoint_text(d, c0), iterations=cfg.iterations, chain_nodes=d.chain)
        for t in range(1, cfg.iterations + 1):
            p, raw = self.propose(c0, chains, t)
            if p is None:
                self.emit("warning", message=f"iteration {t}: no valid chain proposal"); break
            props.append(dict(p, iteration=t))
            c = dict(c0, cell_type=p["cell_type"], niche=p["niche"], hypothesis=p["hypothesis"] or f"{h.gene} acts through {p['cell_type']} in {p['niche']}")
            if d.task == "S":
                c.update(species_claim=p["niche"], species=None if p["niche"] == "conserved" else p["niche"])
            best_p = min([ch["p_chain"] for ch in chains], default=1.0)
            self.emit("chain_start", chain=t, cell_type=p["cell_type"], niche=p["niche"], hypothesis=c["hypothesis"], reasoning=p.get("reasoning", ""), best_p=best_p)
            ch = self.run_chain(c, rng, best_p, t); ch["iteration"] = t; chains.append(ch)
            self.emit("chain_done", chain=t, cell_type=ch["cell_type"], niche=ch["niche"], p_chain=ch["p_chain"], CES=ch["CES"],
                      abandoned=ch["abandoned"], weakest_node=ch["weakest_node"],
                      nodes={n: v["p_node"] for n, v in ch["nodes"].items()},
                      best_CES=max(x["CES"] for x in chains))
        best = min(chains, key=lambda ch: ch["p_chain"]) if chains else None
        lessons = []
        if chains and self.skill is not None and learn:
            try: lessons = [str(l)[:200] for l in ((parse_json(self.ask(reflect_prompt(d, chains))) or {}).get("lessons") or [])][:3]
            except PearlLLMError: lessons = []
            for ch in chains:
                for node, v in ch["nodes"].items():
                    last = ch is chains[-1] and node == list(ch["nodes"])[-1]
                    self.skill.update(d.task, d.resolution, node, v["executed"] + v["skipped"], lessons if last else None,
                                      case=f"{h.id}_{self.arm}:{ch['cell_type']}->{ch['niche']}")
            if lessons: self.emit("lessons", lessons=lessons)
        out = dict(arm=self.arm, gene=h.gene, endpoint=endpoint_text(d, c0), proposals=props, chains=chains,
                   CES=best["CES"] if best else 0.0, p_best=best["p_chain"] if best else 1.0,
                   CES_iter1=chains[0]["CES"] if chains else 0.0, n_chains=len(chains),
                   best_chain=f"{best['cell_type']}->{best['niche']}" if best else None, best_iteration=best["iteration"] if best else None,
                   lessons=lessons, secs=round(time.time() - t0, 1), cost_usd=round(self.cost, 4), seed=seed)
        self.emit("arm_done", CES=out["CES"], best_chain=out["best_chain"], best_iteration=out["best_iteration"], cost_usd=out["cost_usd"], secs=out["secs"])
        return out


def chain_table(result):
    """Flat table of every test in every chain of a result (one row per executed test)."""
    rows = []
    for arm in result["arms"].values():
        for ch in arm["chains"]:
            for node, v in ch["nodes"].items():
                for r in v["executed"]:
                    rows.append(dict(arm=arm["arm"], iteration=ch["iteration"], chain=f"{ch['cell_type']}->{ch['niche']}", chain_CES=ch["CES"],
                                     node=node, node_p=v["p_node"], tool=r["tool"], test=r.get("test"), p=r["p"], stat=r.get("stat"),
                                     gene_involving=r.get("gene_involving"), params=json.dumps(r.get("params", {}), default=to_json)))
    return pd.DataFrame(rows)
