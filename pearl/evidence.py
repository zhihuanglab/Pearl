"""PearlEvidenceStore: the queryable library of a dataset's previous Pearl results.

Nothing is re-run. The store reads saved results (workspace runs on this dataset, plus any library directories such as the AD
demo library) and exposes the checks an investigator needs:

  overview()                   sizes, arms, cell types used, score distribution
  tested_genes()               every gene tested
  gene(name)                   one gene: best chain, score, control margin, every chain with per-node p
  node(gene, node)             the individual tests at one node of a gene's best chain
  controls(gene)               the control arms and the margin
  top(cell_type=None, k=10)    highest-scoring genes, optionally within one cell type
  cell_type(name)              which genes were placed in a cell type
  program(genes, cell_type)    several genes at once (anchor for an untested gene)
  compare(a, b), distribution()
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .skill import default_workspace

NODE_ORDER = ["N1_gene_to_cell", "N2_cell_to_niche", "N3_niche_to_phenotype"]


def _nodesort(x):
    return NODE_ORDER.index(x) if x in NODE_ORDER else 9


class PearlEvidenceStore:
    def __init__(self, dataset_name, workspace=None, library_dirs=(), results=None):
        self.ds = dataset_name; self.claims = {}; self.sources = []
        files = []
        ws = Path(workspace or default_workspace()) / "runs"
        if ws.exists(): files += sorted(ws.glob("*/result.json"))
        for ld in library_dirs or ():
            files += sorted(Path(ld).glob("**/result.json")) + sorted(Path(ld).glob("*.json"))
        recs = list(results or [])
        for f in files:
            try: recs.append(json.loads(Path(f).read_text()))
            except Exception: continue
        for r in sorted(recs, key=lambda r: r.get("created", "")):
            if r.get("dataset", {}).get("name") != dataset_name or "arms" not in r: continue
            self._add(r)
        self.genes = list(self.claims)

    def _add(self, r):
        pos = r["arms"]["POS"]; gene = r["hypothesis"]["gene"]
        arms = {k: float(v["CES"]) for k, v in r["arms"].items()}
        rec = dict(gene=gene, run_id=r["run_id"], source=r.get("source", "workspace"), direction=r["hypothesis"].get("direction"),
                   arms=arms, best_chain=pos.get("best_chain"), chains=pos.get("chains", []), created=r.get("created"),
                   margin=(arms["POS"] - max(v for k, v in arms.items() if k != "POS")) if len(arms) > 1 else float("nan"))
        old = self.claims.get(gene)                                   # prefer a run with controls; among those, the latest
        if old is None or len(rec["arms"]) > 1 or len(old["arms"]) == 1: self.claims[gene] = rec
        self.sources.append(r["run_id"])

    def _find(self, name):
        n = str(name).strip()
        if n in self.claims: return self.claims[n]
        low = {g.lower(): g for g in self.genes}
        return self.claims.get(low.get(n.lower())) if n.lower() in low else None

    # ---------------------------------------------------------------- tools
    def overview(self):
        if not self.genes: return "No previous Pearl results found for this dataset."
        pos = [c["arms"]["POS"] for c in self.claims.values()]
        cts = sorted({ch["cell_type"] for c in self.claims.values() for ch in c["chains"]})
        arms = sorted({a for c in self.claims.values() for a in c["arms"]})
        return (f"Dataset {self.ds}: {len(self.genes)} genes tested by Pearl."
                f"\nArms present: {', '.join(arms)} (POS = the real data; others are negative controls)"
                f"\nScores (-log10 chain p) across genes: min {min(pos):.2f}, median {np.median(pos):.2f}, max {max(pos):.2f}"
                f"\nCell types Pearl placed genes in: {', '.join(cts)}")

    def tested_genes(self):
        return f"{len(self.genes)} genes tested here: " + ", ".join(sorted(self.genes))

    def gene(self, name):
        c = self._find(name)
        if c is None:
            return (f"{name} was NOT tested on this dataset, so there is no evidence either way about it here. That is NOT a reason to "
                    f"answer no. Anchor on tested genes instead: its pathway partners, complex or family members, ligand/receptor partner "
                    f"or other members of the same program, with program([...]). tested_genes() lists everything tested.")
        out = [f"{c['gene']} (run {c['run_id']})",
               f"  best chain: {c['best_chain']}   score {c['arms']['POS']:.2f}"
               + (f"   margin over best control {c['margin']:+.2f}" if np.isfinite(c["margin"]) else "   (no control arm run)")]
        if c.get("direction"): out.append(f"  stated direction: {c['direction']}")
        for ch in c["chains"]:
            tag = "  <- best" if f"{ch['cell_type']}->{ch['niche']}" == c["best_chain"] else ""
            out.append(f"  iteration {ch.get('iteration', '?')}: {c['gene']} -> {ch['cell_type']} -> {ch['niche']}  score {ch['CES']:.2f}"
                       + ("  ABANDONED (a node fell below the best chain so far; partial score, a lower bound not a refutation)" if ch.get("abandoned") else "") + tag)
            for nd in sorted(ch.get("nodes", {}), key=_nodesort):
                v = ch["nodes"][nd]; out.append(f"      {nd}: node p={v['p_node']:.3g} over {len(v.get('executed', []))} tests")
        return "\n".join(out)

    def node(self, name, node_name=None):
        c = self._find(name)
        if c is None: return f"{name} was not tested on this dataset."
        ch = next((x for x in c["chains"] if f"{x['cell_type']}->{x['niche']}" == c["best_chain"]), c["chains"][0] if c["chains"] else None)
        if ch is None: return f"{name} has no recorded chains."
        nodes = [node_name] if node_name and node_name in ch.get("nodes", {}) else list(ch.get("nodes", {}))
        out = [f"{c['gene']} -> {ch['cell_type']} -> {ch['niche']} (score {ch['CES']:.2f}); individual tests per node, strongest first:"]
        for nd in sorted(nodes, key=_nodesort):
            v = ch["nodes"][nd]; out.append(f"  {nd}: node p={v['p_node']:.3g} (harmonic mean of {len(v.get('executed', []))} tests)")
            for t in sorted(v.get("executed", []), key=lambda t: t.get("p", 1))[:8]:
                st = t.get("stat"); st = f"{st:.3g}" if isinstance(st, (int, float)) and np.isfinite(st) else "na"
                out.append(f"      {t.get('tool')}: {t.get('test', '')} | stat={st} p={t.get('p', float('nan')):.3g}")
        return "\n".join(out)

    def controls(self, name):
        c = self._find(name)
        if c is None: return f"{name} was not tested on this dataset."
        if len(c["arms"]) < 2: return f"{c['gene']}: score {c['arms']['POS']:.2f}; no control arm was run, so the margin is unknown."
        ctl = {k: v for k, v in c["arms"].items() if k != "POS"}
        verdict = ("the margin is large, so the score reflects this specific gene and these specific labels" if c["margin"] >= 1 else
                   "the margin is moderate; part of the score is generic to the data" if c["margin"] >= 0.5 else
                   "the margin is small, so the score is largely explained by generic features of the data rather than this specific link")
        return (f"{c['gene']}: real data (POS) {c['arms']['POS']:.2f}\n" + "\n".join(f"  {k} (control) {v:.2f}" for k, v in sorted(ctl.items(), key=lambda kv: -kv[1]))
                + f"\n  margin over the strongest control: {c['margin']:+.2f} -- {verdict}")

    def top(self, cell_type=None, k=10):
        rows = [c for c in self.claims.values() if cell_type is None or (c["best_chain"] or "").split("->")[0] == cell_type]
        if not rows: return f"No genes found{' for cell type ' + cell_type if cell_type else ''}."
        rows = sorted(rows, key=lambda c: c["arms"]["POS"], reverse=True)[:int(k)]
        return (f"Top {len(rows)} genes{' in ' + cell_type if cell_type else ''} by score:\n"
                + "\n".join(f"  {c['gene']}: {c['best_chain']}  score {c['arms']['POS']:.2f}" + (f", margin {c['margin']:+.2f}" if np.isfinite(c["margin"]) else "") for c in rows))

    def cell_type(self, name):
        rows = [c for c in self.claims.values() if any(ch["cell_type"] == name for ch in c["chains"])]
        if not rows: return f"No gene was placed in {name} on this dataset."
        best = [c for c in rows if (c["best_chain"] or "").split("->")[0] == name]
        out = [f"{name}: {len(rows)} genes tried here, {len(best)} had it as their best chain."]
        for c in sorted(best, key=lambda c: -c["arms"]["POS"])[:15]:
            out.append(f"  best: {c['gene']} score {c['arms']['POS']:.2f}" + (f", margin {c['margin']:+.2f}" if np.isfinite(c["margin"]) else ""))
        other = [c["gene"] for c in rows if c not in best]
        if other: out.append(f"  tried but a different cell type won: {', '.join(sorted(other)[:25])}")
        return "\n".join(out)

    def program(self, genes, cell_type=None):
        if isinstance(genes, str): genes = [x.strip() for x in genes.replace(";", ",").split(",") if x.strip()]
        hit, miss = [], []
        for g in genes:
            c = self._find(g)
            if c is None: miss.append(g); continue
            chains = {ch["cell_type"]: ch["CES"] for ch in c["chains"]}
            line = f"  {c['gene']}: best {c['best_chain']} score {c['arms']['POS']:.2f}" + (f", margin {c['margin']:+.2f}" if np.isfinite(c["margin"]) else "")
            if cell_type and cell_type in chains: line += f"   [in {cell_type}: score {chains[cell_type]:.2f}]"
            hit.append(line)
        out = ([f"Tested here ({len(hit)} of {len(genes)}):"] + hit) if hit else []
        if miss: out.append(f"Not tested here: {', '.join(miss)} -- infer about these from the tested members above, do not treat them as negative.")
        return "\n".join(out) or "none of these genes were tested here."

    def compare(self, a, b):
        return self.gene(a) + "\n\n" + self.gene(b)

    def distribution(self):
        pos = np.array([c["arms"]["POS"] for c in self.claims.values()])
        if not len(pos): return "no results"
        q = lambda x: ", ".join(f"{p}%: {np.percentile(x, p):.2f}" for p in (10, 25, 50, 75, 90))
        s = f"Score (-log10 chain p) over {len(pos)} genes -- {q(pos)}"
        mar = np.array([c["margin"] for c in self.claims.values() if np.isfinite(c["margin"])])
        if len(mar): s += f"\nControl margin over {len(mar)} genes -- {q(mar)}"
        return s + "\n  (judge a number against this spread, not against zero)"

    TOOLS = {
        "overview": ("no arguments", lambda s, a: s.overview()),
        "tested_genes": ("no arguments", lambda s, a: s.tested_genes()),
        "gene": ('{"name": "<gene>"}', lambda s, a: s.gene(a.get("name", ""))),
        "node": ('{"name": "<gene>", "node": "<N1_gene_to_cell|N2_cell_to_niche|N3_niche_to_phenotype>" (optional)}', lambda s, a: s.node(a.get("name", ""), a.get("node"))),
        "controls": ('{"name": "<gene>"}', lambda s, a: s.controls(a.get("name", ""))),
        "top": ('{"cell_type": "<label>" (optional), "k": 10}', lambda s, a: s.top(a.get("cell_type"), a.get("k", 10))),
        "cell_type": ('{"name": "<label>"}', lambda s, a: s.cell_type(a.get("name", ""))),
        "program": ('{"genes": ["<gene>", "..."], "cell_type": "<label>" (optional)}', lambda s, a: s.program(a.get("genes", []), a.get("cell_type"))),
        "compare": ('{"a": "<gene>", "b": "<gene>"}', lambda s, a: s.compare(a.get("a", ""), a.get("b", ""))),
        "distribution": ("no arguments", lambda s, a: s.distribution()),
    }

    def call(self, tool, args):
        if tool not in self.TOOLS: return f"No such tool: {tool}. Available: {', '.join(self.TOOLS)}"
        try: return self.TOOLS[tool][1](self, args or {})
        except Exception as e: return f"{tool} failed: {type(e).__name__}: {e}"

    def tool_help(self):
        return "\n".join(f"  {k}({v[0]})" for k, v in self.TOOLS.items())
