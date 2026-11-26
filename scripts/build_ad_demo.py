"""Build the AD demo shipped with Pearl (run once by the maintainers; users do not need this script).

    python scripts/build_ad_demo.py <ad_starmap.h5ad> <benchmark_run_dir> [<screen_run_dir> ...]

1. demo/AD/ad_starmap_plaque.h5ad: STARmap PLUS 13-month AD mouse brain (2 sections, 20,006 cells x 2,766 genes), log-normalised,
   obs = cell_type, niche (plaque_adjacent / plaque_intermediate / plaque_distant), sample; obsm['spatial'].
2. demo/AD/library/*.json: earlier Pearl results on this dataset (Pearl ReAct + HMP, T = 5, gpt-6.1-sol), converted to the
   package's result format, used by the follow-up investigator. Benchmark genes carry their NC_gene control arm.
"""
import glob, json, os, sys

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "demo", "AD")


def build_h5ad(src):
    a = ad.read_h5ad(src)
    obs = pd.DataFrame({"cell_type": a.obs.cell_type.astype(str).values, "niche": a.obs.domain.astype(str).values,
                        "sample": a.obs["sample"].astype(str).values, "cell_subtype": a.obs.ct_sub.astype(str).values}, index=a.obs_names.astype(str))
    b = ad.AnnData(X=sp.csr_matrix(a.X, dtype=np.float32), obs=obs, var=pd.DataFrame(index=a.var_names.astype(str)))
    b.obsm["spatial"] = np.asarray(a.obsm["spatial"], np.float32)
    b.uns["description"] = ("STARmap PLUS spatial transcriptomics of a 13-month Alzheimer's disease mouse brain (2 sections; Zeng et al., "
                            "Nat Neurosci 2023). X = log-normalised expression; niche = distance class to amyloid plaques.")
    os.makedirs(OUT, exist_ok=True); b.write_h5ad(os.path.join(OUT, "ad_starmap_plaque.h5ad"), compression="gzip")


def node(v):
    return dict(p_node=float(v.get("p_node", 1 / v["e_node"])), n_exec=v.get("n_exec"), gene_evidence=v.get("gene_evidence"),
                executed=[{k: t.get(k) for k in ("tool", "test", "p", "stat", "gene_involving", "params", "why")} for t in v.get("executed", [])],
                skipped=[{k: t.get(k) for k in ("tool", "note", "params")} for t in v.get("skipped", [])])


def chain(ch):
    nodes = {n: node(v) for n, v in ch["nodes"].items()}; p = max(v["p_node"] for v in nodes.values())
    return dict(cell_type=ch["cell_type"], niche=ch["niche"], hypothesis=ch.get("hypothesis"), nodes=nodes, p_chain=p, CES=float(ch["CES"]),
                abandoned=bool(ch.get("abandoned")), complete=ch.get("complete"), iteration=ch.get("iteration"),
                weakest_node=max(nodes, key=lambda n: nodes[n]["p_node"]))


def convert(run_dir, tag, done):
    s = pd.read_csv(os.path.join(run_dir, "AD_summary.csv")); s = s[s.dataset == "AD"] if "dataset" in s.columns else s
    claims = {}
    cf = glob.glob(os.path.join(run_dir, "claims_*.json"))
    if cf: claims = {c["id"]: c for c in json.load(open(cf[0]))["AD"]["claims"]}
    n = 0
    for (cid, gene), g in s.groupby(["claim", "gene"], sort=False):
        if gene in done: continue
        arms = {}
        for arm in g.arm.unique():
            f = os.path.join(run_dir, "cases", f"AD_{cid}_{arm}.json")
            if not os.path.exists(f): continue
            J = json.load(open(f)); chains = [chain(ch) for ch in J["chains"]]
            best = min(chains, key=lambda c: c["p_chain"]) if chains else None
            arms[arm] = dict(arm=arm, gene=gene, endpoint=J.get("endpoint"), chains=chains, CES=float(J["CES"]), p_best=best["p_chain"] if best else 1.0,
                             CES_iter1=J.get("CES_iter1"), n_chains=len(chains), best_chain=J.get("best_chain"), best_iteration=J.get("best_iteration"),
                             lessons=J.get("lessons", []), cost_usd=J.get("cost_usd"), secs=J.get("secs"))
        if "POS" not in arms: continue
        c = claims.get(cid, {})
        ctl = {k: v["CES"] for k, v in arms.items() if k != "POS"}
        res = dict(run_id=f"{tag}_{cid}", source=f"paper library ({tag})", created="2026-10-17T00:00:00",
                   dataset=dict(name="AD", task="A", resolution="cell"),
                   hypothesis=dict(gene=gene, direction=c.get("direction", "up"), niche="plaque_adjacent", text=c.get("hypothesis"), id=cid),
                   config=dict(iterations=5, max_rounds=3, min_tests=3, max_tests=6), llm=dict(provider="openai", model="gpt-6.1-sol"),
                   arms=arms, CES=arms["POS"]["CES"], best_chain=arms["POS"]["best_chain"], controls=ctl,
                   margin=(arms["POS"]["CES"] - max(ctl.values())) if ctl else None)
        os.makedirs(os.path.join(OUT, "library"), exist_ok=True)
        json.dump(res, open(os.path.join(OUT, "library", f"{tag}_{cid}.json"), "w"), indent=1)
        done.add(gene); n += 1
    print(tag, n, "genes")


if __name__ == "__main__":
    build_h5ad(sys.argv[1]); done = set()
    for i, rd in enumerate(sys.argv[2:]): convert(rd, "benchmark" if i == 0 else f"screen{i}", done)
