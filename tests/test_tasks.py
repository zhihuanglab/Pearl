"""Synthetic data for every task and resolution: phenotype (B) and time (C) on spatial cells, single-cell compartments (A, B) and
the cross-species task (S). Checks the test libraries, controls and agent loop run end to end (mock LLM, default tests)."""
import tempfile

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

import pearl
from test_pipeline import MockLLM


class DefaultsLLM(MockLLM):
    """Proposes the first valid labels and lets every node fall back to the default tests."""

    def __init__(self, ct, niche):
        super().__init__(ct); self.niche = niche

    def __call__(self, prompt):
        import json
        if "Propose ONE" in prompt:
            return json.dumps({"reasoning": "mock", "cell_type": self.ct, "niche": self.niche, "hypothesis": "mock"}), 0.0
        if "CURRENT NODE" in prompt: return "not json", 0.0          # planner failure -> default tests
        return json.dumps({"lessons": []}), 0.0


def make(spatial, task, n_units=8, cells=400, seed=0):
    rng = np.random.default_rng(seed); rows = []; X = []
    species = ["human", "mouse", "marmoset"]
    for u in range(n_units):
        grp = "disease" if u % 2 else "control"; t = float(u)
        for i in range(cells):
            ct = rng.choice(["A", "B", "C", "D"]); ni = rng.choice(["n1", "n2", "n3"])
            sp_ = species[u % 3]
            lam = rng.gamma(2, 1, 50); 
            if ct == "A": lam[0] *= 6
            if ct == "A" and ni == "n1": lam[0] *= 2
            if grp == "disease" and ct == "A": lam[0] *= 1.5
            if task in ("C", "S") and ct == "A": lam[0] *= 1 + 0.15 * t
            X.append(rng.poisson(lam)); rows.append(dict(ct=ct, ni=ni, unit=f"u{u}", grp=grp, t=t, species=sp_,
                                                         x=rng.uniform(0, 100) + 200 * (ni == "n1"), y=rng.uniform(0, 100)))
    obs = pd.DataFrame(rows); obs.index = obs.index.astype(str)
    a = ad.AnnData(sp.csr_matrix(np.array(X), dtype=np.float32), obs=obs, var=pd.DataFrame(index=["G0"] + [f"G{i}" for i in range(1, 50)]))
    if spatial: a.obsm["spatial"] = obs[["x", "y"]].values
    f = tempfile.mktemp(suffix=".h5ad"); a.write_h5ad(f); return f


def run(d, ct, niche):
    ws = tempfile.mkdtemp()
    p = pearl.Pearl(d, llm=DefaultsLLM(ct, niche), skill="t", config=pearl.PearlConfig(iterations=1), workspace=ws)
    r = p.verify(pearl.PearlHypothesis("G0", "up", niche=niche if d.task == "A" else None), controls=True)
    n = sum(len(v["executed"]) for v in r["arms"]["POS"]["chains"][0]["nodes"].values())
    print(d, "CES", round(r["CES"], 2), "controls", {k: round(v, 2) for k, v in r["controls"].items()}, "tests", n)
    assert n >= 3 * len(d.chain) - 2, r["arms"]["POS"]["chains"][0]["nodes"]
    return r


def test_spatial_pheno():
    run(pearl.PearlDataset.from_h5ad(make(True, "B"), cell_type="ct", niche="ni", unit="unit", group="grp", phenotype_up="disease", phenotype_down="control"), "A", "n1")


def test_spatial_time():
    run(pearl.PearlDataset.from_h5ad(make(True, "C"), cell_type="ct", niche="ni", unit="unit", time="t"), "A", "n1")


def test_sc_compartment_pheno():
    run(pearl.PearlDataset.from_h5ad(make(False, "B"), cell_type="ct", niche="ni", unit="unit", group="grp", phenotype_up="disease", phenotype_down="control", spatial_key=None), "A", "n1")


def test_sc_compartment_niche():
    run(pearl.PearlDataset.from_h5ad(make(False, "A"), cell_type="ct", niche="ni", unit="unit", spatial_key=None), "A", "n1")


def test_cross_species():
    run(pearl.PearlDataset.from_h5ad(make(False, "S", n_units=18), cell_type="ct", species="species", unit="unit", time="t", spatial_key=None), "A", "conserved")


if __name__ == "__main__":
    for f in (test_spatial_pheno, test_spatial_time, test_sc_compartment_pheno, test_sc_compartment_niche, test_cross_species): f()
