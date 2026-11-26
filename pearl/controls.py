"""Negative controls: the same hypothesis on deliberately broken data. Each control breaks exactly one link of the chain.

    NC_gene     spatial: the focal gene's map is rotated within each section (keeps its spatial autocorrelation)
                single cell: the focal gene is permuted across cells within each unit (keeps each unit's mean)
    NC_pheno    phenotype labels permuted across units (within batch when a batch column exists)            [task B]
    NC_time     time values permuted across units (within batch / species)                                  [tasks C, S]
    NC_organ    compartment labels deranged across whole units (single-cell compartment data)              [task A, sc]
    NC_species  species labels deranged across individuals (a negative only for divergent chains)          [task S]

The margin of a hypothesis is CES(real data) - max CES(controls).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import PearlDataset, rotation_surrogate


def _perm_within(u: pd.DataFrame, col, rng, by="batch"):
    new = u[col].copy()
    if by in u.columns and u[by].nunique() > 1:
        for _, s in u.groupby(by): new.loc[s.index] = rng.permutation(s[col].values)
    else:
        new[:] = rng.permutation(u[col].values)
    return new


def _derange(vals, rng, tries=2000):
    best, best_moved = vals, -1
    for _ in range(tries):
        perm = rng.permutation(vals); moved = int((perm != vals).sum())
        if moved > best_moved: best, best_moved = perm, moved
        if moved == len(vals): break
    return best


def nc_gene(d: PearlDataset, c: dict, seed: int) -> PearlDataset:
    rng = np.random.default_rng(seed); g = c["gene"]; v = d.gene(g).copy()
    if d.resolution in ("cell", "spot"):
        for _, ii in d.obs.groupby("section").indices.items():
            v[ii] = rotation_surrogate(d.obs[["x", "y"]].values[ii], v[ii], rng)
        return d.copy_with(gene_override={g: v})
    gi = d.gidx[g]
    cnt = np.asarray(d.counts[:, gi].toarray()).ravel().copy() if d.counts is not None else None
    for _, ii in d.obs.groupby("unit").indices.items():
        perm = rng.permutation(ii); v[ii] = v[perm]
        if cnt is not None: cnt[ii] = cnt[perm]
    new = d.copy_with(gene_override={g: v})
    if cnt is not None: new._counts_override = {g: cnt}
    return new


def nc_pheno(d, c, seed):
    rng = np.random.default_rng(seed); obs = d.obs.copy()
    agg = dict(group=("group", "first"));
    if "batch" in obs.columns and d.resolution == "sc": agg["batch"] = ("batch", "first")
    u = obs.groupby("unit").agg(**agg)
    obs["group"] = obs.unit.map(_perm_within(u, "group", rng)).values
    return d.copy_with(obs=obs)


def nc_time(d, c, seed):
    rng = np.random.default_rng(seed); obs = d.obs.copy()
    agg = dict(time=("time", "first"))
    if "batch" in obs.columns and d.resolution == "sc": agg["batch"] = ("batch", "first")
    u = obs.groupby("unit").agg(**agg)
    obs["time"] = obs.unit.map(_perm_within(u, "time", rng)).values
    return d.copy_with(obs=obs)


def nc_organ(d, c, seed):
    rng = np.random.default_rng(seed); obs = d.obs.copy()
    agg = dict(niche=("niche", "first"))
    if "batch" in obs.columns: agg["batch"] = ("batch", "first")
    u = obs.groupby("unit").agg(**agg); new = u.niche.copy()
    groups = u.groupby("batch") if "batch" in u.columns else [(None, u)]
    for _, s in groups: new.loc[s.index] = _derange(s.niche.values, rng)
    obs["niche"] = obs.unit.map(new).values
    return d.copy_with(obs=obs)


def nc_species(d, c, seed):
    rng = np.random.default_rng(seed); obs = d.obs.copy()
    u = obs.groupby("unit").niche.first()
    new = pd.Series(_derange(u.values, rng), index=u.index)
    obs["niche"] = obs.unit.map(new).values; obs["batch"] = obs["niche"]
    return d.copy_with(obs=obs)


CONTROLS = {"NC_gene": nc_gene, "NC_pheno": nc_pheno, "NC_time": nc_time, "NC_organ": nc_organ, "NC_species": nc_species}


def controls_for(d: PearlDataset):
    """The controls that apply to this dataset's task and resolution."""
    if d.task == "A": names = ["NC_gene"] + (["NC_organ"] if d.resolution == "sc" and d.obs.unit.nunique() >= 4 else [])
    elif d.task == "B": names = ["NC_gene", "NC_pheno"]
    elif d.task == "C": names = ["NC_gene", "NC_time"]
    else: names = ["NC_gene", "NC_time", "NC_species"]
    return {k: CONTROLS[k] for k in names}
