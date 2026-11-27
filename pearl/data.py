"""PearlDataset: the standardised data object every Pearl test runs on, and the loader from an AnnData .h5ad file.

A dataset is a cells (or spots) x genes matrix of log-normalised expression plus an `obs` table with fixed column names:

    cell_type   cell-type label of each cell (spot data: the dominant deconvolved type)
    niche       the compartment label: a spatial niche/region, an organ, or (cross-species task) the species
    unit        the biological replicate (patient, animal, individual). All inference is at this level.
    section     the tissue section (spatial data; equals `unit` when not given)
    x, y        coordinates (spatial data only)
    group       phenotype group (task B, e.g. disease vs control)
    time        age / developmental time (tasks C and S)
    batch       optional covariate (model, run, species)
    cell_type_L2, cell_type_L3   optional finer labels

The task decides the chain Pearl walks:

    A  gene -> cell type -> niche                         (niche endpoint; e.g. plaque-adjacent niche in AD)
    B  gene -> cell type -> niche -> phenotype            (patient groups; e.g. fibrosis vs control)
    C  gene -> cell type -> niche -> time                 (age; e.g. the aging brain)
    S  gene -> cell type -> developmental trajectory -> species (conserved or divergent; niche column = species)

Resolution is 'cell' (spatial, single cell), 'spot' (spatial, deconvolved spots) or 'sc' (single cell, no coordinates).
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore", category=RuntimeWarning)

P_FLOOR = 1e-6
TASK_CHAIN = {
    "A": ["N1_gene_to_cell", "N2_cell_to_niche"],
    "B": ["N1_gene_to_cell", "N2_cell_to_niche", "N3_niche_to_phenotype"],
    "C": ["N1_gene_to_cell", "N2_cell_to_niche", "N3_niche_to_phenotype"],
    "S": ["N1_gene_to_cell", "N2_cell_to_niche", "N3_niche_to_phenotype"],
}
TASK_NAMES = {"A": "niche endpoint", "B": "phenotype endpoint", "C": "time endpoint", "S": "cross-species endpoint"}


# ----------------------------------------------------------------------------- the dataset object

class PearlDataset:
    """Standardised dataset. `X`: log1p-normalised expression (rows x genes, CSR). `counts`: optional raw counts (CSR)."""

    def __init__(self, name, task, resolution, X, genes, obs, props=None, meta=None, counts=None):
        self.name, self.task, self.resolution = name, task, resolution
        self.X = sp.csr_matrix(X) if not sp.issparse(X) else X.tocsr()
        self.genes = list(map(str, genes)); self.gidx = {g: i for i, g in enumerate(self.genes)}
        self.obs = obs.reset_index(drop=True)
        self.props = None if props is None else props.reset_index(drop=True)
        self.meta = meta or {}
        self.counts = counts
        self._override, self._counts_override = {}, {}

    # -- access -------------------------------------------------------------------------------------
    def gene(self, g):
        """Expression vector of gene `g` (column access through a cached CSC copy)."""
        if getattr(self, "_Xc", None) is None: self._Xc = self.X.tocsc()
        return np.asarray(self._Xc[:, self.gidx[g]].toarray()).ravel()

    def find_gene(self, g):
        """Case-insensitive gene lookup; returns the dataset's spelling or None."""
        if g in self.gidx: return g
        norm = lambda x: str(x).lower().replace("-", "").replace(" ", "").replace("_", "")
        if not hasattr(self, "_gnorm"): self._gnorm = {norm(k): k for k in self.genes}
        return self._gnorm.get(norm(g))

    @property
    def chain(self):
        return self.meta.get("chain") or TASK_CHAIN[self.task]

    @property
    def cell_types(self):
        cts = set(map(str, self.obs.cell_type.unique()))
        if self.resolution == "spot" and self.props is not None: cts |= set(self.props.columns)
        return sorted(cts)

    @property
    def niches(self):
        return sorted(map(str, self.obs.niche.unique()))

    def copy_with(self, obs=None, gene_override=None):
        """Shallow copy sharing X; used by the negative controls (relabelled obs or a perturbed focal gene)."""
        new = PearlDataset(self.name, self.task, self.resolution, self.X, self.genes, self.obs.copy() if obs is None else obs, self.props, dict(self.meta), self.counts)
        new._override = dict(gene_override or {})
        new._counts_override = dict(self._counts_override)
        if getattr(self, "_Xc", None) is not None: new._Xc = self._Xc
        return new

    def summary(self):
        o = self.obs
        out = dict(name=self.name, task=self.task, task_name=TASK_NAMES[self.task], resolution=self.resolution, n_obs=int(len(o)), n_genes=len(self.genes),
                   n_units=int(o.unit.nunique()), n_sections=int(o.section.nunique()), cell_types=self.cell_types, niches=self.niches,
                   chain=self.chain)
        if "group" in o.columns: out["groups"] = sorted(map(str, o.group.unique()))
        if self.meta.get("phenotype_up"): out["phenotype_up"], out["phenotype_down"] = self.meta["phenotype_up"], self.meta["phenotype_down"]
        if "time" in o.columns: out["time_range"] = [float(o.time.min()), float(o.time.max())]
        return out

    def __repr__(self):
        s = self.summary()
        return (f"PearlDataset('{self.name}', task {self.task} = {s['task_name']}, {s['resolution']}: {s['n_obs']} x {s['n_genes']} genes, "
                f"{s['n_units']} units, {len(s['cell_types'])} cell types, {len(s['niches'])} niches)")

    # -- construction ---------------------------------------------------------------------------------
    @classmethod
    def from_h5ad(cls, path, *, name=None, cell_type="cell_type", niche="niche", unit=None, section=None,
                  group=None, phenotype_up=None, phenotype_down=None, time=None, time_kind="monotone",
                  species=None, batch=None, cell_type_L2=None, cell_type_L3=None,
                  spatial_key="spatial", x=None, y=None, proportions_key=None,
                  counts_layer=None, normalize="auto", max_cells_per_unit=None, task=None, seed=0, niche_notes=None):
        """Load an .h5ad and map its obs columns onto Pearl's schema.

        cell_type, niche     obs columns with the cell-type and compartment labels (for the cross-species task pass `species`
                             instead of `niche`; the species column becomes the compartment)
        unit                 obs column with the biological replicate (patient / animal / individual); default: section or one unit
        section              obs column with the tissue section (spatial); default: unit
        group + phenotype_up/phenotype_down   phenotype column and its two levels  -> task B
        time                 numeric age / developmental-time column                -> task C (or S with `species`)
        spatial_key / x, y   coordinates (obsm key, or two obs columns). None of them -> resolution 'sc'
        proportions_key      obsm key holding deconvolved cell-type proportions (spot data) -> resolution 'spot'
        counts_layer         layer with raw counts (used for normalisation and pseudobulk DE); default: X if it looks like counts
        normalize            'auto' (log1p(1e4 * x / total) when X looks like counts), True, or False (X is already log-normalised)
        max_cells_per_unit   optional subsampling cap per unit (memory)
        """
        import anndata as ad
        t0 = time_mod()
        a = ad.read_h5ad(path, backed="r") if max_cells_per_unit else ad.read_h5ad(path)
        obs0 = a.obs
        if max_cells_per_unit:
            key = unit or section
            rng = np.random.default_rng(seed); idx = []
            groups = obs0.groupby(key, observed=True).indices if key else {"all": np.arange(len(obs0))}
            for _, ii in groups.items():
                idx.append(ii if len(ii) <= max_cells_per_unit else rng.choice(ii, max_cells_per_unit, replace=False))
            idx = np.sort(np.concatenate(idx)); a = a[idx].to_memory(); obs0 = a.obs
        comp_col = species or niche
        for col in [c for c in (cell_type, comp_col, unit, section, group, time, batch, cell_type_L2, cell_type_L3, x, y) if c]:
            if col not in obs0.columns: raise KeyError(f"obs column '{col}' not found; available: {list(obs0.columns)}")
        obs = pd.DataFrame({"cell_type": obs0[cell_type].astype(str).values, "niche": obs0[comp_col].astype(str).values})
        sec = obs0[section].astype(str).values if section else (obs0[unit].astype(str).values if unit else np.array(["section_1"] * len(obs0)))
        obs["section"] = sec
        obs["unit"] = obs0[unit].astype(str).values if unit else sec
        if species: obs["unit"] = obs0[species].astype(str).values + "|" + obs["unit"].values; obs["section"] = obs["unit"]
        resolution = "sc"
        xy = None
        if x and y: xy = np.c_[obs0[x].astype(float).values, obs0[y].astype(float).values]
        elif spatial_key and spatial_key in getattr(a, "obsm", {}): xy = np.asarray(a.obsm[spatial_key], float)[:, :2]
        if xy is not None and not species:
            obs["x"], obs["y"] = xy[:, 0], xy[:, 1]; resolution = "cell"
            bad = ~np.isfinite(xy).all(1)
            if bad.any(): raise ValueError(f"{int(bad.sum())} rows have non-finite coordinates; drop them before loading")
        props = None
        if proportions_key:
            P = a.obsm[proportions_key]
            props = P.copy() if isinstance(P, pd.DataFrame) else pd.DataFrame(np.asarray(P), columns=[f"type_{i}" for i in range(np.asarray(P).shape[1])])
            props.index = range(len(props)); resolution = "spot"
            obs["cell_type"] = props.idxmax(1).values
        if group: obs["group"] = obs0[group].astype(str).values
        if time: obs["time"] = pd.to_numeric(obs0[time], errors="coerce").astype(float).values
        if species: obs["batch"] = obs0[species].astype(str).values
        elif batch: obs["batch"] = obs0[batch].astype(str).values
        if cell_type_L2: obs["cell_type_L2"] = obs0[cell_type_L2].astype(str).values
        if cell_type_L3: obs["cell_type_L3"] = obs0[cell_type_L3].astype(str).values
        # expression
        raw = a.layers[counts_layer] if counts_layer else a.X
        raw = sp.csr_matrix(raw, dtype=np.float32)
        looks_counts = _looks_like_counts(raw)
        counts = raw if (counts_layer or looks_counts) else None
        if normalize is True or (normalize == "auto" and (counts_layer or looks_counts)):
            X = lognorm(raw)
        else:
            X = sp.csr_matrix(a.X, dtype=np.float32) if counts_layer else raw
        if task is None:
            task = "S" if species else "B" if group else "C" if time else "A"
        keep = np.ones(len(obs), bool)
        if time: keep &= np.isfinite(obs["time"].values)
        if task == "B":
            levels = sorted(obs.group.unique())
            if phenotype_up is None or phenotype_down is None:
                if len(levels) != 2: raise ValueError(f"group column has {len(levels)} levels {levels}; pass phenotype_up and phenotype_down")
                phenotype_up = phenotype_up or levels[0]; phenotype_down = phenotype_down or [l for l in levels if l != phenotype_up][0]
            for lv in (phenotype_up, phenotype_down):
                if lv not in levels: raise ValueError(f"phenotype level '{lv}' not in the group column {levels}")
            keep &= obs.group.isin([phenotype_up, phenotype_down]).values
        if not keep.all():
            ii = np.flatnonzero(keep)
            obs = obs.iloc[ii]; X = X[ii]; counts = counts[ii] if counts is not None else None
            props = props.iloc[ii] if props is not None else None
        meta = dict(source=str(path), time_kind=time_kind if time else None, phenotype_up=phenotype_up, phenotype_down=phenotype_down,
                    compartment_kind="species" if species else ("organ/compartment" if resolution == "sc" else "niche"),
                    niche_notes=niche_notes, load_s=None,
                    mapping=dict(cell_type=cell_type, niche=niche, species=species, unit=unit, section=section, group=group, time=time, batch=batch))
        d = cls(name or str(path).split("/")[-1].replace(".h5ad", ""), task, resolution, X, a.var_names, obs, props, meta, counts)
        d.meta["load_s"] = round(time_mod() - t0, 1)
        return d


def time_mod():
    return time.time()


def _looks_like_counts(X):
    sample = X.data[: min(len(X.data), 200000)]
    return bool(len(sample) and np.all(sample >= 0) and np.allclose(sample, np.round(sample)) and sample.max() > 20)


def lognorm(X):
    X = sp.csr_matrix(X, dtype=np.float32)
    s = np.asarray(X.sum(1)).ravel(); s[s == 0] = 1
    X = sp.diags(1e4 / s) @ X; X.data = np.log1p(X.data)
    return X.tocsr()


# ----------------------------------------------------------------------------- shared statistics helpers

def p_to_e(p: float) -> float:
    """Vovk-Wang calibrator (kappa = 0.5); kept for the per-test e-value shown alongside p."""
    return 0.5 / np.sqrt(max(min(float(p), 1.0), P_FLOOR))


def one_sided(p_two: float, stat: float, direction: str) -> float:
    """Two-sided p -> one-sided in the claimed direction ('up' means stat > 0 supports)."""
    if direction == "change" or not np.isfinite(stat): return float(p_two)
    agree = stat > 0 if direction == "up" else stat < 0
    return float(p_two / 2 if agree else 1 - p_two / 2)


def gene_vec(d: PearlDataset, g):
    ov = getattr(d, "_override", {}) or {}
    return ov[g] if g in ov else d.gene(g)


def in_celltype(d: PearlDataset, X: str, thr: float = 0.10):
    if d.resolution == "spot":
        t = d.meta.get("prop_thr", thr); t = t.get(X, thr) if isinstance(t, dict) else t
        return (d.props[X].values >= t) if (d.props is not None and X in d.props.columns) else np.zeros(len(d.obs), bool)
    return (d.obs.cell_type == X).values


def unit_means(d, mask, v):
    df = pd.DataFrame({"unit": d.obs.unit.values[mask], "v": v[mask]})
    return df.groupby("unit").v.mean()


B_SPIN = 199


def rotation_surrogate(xy_sec, v_sec, rng):
    """Spin-style spatial surrogate: rotate and shift a section's coordinates, take the values of the nearest original locations."""
    c = xy_sec.mean(0); th = rng.uniform(0, 2 * np.pi)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    span = np.ptp(xy_sec, 0)
    moved = (xy_sec - c) @ R.T + c + rng.uniform(-0.25, 0.25, 2) * span
    _, j = NearestNeighbors(n_neighbors=1).fit(xy_sec).kneighbors(moved)
    return v_sec[j[:, 0]]


def rotated_gene(d, v, rng):
    vs = v.copy()
    for _, ii in d.obs.groupby("section").indices.items():
        vs[ii] = rotation_surrogate(d.obs[["x", "y"]].values[ii], v[ii], rng)
    return vs


def rotated_labels(d, labels, rng):
    lab = np.array(labels, dtype=object).copy()
    for _, ii in d.obs.groupby("section").indices.items():
        lab[ii] = rotation_surrogate(d.obs[["x", "y"]].values[ii], np.asarray(labels, dtype=object)[ii], rng)
    return lab


def spin_p(stat_fn, d, rng, what="gene", gene=None, B=B_SPIN):
    """Spin (rotation) permutation p within each tissue section: the observed statistic against statistics recomputed after
    rotating the gene map (what='gene') or the niche map (what='niche'). One-sided: larger = more support."""
    v = gene_vec(d, gene) if gene else None; lab = d.obs.niche.values
    obs = stat_fn(v, lab)
    if not np.isfinite(obs): return np.nan, 1.0
    null = []
    for _ in range(B):
        null.append(stat_fn(rotated_gene(d, v, rng), lab) if what == "gene" else stat_fn(v, rotated_labels(d, lab, rng)))
    null = np.array([x for x in null if np.isfinite(x)])
    return float(obs), float((1 + np.sum(null >= obs)) / (1 + len(null)))


def to_json(o):
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, np.bool_): return bool(o)
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, (set, tuple)): return list(o)
    return str(o)
