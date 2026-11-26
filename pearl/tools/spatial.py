"""Pearl test library for SPATIAL data (cell or spot resolution, with coordinates).

Every tool takes (d, c, rng, **params) and returns a dict with
    test (str), stat, p, gene_involving (bool), params (dict)      -- or skipped=True + note (applicability, decided BEFORE running)
The agent chooses the tool and its comparison objects; the engine supplies the calibrated null:
    * >= 4 replication units  -> unit-level paired Wilcoxon / Mann-Whitney / Spearman / distance correlation
    * < 4 units               -> spin null: rotate the gene map (or the region map) within each section, B = 199
p is one-sided in the claimed direction for gene tests (N1 always 'up').
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.neighbors import NearestNeighbors

from ..data import gene_vec as _gene_vec, in_celltype as _in_celltype, unit_means as _unit_means, one_sided, spin_p, rotation_surrogate as _rotation_surrogate

MIN_CELLS = 10


# ----------------------------------------------------------------------------- helpers

def _celltype_mask(d, types):
    if types in (None, "all_other", "all"): return None
    if isinstance(types, str): types = [types]
    m = np.zeros(len(d.obs), bool)
    for t in types: m |= _in_celltype(d, t)
    return m


def _region_mask(d, labels):
    if labels in (None, "all_other", "all"): return None
    if isinstance(labels, str): labels = [labels]
    return d.obs.niche.isin(labels).values


def _target_ref(d, target, reference):
    inX = _in_celltype(d, target)
    ref = _celltype_mask(d, reference)
    ref = ~inX if ref is None else (ref & ~inX)
    return inX, ref


def _in_out(d, region_in, region_out):
    inN = _region_mask(d, region_in)
    if inN is None: return None, None
    out = _region_mask(d, region_out)
    out = ~inN if out is None else (out & ~inN)
    return inN, out


def _skip(name, note, **params):
    return dict(test=name, skipped=True, note=note, p=np.nan, stat=np.nan, params=params)


def _many_units(d): return d.obs.unit.nunique() >= 4


def _paired_units(d, mask_a, mask_b, v, dirn, name, gene_involving, params, min_units=4):
    a = _unit_means(d, mask_a, v); b = _unit_means(d, mask_b, v); u = a.index.intersection(b.index)
    if len(u) < min_units: return _skip(name, f"only {len(u)} units with both groups", **params)
    diff = (a[u] - b[u]).values
    if np.allclose(diff, 0): return _skip(name, "no variation across units", **params)
    s, p = stats.wilcoxon(diff); stat = float(np.median(diff))
    return dict(test=name + " (paired Wilcoxon over units)", stat=stat, p=one_sided(p, stat, dirn), n_units=int(len(u)),
                gene_involving=gene_involving, params=params)


def _spin(d, rng, stat_fn, what, gene, dirn, name, gene_involving, params):
    """Spin null; stat_fn(v, lab) must be signed so that larger = more support in the claimed direction."""
    sign = -1.0 if dirn == "down" else 1.0
    stat, p = spin_p(lambda vv, lab: sign * stat_fn(vv, lab), d, rng, what, gene)
    return dict(test=name + f" (spin null, {what} map rotated)", stat=float(sign * stat) if np.isfinite(stat) else np.nan, p=float(p),
                gene_involving=gene_involving, params=params)


# ----------------------------------------------------------------------------- N1: gene -> cell

def t_specificity(d, c, rng, target=None, reference="all_other"):
    """Gene is higher in `target` cells than in `reference` cells (default: all other cells)."""
    target = target or c["cell_type"]; g = c["gene"]; v = _gene_vec(d, g); P = dict(target=target, reference=reference)
    name = f"specificity: {g} in {target} vs {reference}"
    if d.resolution == "spot":
        if target not in d.props.columns: return _skip(name, f"{target} not in deconvolution", **P)
        prop = d.props[target].values
        if reference not in (None, "all_other", "all"):
            refs = [reference] if isinstance(reference, str) else reference
            refs = [r for r in refs if r in d.props.columns]
            if not refs: return _skip(name, "reference types not in deconvolution", **P)
            prop = prop - d.props[refs].values.sum(1)
        r_obs = stats.spearmanr(v, prop)[0]; null = []
        for _ in range(99):
            vs = v.copy()
            for s, ii in d.obs.groupby("section").indices.items():
                vs[ii] = _rotation_surrogate(d.obs[["x", "y"]].values[ii], v[ii], rng)
            null.append(stats.spearmanr(vs, prop)[0])
        null = np.array(null); p = (1 + np.sum(null >= r_obs)) / (1 + len(null))
        return dict(test=name + " (Spearman with deconvolved proportion, spin null)", stat=float(r_obs), p=float(p), gene_involving=True, params=P)
    inX, ref = _target_ref(d, target, reference)
    if inX.sum() < MIN_CELLS or ref.sum() < MIN_CELLS: return _skip(name, "too few cells", **P)
    if _many_units(d): return _paired_units(d, inX, ref, v, "up", name, True, P)
    return _spin(d, rng, lambda vv, lab: vv[inX].mean() - vv[ref].mean(), "gene", g, "up", name, True, P)


def t_program_coexpr(d, c, rng, target=None, n_markers=20):
    """Within `target` cells the gene co-varies with the cell type's identity program (top markers, gene excluded)."""
    target = target or c["cell_type"]; g = c["gene"]; v = _gene_vec(d, g); inX = _in_celltype(d, target)
    P = dict(target=target, n_markers=n_markers); name = f"program co-expression: {g} ~ {target} identity program"
    sub = np.flatnonzero(inX)
    if len(sub) < 30 or (~inX).sum() < 30: return _skip(name, "too few cells", **P)
    rest = rng.choice(np.flatnonzero(~inX), min(20000, int((~inX).sum())), replace=False)
    subX = rng.choice(sub, min(20000, len(sub)), replace=False)
    mx = np.asarray(d.X[subX].mean(0)).ravel(); mr = np.asarray(d.X[rest].mean(0)).ravel()
    order = np.argsort(-(mx - mr)); markers = [i for i in order if d.genes[i] != g][:n_markers]
    score = np.asarray(d.X[sub][:, markers].mean(1)).ravel(); P["program"] = [d.genes[i] for i in markers[:8]]
    if _many_units(d):
        rs = []
        for u, ii in pd.Series(d.obs.unit.values[sub]).groupby(d.obs.unit.values[sub]).indices.items():
            if len(ii) >= 20 and np.std(v[sub][ii]) > 0: rs.append(stats.spearmanr(v[sub][ii], score[ii])[0])
        rs = np.array([r for r in rs if np.isfinite(r)])
        if len(rs) < 4: return _skip(name, "too few units", **P)
        st, p = stats.wilcoxon(rs); med = float(np.median(rs))
        return dict(test=name + " (per-unit Spearman > 0, Wilcoxon over units)", stat=med, p=one_sided(p, med, "up"), gene_involving=True, params=P)
    return _spin(d, rng, lambda vv, lab: stats.spearmanr(vv[sub], score)[0], "gene", g, "up", name, True, P)


def t_local_contrast(d, c, rng, target=None, reference="all_other", k=6):
    """Gene in `target` cells minus gene in their k nearest `reference` (non-target) neighbours — controls regional confounding."""
    target = target or c["cell_type"]; g = c["gene"]; v = _gene_vec(d, g)
    P = dict(target=target, reference=reference, k=k); name = f"local contrast: {g} in {target} vs adjacent {reference}"
    if d.resolution == "spot": return _skip(name, "not applicable to spot data", **P)
    inX, ref = _target_ref(d, target, reference)
    nb = {}
    for s, ii in d.obs.groupby("section").indices.items():
        xi = ii[inX[ii]]; oi = ii[ref[ii]]
        if len(xi) < MIN_CELLS or len(oi) < MIN_CELLS: continue
        _, j = NearestNeighbors(n_neighbors=min(k, len(oi))).fit(d.obs[["x", "y"]].values[oi]).kneighbors(d.obs[["x", "y"]].values[xi])
        nb[s] = (xi, oi[j])
    if not nb: return _skip(name, "no section with enough target and reference cells", **P)
    def contrast(vv, lab=None, per_unit=False):
        diffs, units = [], []
        for s, (xi, nj) in nb.items(): diffs.append(vv[xi] - vv[nj].mean(1)); units.append(d.obs.unit.values[xi])
        dd = np.concatenate(diffs)
        return pd.Series(dd).groupby(np.concatenate(units)).mean() if per_unit else float(dd.mean())
    if _many_units(d):
        pu = contrast(v, per_unit=True)
        if len(pu) < 4: return _skip(name, "too few units", **P)
        st, p = stats.wilcoxon(pu.values); med = float(np.median(pu))
        return dict(test=name + " (per-unit mean, Wilcoxon over units)", stat=med, p=one_sided(p, med, "up"), gene_involving=True, params=P)
    return _spin(d, rng, lambda vv, lab: contrast(vv), "gene", g, "up", name, True, P)


def t_marker_auroc(d, c, rng, target=None, reference="all_other"):
    """AUROC of the gene for `target` vs `reference` cells, per unit; tests AUROC > 0.5 across units."""
    target = target or c["cell_type"]; g = c["gene"]; v = _gene_vec(d, g); P = dict(target=target, reference=reference)
    name = f"marker AUROC: {g} separates {target} from {reference}"
    if d.resolution == "spot": return _skip(name, "not applicable to spot data", **P)
    inX, ref = _target_ref(d, target, reference)
    def auc(mask_a, mask_b, vv):
        a, b = vv[mask_a], vv[mask_b]
        if len(a) < MIN_CELLS or len(b) < MIN_CELLS: return np.nan
        r = stats.rankdata(np.concatenate([a, b])); return (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))
    if _many_units(d):
        aucs = []
        for u, ii in d.obs.groupby("unit").indices.items():
            x = auc(inX[ii], ref[ii], v[ii])
            if np.isfinite(x): aucs.append(x)
        if len(aucs) < 4: return _skip(name, "too few units", **P)
        st, p = stats.wilcoxon(np.array(aucs) - 0.5); med = float(np.median(aucs))
        return dict(test=name + " (per-unit AUROC vs 0.5, Wilcoxon over units)", stat=med, p=one_sided(p, med - 0.5, "up"), gene_involving=True, params=P)
    return _spin(d, rng, lambda vv, lab: auc(inX, ref, vv), "gene", g, "up", name, True, P)


# ----------------------------------------------------------------------------- N2: cell -> niche

def t_state_in_region(d, c, rng, target=None, region_in=None, region_out="all_other"):
    """Gene in `target` cells inside `region_in` vs inside `region_out` (default: everywhere else)."""
    target = target or c["cell_type"]; region_in = region_in or c["niche"]; g = c["gene"]; dirn = c["direction"]
    P = dict(target=target, region_in=region_in, region_out=region_out); name = f"state in region: {g} in {target}, {region_in} vs {region_out}"
    v = _gene_vec(d, g); inX = _in_celltype(d, target); inN, out = _in_out(d, region_in, region_out)
    if inN is None or inN.sum() == 0 or out.sum() == 0: return _skip(name, "region labels not found", **P)
    if (inX & inN).sum() < MIN_CELLS or (inX & out).sum() < MIN_CELLS: return _skip(name, "too few target cells in one region", **P)
    if _many_units(d): return _paired_units(d, inX & inN, inX & out, v, dirn, name, True, P)
    rin = [region_in] if isinstance(region_in, str) else list(region_in)
    rout = None if region_out in (None, "all_other", "all") else ([region_out] if isinstance(region_out, str) else list(region_out))
    def st(vv, lab):
        L = pd.Series(lab); a = L.isin(rin).values; b = ~a if rout is None else L.isin(rout).values
        return vv[inX & a].mean() - vv[inX & b].mean()
    return _spin(d, rng, st, "gene", g, dirn, name, True, P)


def t_abundance_in_region(d, c, rng, target=None, region_in=None, region_out="all_other"):
    """`target` cell-type fraction inside `region_in` vs inside `region_out`. Gene-independent."""
    target = target or c["cell_type"]; region_in = region_in or c["niche"]
    P = dict(target=target, region_in=region_in, region_out=region_out); name = f"abundance in region: {target} fraction, {region_in} vs {region_out}"
    inN, out = _in_out(d, region_in, region_out)
    if inN is None or inN.sum() < MIN_CELLS or out.sum() < MIN_CELLS: return _skip(name, "region labels not found / too small", **P)
    frac = d.props[target].values if d.resolution == "spot" else (d.obs.cell_type == target).values.astype(float)
    if d.resolution == "spot" and target not in d.props.columns: return _skip(name, "target not in deconvolution", **P)
    if _many_units(d): return _paired_units(d, inN, out, frac, "up", name, False, P)
    rin = [region_in] if isinstance(region_in, str) else region_in
    rout = None if region_out in (None, "all_other", "all") else ([region_out] if isinstance(region_out, str) else region_out)
    def st(vv, lab):
        L = pd.Series(lab); a = L.isin(rin).values; b = ~a if rout is None else L.isin(rout).values
        return frac[a].mean() - frac[b].mean()
    return _spin(d, rng, st, "niche", None, "up", name, False, P)


def t_distance_gradient(d, c, rng, target=None, region_in=None, max_dist_frac=None):
    """Gene in `target` cells outside the region decreases with distance to `region_in` (optionally within max_dist_frac of section span)."""
    target = target or c["cell_type"]; region_in = region_in or c["niche"]; g = c["gene"]; dirn = c["direction"]
    P = dict(target=target, region_in=region_in, max_dist_frac=max_dist_frac); name = f"distance gradient: {g} in {target} vs distance to {region_in}"
    v = _gene_vec(d, g); inX = _in_celltype(d, target); inN = _region_mask(d, region_in)
    if inN is None: return _skip(name, "region labels not found", **P)
    sel = {}
    for s, ii in d.obs.groupby("section").indices.items():
        nn = ii[inN[ii]]; xi = ii[inX[ii] & ~inN[ii]]
        if len(nn) < 5 or len(xi) < 30: continue
        dist, _ = NearestNeighbors(n_neighbors=1).fit(d.obs[["x", "y"]].values[nn]).kneighbors(d.obs[["x", "y"]].values[xi])
        dist = dist[:, 0]
        if max_dist_frac:
            span = np.ptp(d.obs[["x", "y"]].values[ii], 0).max(); keep = dist <= max_dist_frac * span
            if keep.sum() < 30: continue
            xi, dist = xi[keep], dist[keep]
        sel[s] = (xi, dist)
    if not sel: return _skip(name, "no section with region and enough target cells", **P)
    sign = -1.0 if dirn == "down" else 1.0                # 'up' => gene falls with distance => negative rho supports
    if _many_units(d):
        zs = []
        for s, (xi, dist) in sel.items():
            r = stats.spearmanr(v[xi], dist)[0]
            if np.isfinite(r): zs.append(np.arctanh(np.clip(r, -0.999, 0.999)) * np.sqrt(max(len(xi) - 3, 1)))
        if not zs: return _skip(name, "no finite correlations", **P)
        z = float(np.sum(zs) / np.sqrt(len(zs))); p = stats.norm.cdf(sign * z)
        return dict(test=name + " (Spearman, Fisher-z over sections)", stat=z, p=float(p), n_sections=len(zs), gene_involving=True, params=P)
    def grad(vv, lab=None):
        out = [-stats.spearmanr(vv[xi], dist)[0] for xi, dist in sel.values()]
        return float(np.nanmean(out)) if out else np.nan
    stat, p = spin_p(lambda vv, lab: sign * grad(vv), d, rng, "gene", g, B=99)
    return dict(test=name + " (spin null, gene map rotated)", stat=float(sign * stat), p=float(p), gene_involving=True, params=P)


def t_gene_high_fraction_in_region(d, c, rng, target=None, region_in=None, region_out="all_other", threshold=0.0):
    """Fraction of `target` cells expressing the gene above `threshold`, inside vs outside the region (prevalence, not mean level)."""
    target = target or c["cell_type"]; region_in = region_in or c["niche"]; g = c["gene"]; dirn = c["direction"]
    P = dict(target=target, region_in=region_in, region_out=region_out, threshold=threshold)
    name = f"gene-high prevalence in region: share of {target} with {g}>{threshold}, {region_in} vs {region_out}"
    v = (_gene_vec(d, g) > threshold).astype(float); inX = _in_celltype(d, target); inN, out = _in_out(d, region_in, region_out)
    if inN is None or (inX & inN).sum() < MIN_CELLS or (inX & out).sum() < MIN_CELLS: return _skip(name, "too few target cells in one region", **P)
    if _many_units(d): return _paired_units(d, inX & inN, inX & out, v, dirn, name, True, P)
    rin = [region_in] if isinstance(region_in, str) else region_in
    return _spin(d, rng, lambda vv, lab: (vv[inX & pd.Series(lab).isin(rin).values] > threshold).mean() - (vv[inX & ~pd.Series(lab).isin(rin).values] > threshold).mean(),
                 "gene", g, dirn, name, True, P)


def t_state_vs_reference_type_in_region(d, c, rng, target=None, reference=None, region_in=None):
    """Inside `region_in`, gene in `target` cells vs gene in `reference` cell type — is the niche state specific to the target type?"""
    target = target or c["cell_type"]; region_in = region_in or c["niche"]; g = c["gene"]
    P = dict(target=target, reference=reference, region_in=region_in)
    name = f"target-specific niche state: {g} in {target} vs in {reference}, inside {region_in}"
    if not reference: return _skip(name, "reference cell type required", **P)
    v = _gene_vec(d, g); inX = _in_celltype(d, target); ref = _celltype_mask(d, reference); inN = _region_mask(d, region_in)
    if inN is None or ref is None: return _skip(name, "labels not found", **P)
    ref = ref & ~inX
    if (inX & inN).sum() < MIN_CELLS or (ref & inN).sum() < MIN_CELLS: return _skip(name, "too few cells of a type inside region", **P)
    if _many_units(d): return _paired_units(d, inX & inN, ref & inN, v, "up", name, True, P)
    return _spin(d, rng, lambda vv, lab: vv[inX & inN].mean() - vv[ref & inN].mean(), "gene", g, "up", name, True, P)


def t_neighbour_composition(d, c, rng, target=None, neighbour_type=None, region_in=None, region_out="all_other", k=10):
    """Among `target` cells, the share of their k nearest neighbours that are `neighbour_type`, inside vs outside the region. Gene-independent."""
    target = target or c["cell_type"]; region_in = region_in or c["niche"]
    P = dict(target=target, neighbour_type=neighbour_type, region_in=region_in, region_out=region_out, k=k)
    name = f"neighbour composition: {neighbour_type} share around {target}, {region_in} vs {region_out}"
    if d.resolution == "spot" or not neighbour_type: return _skip(name, "cell resolution and neighbour_type required", **P)
    inX = _in_celltype(d, target); nbm = _in_celltype(d, neighbour_type); inN, out = _in_out(d, region_in, region_out)
    if inN is None: return _skip(name, "region labels not found", **P)
    share = np.full(len(d.obs), np.nan)
    for s, ii in d.obs.groupby("section").indices.items():
        xi = ii[inX[ii]]
        if len(xi) < MIN_CELLS or len(ii) <= k: continue
        _, j = NearestNeighbors(n_neighbors=k + 1).fit(d.obs[["x", "y"]].values[ii]).kneighbors(d.obs[["x", "y"]].values[xi])
        share[xi] = nbm[ii[j[:, 1:]]].mean(1)
    ok = np.isfinite(share)
    if (ok & inN).sum() < MIN_CELLS or (ok & out).sum() < MIN_CELLS: return _skip(name, "too few target cells", **P)
    if _many_units(d): return _paired_units(d, ok & inN, ok & out, np.nan_to_num(share), "up", name, False, P)
    rin = [region_in] if isinstance(region_in, str) else region_in
    return _spin(d, rng, lambda vv, lab: np.nanmean(share[ok & pd.Series(lab).isin(rin).values]) - np.nanmean(share[ok & ~pd.Series(lab).isin(rin).values]),
                 "niche", None, "up", name, False, P)


# ----------------------------------------------------------------------------- N3: niche -> phenotype / time

def _unit_features(d, c, target, region_in, region_out, threshold):
    g = c["gene"]; v = _gene_vec(d, g); inX = _in_celltype(d, target); inN, out = _in_out(d, region_in, region_out)
    if inN is None: return None
    xy = d.obs[["x", "y"]].values
    rows = []
    for u, ii in d.obs.groupby("unit").indices.items():
        xn = ii[inX[ii] & inN[ii]]; xo = ii[inX[ii] & out[ii]]
        r = dict(unit=u, n_xn=len(xn),
                 state=v[xn].mean() if len(xn) >= 5 else np.nan,
                 state_out=v[xo].mean() if len(xo) >= 5 else np.nan,
                 abundance=(inX[ii] & inN[ii]).sum() / max(1, inN[ii].sum()),
                 niche_size=inN[ii].mean(),
                 prevalence=(v[xn] > threshold).mean() if len(xn) >= 5 else np.nan)
        r["contrast"] = r["state"] - r["state_out"] if np.isfinite(r["state"]) and np.isfinite(r["state_out"]) else np.nan
        # per-unit gradient slope: Spearman(gene in target outside region, distance to region), pooled over the unit's sections
        rs = []
        for s, jj in pd.Series(ii).groupby(d.obs.section.values[ii]).indices.items():
            jj = ii[jj]; nn = jj[inN[jj]]; xi = jj[inX[jj] & ~inN[jj]]
            if len(nn) >= 5 and len(xi) >= 30:
                dist, _ = NearestNeighbors(n_neighbors=1).fit(xy[nn]).kneighbors(xy[xi]); rr = stats.spearmanr(v[xi], dist[:, 0])[0]
                if np.isfinite(rr): rs.append(-rr)
        r["gradient_slope"] = float(np.mean(rs)) if rs else np.nan
        rows.append(r)
    t = pd.DataFrame(rows).set_index("unit")
    key = "group" if d.task == "B" else "time"
    t[key] = d.obs.groupby("unit")[key].first().reindex(t.index)
    if "batch" in d.obs.columns: t["batch"] = d.obs.groupby("unit")["batch"].first().reindex(t.index)
    return t


FEATURES = {
    "state": ("mean gene in target cells inside region, per unit", True),
    "contrast": ("(gene in target inside region) - (gene in target outside region), per unit  [niche-specific induction]", True),
    "prevalence": ("share of target cells inside region with gene > threshold, per unit", True),
    "gradient_slope": ("per-unit strength of the gene's decline with distance from the region", True),
    "abundance": ("target cell-type fraction inside region, per unit", False),
    "niche_size": ("region fraction of the section, per unit", False),
}


def t_unit_feature_vs_phenotype(d, c, rng, feature="state", target=None, region_in=None, region_out="all_other", threshold=0.0):
    """Per-unit summary `feature` tested against phenotype (task B: Mann-Whitney over patients) or time (task C: Spearman / distance correlation over animals)."""
    if feature not in FEATURES: return _skip(f"unit feature {feature}", "unknown feature", feature=feature)
    target = target or c["cell_type"]; region_in = region_in or c["niche"]
    P = dict(feature=feature, target=target, region_in=region_in, region_out=region_out, threshold=threshold)
    desc, gene_inv = FEATURES[feature]; name = f"{feature} ~ {'phenotype' if d.task == 'B' else 'time'}: {desc}"
    t = _unit_features(d, c, target, region_in, region_out, threshold)
    if t is None: return _skip(name, "region labels not found", **P)
    t = t.dropna(subset=[feature])
    dirn = c["direction"] if feature != "niche_size" else "change"
    if d.task == "B":
        up, down = c["_pheno_up"], c["_pheno_down"]
        a, b = t.loc[t.group == up, feature], t.loc[t.group == down, feature]
        if len(a) < 3 or len(b) < 3: return _skip(name, f"units {len(a)} vs {len(b)} (feature undefined where the cell type is absent from the region)", **P)
        s, p = stats.mannwhitneyu(a, b, alternative="two-sided"); stat = float(a.median() - b.median())
        return dict(test=name + f" (Mann-Whitney over patients, {up} vs {down})", stat=stat, p=one_sided(p, stat, dirn), n=f"{len(a)} vs {len(b)}", gene_involving=gene_inv, params=P)
    if len(t) < 5: return _skip(name, f"{len(t)} units", **P)
    if d.meta.get("time_kind") == "nonmonotone":
        import dcor
        x, y = t[feature].values.astype(float), t.time.values.astype(float)
        res = dcor.independence.distance_covariance_test(x, y, num_resamples=999, random_state=int(rng.integers(1e9)))
        return dict(test=name + " (distance correlation over animals, permutation)", stat=float(dcor.distance_correlation(x, y)), p=float(res.pvalue), n=len(t), gene_involving=gene_inv, params=P)
    r, p = stats.spearmanr(t[feature], t.time)
    return dict(test=name + " (Spearman over animals)", stat=float(r), p=one_sided(p, r, dirn), n=len(t), gene_involving=gene_inv, params=P)


def t_pseudobulk_de_with_covariate(d, c, rng, target=None, region_in=None, region_out="all_other", covariate="batch"):
    """Per-unit gene mean in target cells inside region regressed on phenotype with a covariate (e.g. batch/run) — OLS t-test. Task B only."""
    target = target or c["cell_type"]; region_in = region_in or c["niche"]
    P = dict(target=target, region_in=region_in, covariate=covariate); name = f"pseudobulk DE with covariate {covariate}: gene in {target} inside {region_in} ~ phenotype"
    if d.task != "B": return _skip(name, "task B only", **P)
    if covariate not in d.obs.columns: return _skip(name, f"no covariate column {covariate}", **P)
    t = _unit_features(d, c, target, region_in, region_out, 0.0)
    if t is None: return _skip(name, "region labels not found", **P)
    t = t.dropna(subset=["state"])
    up, down = c["_pheno_up"], c["_pheno_down"]; t = t[t.group.isin([up, down])]
    if (t.group == up).sum() < 3 or (t.group == down).sum() < 3: return _skip(name, "too few units per group", **P)
    import statsmodels.formula.api as smf
    t = t.assign(y=t.state.astype(float), pheno=(t.group == up).astype(int), cov=t[covariate].astype(str))
    if t["cov"].nunique() < 2: return _skip(name, "covariate has one level", **P)
    fit = smf.ols("y ~ pheno + C(cov)", data=t).fit()
    stat = float(fit.params["pheno"]); p2 = float(fit.pvalues["pheno"])
    return dict(test=name + " (OLS, phenotype effect adjusted for covariate)", stat=stat, p=one_sided(p2, stat, c["direction"]), n=len(t), gene_involving=True, params=P)


# ----------------------------------------------------------------------------- catalogue

TOOLS = {
    "N1_gene_to_cell": {
        "specificity": (t_specificity, "gene in target cells vs reference cells (default all other cells)", {"target": "cell type", "reference": "cell type | list | 'all_other'"}),
        "program_coexpr": (t_program_coexpr, "gene tracks the target's identity program within target cells (identity gene vs state gene)", {"target": "cell type", "n_markers": "int"}),
        "local_contrast": (t_local_contrast, "gene in target cells vs their spatially adjacent reference cells (cell resolution only)", {"target": "cell type", "reference": "cell type | list | 'all_other'", "k": "int"}),
        "marker_auroc": (t_marker_auroc, "per-unit AUROC of the gene for target vs reference cells (cell resolution only)", {"target": "cell type", "reference": "cell type | list | 'all_other'"}),
    },
    "N2_cell_to_niche": {
        "state_in_region": (t_state_in_region, "gene in target cells inside region_in vs inside region_out", {"target": "cell type", "region_in": "niche label | list", "region_out": "niche label | list | 'all_other'"}),
        "abundance_in_region": (t_abundance_in_region, "target cell fraction inside region_in vs region_out (gene-independent)", {"target": "cell type", "region_in": "niche label | list", "region_out": "niche label | list | 'all_other'"}),
        "distance_gradient": (t_distance_gradient, "gene in target cells declines with distance to region_in", {"target": "cell type", "region_in": "niche label | list", "max_dist_frac": "float 0-1 or null"}),
        "gene_high_fraction_in_region": (t_gene_high_fraction_in_region, "share of target cells expressing the gene, inside vs outside region", {"target": "cell type", "region_in": "niche label | list", "region_out": "...", "threshold": "float"}),
        "state_vs_reference_type_in_region": (t_state_vs_reference_type_in_region, "inside the region, gene in target cells vs gene in a reference cell type", {"target": "cell type", "reference": "cell type | list", "region_in": "niche label | list"}),
        "neighbour_composition": (t_neighbour_composition, "share of a neighbour cell type around target cells, inside vs outside region (gene-independent, cell resolution)", {"target": "cell type", "neighbour_type": "cell type", "region_in": "...", "region_out": "...", "k": "int"}),
    },
    "N3_niche_to_phenotype": {
        "unit_feature_vs_phenotype": (t_unit_feature_vs_phenotype, "a per-unit summary tested across patients/animals; feature in " + ", ".join(f"'{k}'" for k in FEATURES), {"feature": "|".join(FEATURES), "target": "cell type", "region_in": "niche label | list", "region_out": "...", "threshold": "float"}),
        "pseudobulk_de_with_covariate": (t_pseudobulk_de_with_covariate, "per-unit gene mean ~ phenotype adjusted for a covariate such as batch (task B)", {"target": "cell type", "region_in": "...", "region_out": "...", "covariate": "obs column"}),
    },
}


def run_tool(node, tool, d, c, rng, params):
    fn = TOOLS[node][tool][0]
    try:
        r = fn(d, c, rng, **{k: v for k, v in (params or {}).items() if v is not None})
    except TypeError as e:
        r = _skip(f"{tool}", f"bad parameters: {e}", **(params or {})); r["tool"] = tool; r["gene_involving"] = False; return r
    except Exception as e:
        r = _skip(f"{tool}", f"error: {type(e).__name__}: {str(e)[:120]}", **(params or {})); r["tool"] = tool; r["gene_involving"] = False; return r
    r["tool"] = tool; r.setdefault("params", params or {}); r.setdefault("gene_involving", False)
    return r


def catalogue_text(node, d):
    lines = []
    for name, (fn, desc, schema) in TOOLS[node].items():
        lines.append(f"- {name}: {desc}\n    params: {schema}")
    if node == "N3_niche_to_phenotype":
        lines.append("  feature meanings: " + "; ".join(f"{k} = {v[0]}" for k, v in FEATURES.items()))
    return "\n".join(lines)


def tools_for(d):
    return TOOLS
