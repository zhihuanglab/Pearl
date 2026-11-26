"""Pearl test library for SINGLE-CELL (non-spatial) data: chain gene -> cell type -> COMPARTMENT (organ / species) -> phenotype/time.

Data contract (PearlDataset, resolution 'sc'): obs has cell_type, niche (= compartment), unit (= sample/library), section (= unit),
group (phenotype; task B) or time (task C), optional batch (= model/strain/species covariate). No coordinates.
d.X = log-normalised; d.counts (optional, csr) = raw counts for pseudobulk DE.
The cross-species task (S) uses the same library with species as the compartment and developmental time as the trend.

Every tool: (d, c, rng, **params) -> dict(test, stat, p, gene_involving, params) or skipped=True + note (decided before running).
Calibration rule: everything is inferred at the UNIT (sample) level - per-unit summaries, then rank tests / OLS with covariate /
pseudobulk NB GLM. Cell-level p-values are never produced.
"""
from __future__ import annotations
import numpy as np, pandas as pd
from scipy import stats
from ..data import gene_vec as _gene_vec, in_celltype as _in_celltype, one_sided

MIN_CELLS_UNIT, MIN_UNITS = 5, 3


def _skip(name, note, **P): return dict(test=name, skipped=True, note=note, p=np.nan, stat=np.nan, params=P)
def _ctmask(d, types):
    if types in (None, "all_other", "all"): return None
    m = np.zeros(len(d.obs), bool)
    for t in ([types] if isinstance(types, str) else types): m |= (d.obs.cell_type == t).values
    return m
def _cmask(d, comps):
    if comps in (None, "all_other", "all"): return None
    return d.obs.niche.isin([comps] if isinstance(comps, str) else comps).values
def _unit_stat(d, mask, v, fn="mean", minc=MIN_CELLS_UNIT):
    df = pd.DataFrame({"u": d.obs.unit.values[mask], "v": v[mask]}); g = df.groupby("u").v
    s = g.agg(fn); n = g.size(); return s[n >= minc]
def _paired(a, b, dirn, name, gi, P):
    u = a.index.intersection(b.index)
    if len(u) < MIN_UNITS + 1: return _skip(name, f"only {len(u)} units with both groups", **P)
    diff = (a[u] - b[u]).values
    if np.allclose(diff, 0): return _skip(name, "no variation", **P)
    _, p = stats.wilcoxon(diff); st = float(np.median(diff))
    return dict(test=name + " (paired Wilcoxon over units)", stat=st, p=one_sided(p, st, dirn), n_units=int(len(u)), gene_involving=gi, params=P)
def _unpaired(a, b, dirn, name, gi, P):
    if len(a) < MIN_UNITS or len(b) < MIN_UNITS: return _skip(name, f"units {len(a)} vs {len(b)}", **P)
    _, p = stats.mannwhitneyu(a, b, alternative="two-sided"); st = float(np.median(a) - np.median(b))
    return dict(test=name + " (Mann-Whitney over units)", stat=st, p=one_sided(p, st, dirn), n=f"{len(a)} vs {len(b)}", gene_involving=gi, params=P)


# ----------------------------------------------------------------------------- N1 gene -> cell type

def t_specificity(d, c, rng, target=None, reference="all_other", within=None):
    """Gene in target cells vs reference cells, per unit (optionally restricted to compartment `within`)."""
    target = target or c["cell_type"]; g = c["gene"]; v = _gene_vec(d, g); P = dict(target=target, reference=reference, within=within)
    name = f"specificity: {g} in {target} vs {reference}" + (f" within {within}" if within else "")
    inX = (d.obs.cell_type == target).values; ref = _ctmask(d, reference); ref = ~inX if ref is None else (ref & ~inX)
    w = _cmask(d, within)
    if w is not None: inX, ref = inX & w, ref & w
    if inX.sum() < 30 or ref.sum() < 30: return _skip(name, "too few cells", **P)
    return _paired(_unit_stat(d, inX, v), _unit_stat(d, ref, v), "up", name, True, P)


def t_marker_auroc(d, c, rng, target=None, reference="all_other"):
    """Per-unit AUROC of the gene for target vs reference cells; Wilcoxon of AUROC-0.5 over units."""
    target = target or c["cell_type"]; g = c["gene"]; v = _gene_vec(d, g); P = dict(target=target, reference=reference)
    name = f"marker AUROC: {g} separates {target} from {reference}"
    inX = (d.obs.cell_type == target).values; ref = _ctmask(d, reference); ref = ~inX if ref is None else (ref & ~inX)
    aucs = []
    for u, ii in d.obs.groupby("unit").indices.items():
        a, b = v[ii][inX[ii]], v[ii][ref[ii]]
        if len(a) < MIN_CELLS_UNIT or len(b) < MIN_CELLS_UNIT: continue
        r = stats.rankdata(np.concatenate([a, b])); aucs.append((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))
    if len(aucs) < MIN_UNITS + 1: return _skip(name, f"{len(aucs)} units", **P)
    _, p = stats.wilcoxon(np.array(aucs) - 0.5); med = float(np.median(aucs))
    return dict(test=name + " (per-unit AUROC vs 0.5, Wilcoxon over units)", stat=med, p=one_sided(p, med - 0.5, "up"), n_units=len(aucs), gene_involving=True, params=P)


def t_program_coexpr(d, c, rng, target=None, n_markers=20):
    """Within target cells, gene co-varies with the cell type's identity program (top markers, gene excluded); per-unit Spearman, Wilcoxon over units."""
    target = target or c["cell_type"]; g = c["gene"]; v = _gene_vec(d, g); inX = (d.obs.cell_type == target).values
    P = dict(target=target, n_markers=int(n_markers)); name = f"program co-expression: {g} ~ {target} identity program"
    sub = np.flatnonzero(inX)
    if len(sub) < 50 or (~inX).sum() < 50: return _skip(name, "too few cells", **P)
    rest = rng.choice(np.flatnonzero(~inX), min(20000, int((~inX).sum())), replace=False); subX = rng.choice(sub, min(20000, len(sub)), replace=False)
    mx = np.asarray(d.X[subX].mean(0)).ravel(); mr = np.asarray(d.X[rest].mean(0)).ravel()
    markers = [i for i in np.argsort(-(mx - mr)) if d.genes[i] != g][:int(n_markers)]
    score = np.asarray(d.X[sub][:, markers].mean(1)).ravel(); P["program"] = [d.genes[i] for i in markers[:8]]
    rs = []
    for u, ii in pd.Series(d.obs.unit.values[sub]).groupby(d.obs.unit.values[sub]).indices.items():
        if len(ii) >= 20 and np.std(v[sub][ii]) > 0: rs.append(stats.spearmanr(v[sub][ii], score[ii])[0])
    rs = np.array([r for r in rs if np.isfinite(r)])
    if len(rs) < MIN_UNITS + 1: return _skip(name, "too few units", **P)
    _, p = stats.wilcoxon(rs); med = float(np.median(rs))
    return dict(test=name + " (per-unit Spearman > 0, Wilcoxon over units)", stat=med, p=one_sided(p, med, "up"), gene_involving=True, params=P)


def t_detection_specificity(d, c, rng, target=None, reference="all_other", threshold=0.0):
    """Fraction of cells expressing the gene (> threshold): target vs reference, per unit."""
    target = target or c["cell_type"]; g = c["gene"]; v = (_gene_vec(d, g) > threshold).astype(float); P = dict(target=target, reference=reference, threshold=threshold)
    name = f"detection specificity: share of {target} with {g}>{threshold} vs {reference}"
    inX = (d.obs.cell_type == target).values; ref = _ctmask(d, reference); ref = ~inX if ref is None else (ref & ~inX)
    return _paired(_unit_stat(d, inX, v), _unit_stat(d, ref, v), "up", name, True, P)


# ----------------------------------------------------------------------------- N2 cell type -> compartment (organ / species)

def t_state_in_compartment(d, c, rng, target=None, compartment=None, other="all_other"):
    """Gene in target cells inside `compartment` vs the same cell type in other compartments (units differ -> Mann-Whitney over units)."""
    target = target or c["cell_type"]; comp = compartment or c["niche"]; g = c["gene"]; v = _gene_vec(d, g); P = dict(target=target, compartment=comp, other=other)
    name = f"state in compartment: {g} in {target}, {comp} vs {other}"
    inX = (d.obs.cell_type == target).values; inC = _cmask(d, comp); oth = _cmask(d, other); oth = ~inC if oth is None else (oth & ~inC)
    if inC is None or (inX & inC).sum() < 30: return _skip(name, "too few target cells in compartment", **P)
    if (inX & oth).sum() < 30: return _skip(name, f"{target} absent from other compartments (compartment-restricted cell type)", **P)
    return _unpaired(_unit_stat(d, inX & inC, v), _unit_stat(d, inX & oth, v), "up", name, True, P)


def t_abundance_in_compartment(d, c, rng, target=None, compartment=None, other="all_other"):
    """Target cell-type fraction per unit: compartment vs other compartments (gene-independent)."""
    target = target or c["cell_type"]; comp = compartment or c["niche"]; P = dict(target=target, compartment=comp, other=other)
    name = f"abundance in compartment: {target} fraction, {comp} vs {other}"
    inX = (d.obs.cell_type == target).values.astype(float); inC = _cmask(d, comp); oth = _cmask(d, other); oth = ~inC if oth is None else (oth & ~inC)
    if inC is None: return _skip(name, "compartment not found", **P)
    a = _unit_stat(d, inC, inX, minc=50); b = _unit_stat(d, oth, inX, minc=50)
    return _unpaired(a, b, "up", name, False, P)


def t_target_vs_reference_in_compartment(d, c, rng, target=None, reference=None, compartment=None):
    """Inside the compartment, gene in target cells vs in a reference cell type (paired over units)."""
    target = target or c["cell_type"]; comp = compartment or c["niche"]; g = c["gene"]; P = dict(target=target, reference=reference, compartment=comp)
    name = f"target-specific compartment state: {g} in {target} vs {reference} inside {comp}"
    if not reference: return _skip(name, "reference cell type required", **P)
    v = _gene_vec(d, g); inX = (d.obs.cell_type == target).values; ref = _ctmask(d, reference); inC = _cmask(d, comp)
    if inC is None or ref is None: return _skip(name, "labels not found", **P)
    ref = ref & ~inX
    if (inX & inC).sum() < 30 or (ref & inC).sum() < 30: return _skip(name, "too few cells of a type in compartment", **P)
    return _paired(_unit_stat(d, inX & inC, v), _unit_stat(d, ref & inC, v), "up", name, True, P)


def t_compartment_program_conservation(d, c, rng, target=None, compartment=None, other="all_other", n_markers=30):
    """Is the target cell type's identity program (top markers in the compartment) also its program elsewhere? Spearman of marker log-FC vectors between compartments, permutation over genes."""
    target = target or c["cell_type"]; comp = compartment or c["niche"]; P = dict(target=target, compartment=comp, other=other, n_markers=int(n_markers))
    name = f"program conservation: {target} identity program in {comp} vs {other}"
    inX = (d.obs.cell_type == target).values; inC = _cmask(d, comp); oth = _cmask(d, other); oth = ~inC if oth is None else (oth & ~inC)
    if inC is None or (inX & inC).sum() < 50 or (inX & oth).sum() < 50: return _skip(name, "too few target cells in one side", **P)
    def lfc(mask):
        a = rng.choice(np.flatnonzero(mask & inX), min(5000, int((mask & inX).sum())), replace=False); b = rng.choice(np.flatnonzero(mask & ~inX), min(5000, int((mask & ~inX).sum())), replace=False)
        return np.asarray(d.X[a].mean(0)).ravel() - np.asarray(d.X[b].mean(0)).ravel()
    la, lb = lfc(inC), lfc(oth); top = np.argsort(-la)[:int(n_markers)]
    r = stats.spearmanr(la[top], lb[top])[0]; null = [stats.spearmanr(la[top], lb[rng.choice(len(lb), len(top), replace=False)])[0] for _ in range(499)]
    p = (1 + np.sum(np.array(null) >= r)) / 500.0
    return dict(test=name + " (Spearman of marker log-FC, gene-permutation null)", stat=float(r), p=float(p), gene_involving=False, params=P)


# ----------------------------------------------------------------------------- N3 compartment -> phenotype / time

FEATURES = {"state": ("mean gene in target cells in compartment, per unit", True), "prevalence": ("share of target cells in compartment with gene > threshold, per unit", True),
            "abundance": ("target cell-type fraction in compartment, per unit", False)}


def _unit_features(d, c, target, comp, threshold):
    v = _gene_vec(d, c["gene"]); inX = (d.obs.cell_type == target).values; inC = _cmask(d, comp)
    if inC is None: return None
    rows = []
    for u, ii in d.obs.groupby("unit").indices.items():
        if not inC[ii].any(): continue
        xn = ii[inX[ii] & inC[ii]]
        rows.append(dict(unit=u, state=v[xn].mean() if len(xn) >= MIN_CELLS_UNIT else np.nan, prevalence=(v[xn] > threshold).mean() if len(xn) >= MIN_CELLS_UNIT else np.nan,
                         abundance=(inX[ii] & inC[ii]).sum() / max(1, inC[ii].sum()), n=len(xn)))
    t = pd.DataFrame(rows).set_index("unit")
    for k in ("group", "time", "batch"):
        if k in d.obs.columns: t[k] = d.obs.groupby("unit")[k].first().reindex(t.index)
    return t


def _pheno_test(t, feature, c, d, dirn, stratify):
    """Task B: Mann-Whitney over units; if stratify and a batch column exists: per-batch MW combined by Stouffer (weights sqrt(n)); also OLS feature ~ phenotype + C(batch)."""
    up, down = c["_pheno_up"], c["_pheno_down"]; t = t.dropna(subset=[feature]); t = t[t.group.isin([up, down])]
    a, b = t.loc[t.group == up, feature], t.loc[t.group == down, feature]
    if len(a) < MIN_UNITS or len(b) < MIN_UNITS: return None, f"units {len(a)} vs {len(b)}"
    if stratify and "batch" in t.columns and t.batch.nunique() > 1:
        zs, ws = [], []
        for bt, s in t.groupby("batch"):
            aa, bb = s.loc[s.group == up, feature], s.loc[s.group == down, feature]
            if len(aa) < 2 or len(bb) < 2: continue
            _, p2 = stats.mannwhitneyu(aa, bb, alternative="two-sided"); st = float(aa.median() - bb.median())
            p1 = one_sided(p2, st, dirn); zs.append(stats.norm.isf(max(min(p1, 1 - 1e-12), 1e-12))); ws.append(np.sqrt(len(aa) + len(bb)))
        if not zs: return None, "no batch with >=2 units per group"
        z = float(np.dot(ws, zs) / np.sqrt(np.dot(ws, ws))); p = float(stats.norm.sf(z))
        return dict(stat=z, p=p, n=f"{len(a)} vs {len(b)} over {len(zs)} models", method="stratified Mann-Whitney, Stouffer over models"), None
    _, p2 = stats.mannwhitneyu(a, b, alternative="two-sided"); st = float(a.median() - b.median())
    return dict(stat=st, p=one_sided(p2, st, dirn), n=f"{len(a)} vs {len(b)}", method="Mann-Whitney over units"), None


def t_unit_feature_vs_phenotype(d, c, rng, feature="state", target=None, compartment=None, threshold=0.0, stratify=True):
    """Per-unit summary tested against phenotype across units (task B), stratified by model; or against time (task C, Spearman / dCor)."""
    if feature not in FEATURES: return _skip(f"unit feature {feature}", "unknown feature", feature=feature)
    target = target or c["cell_type"]; comp = compartment or c["niche"]; P = dict(feature=feature, target=target, compartment=comp, threshold=threshold, stratify=stratify)
    desc, gi = FEATURES[feature]; name = f"{feature} ~ {'phenotype' if d.task == 'B' else 'time'}: {desc}"
    t = _unit_features(d, c, target, comp, threshold)
    if t is None: return _skip(name, "compartment not found", **P)
    dirn = c["direction"]
    if d.task == "B":
        r, note = _pheno_test(t, feature, c, d, dirn, stratify)
        if r is None: return _skip(name, note, **P)
        return dict(test=name + f" ({r['method']})", stat=r["stat"], p=r["p"], n=r["n"], gene_involving=gi, params=P)
    t = t.dropna(subset=[feature])
    if len(t) < 5: return _skip(name, f"{len(t)} units", **P)
    if d.meta.get("time_kind") == "nonmonotone":
        import dcor; x, y = t[feature].values.astype(float), t.time.values.astype(float)
        res = dcor.independence.distance_covariance_test(x, y, num_resamples=999, random_state=int(rng.integers(1e9)))
        return dict(test=name + " (distance correlation over units, permutation)", stat=float(dcor.distance_correlation(x, y)), p=float(res.pvalue), n=len(t), gene_involving=gi, params=P)
    r, p = stats.spearmanr(t[feature], t.time); return dict(test=name + " (Spearman over units)", stat=float(r), p=one_sided(p, r, dirn), n=len(t), gene_involving=gi, params=P)


def t_feature_vs_phenotype_adjusted(d, c, rng, feature="state", target=None, compartment=None, threshold=0.0, covariate="batch"):
    """OLS: per-unit feature ~ phenotype + C(covariate)  (covariate = model/strain); t-test on the phenotype coefficient."""
    if feature not in FEATURES: return _skip(f"adjusted {feature}", "unknown feature", feature=feature)
    target = target or c["cell_type"]; comp = compartment or c["niche"]; P = dict(feature=feature, target=target, compartment=comp, threshold=threshold, covariate=covariate)
    name = f"{feature} ~ phenotype adjusted for {covariate} (OLS over units)"
    if d.task != "B": return _skip(name, "task B only", **P)
    t = _unit_features(d, c, target, comp, threshold)
    if t is None or covariate not in t.columns: return _skip(name, "compartment or covariate not found", **P)
    up, down = c["_pheno_up"], c["_pheno_down"]; t = t.dropna(subset=[feature]); t = t[t.group.isin([up, down])]
    if (t.group == up).sum() < MIN_UNITS or (t.group == down).sum() < MIN_UNITS: return _skip(name, "too few units per group", **P)
    import statsmodels.formula.api as smf
    t = t.assign(y=t[feature].astype(float), pheno=(t.group == up).astype(int), cov=t[covariate].astype(str))
    fit = smf.ols("y ~ pheno + C(cov)" if t["cov"].nunique() > 1 else "y ~ pheno", data=t).fit()
    st = float(fit.params["pheno"]); p2 = float(fit.pvalues["pheno"])
    return dict(test=name, stat=st, p=one_sided(p2, st, c["direction"]), n=len(t), gene_involving=FEATURES[feature][1], params=P)


def t_pseudobulk_de(d, c, rng, target=None, compartment=None, covariate="batch"):
    """Pseudobulk NB GLM (pydeseq2): raw counts of the gene summed per unit over target cells in the compartment, design ~ covariate + phenotype (task B). Published, replicate-calibrated."""
    target = target or c["cell_type"]; comp = compartment or c["niche"]; g = c["gene"]; P = dict(target=target, compartment=comp, covariate=covariate)
    name = f"pseudobulk DE (pydeseq2): {g} in {target} within {comp} ~ {covariate} + phenotype"
    if d.task != "B": return _skip(name, "task B only", **P)
    if getattr(d, "counts", None) is None: return _skip(name, "raw counts not available", **P)
    inX = (d.obs.cell_type == target).values; inC = _cmask(d, comp)
    if inC is None: return _skip(name, "compartment not found", **P)
    up, down = c["_pheno_up"], c["_pheno_down"]; rows, meta = [], []
    ov = (getattr(d, "_counts_override", None) or {}).get(g); gi = d.gidx[g]
    for u, ii in d.obs.groupby("unit").indices.items():
        sel = ii[inX[ii] & inC[ii]]
        if len(sel) < 10: continue
        row = np.asarray(d.counts[sel].sum(0)).ravel()
        if ov is not None: row[gi] = ov[sel].sum()          # negative-control arm: the focal gene's counts were permuted within units
        rows.append(row); meta.append(dict(unit=u, pheno=d.obs.group.values[ii[0]], cov=str(d.obs[covariate].values[ii[0]]) if covariate in d.obs.columns else "1"))
    if not rows: return _skip(name, "no unit with >=10 target cells in compartment", **P)
    M = pd.DataFrame(np.vstack(rows), columns=d.genes, index=[m["unit"] for m in meta]).round().astype(int); md = pd.DataFrame(meta).set_index("unit")
    md = md[md.pheno.isin([up, down])]; M = M.loc[md.index]
    if (md.pheno == up).sum() < MIN_UNITS or (md.pheno == down).sum() < MIN_UNITS: return _skip(name, f"units {(md.pheno == up).sum()} vs {(md.pheno == down).sum()}", **P)
    keep = M.columns[(M > 0).sum(0) >= 2]; M = M[keep]
    if g not in M.columns: return _skip(name, "gene has no counts in pseudobulks", **P)
    from pydeseq2.dds import DeseqDataSet; from pydeseq2.ds import DeseqStats
    md = md.assign(pheno=pd.Categorical(md.pheno, [down, up]), cov=md["cov"].astype(str))
    design = "~ cov + pheno" if md["cov"].nunique() > 1 else "~ pheno"
    try:
        dds = DeseqDataSet(counts=M, metadata=md, design=design, quiet=True); dds.deseq2()
        st = DeseqStats(dds, contrast=["pheno", up, down], quiet=True); st.summary(); res = st.results_df.loc[g]
    except Exception as e:
        return _skip(name, f"pydeseq2 error: {str(e)[:100]}", **P)
    lfc, p2 = float(res["log2FoldChange"]), float(res["pvalue"])
    if not np.isfinite(p2): return _skip(name, "pydeseq2 returned NaN p", **P)
    return dict(test=name, stat=lfc, p=one_sided(p2, lfc, c["direction"]), n=len(md), gene_involving=True, params=P)


def t_cross_compartment_replication(d, c, rng, feature="state", target=None, compartments=None, threshold=0.0):
    """Does the phenotype effect REPLICATE across compartments? Per-compartment stratified test -> Stouffer combined p (shared effect) and Cochran Q heterogeneity p."""
    if feature not in FEATURES: return _skip("replication", "unknown feature", feature=feature)
    target = target or c["cell_type"]; comps = compartments or sorted(d.obs.niche.unique()); P = dict(feature=feature, target=target, compartments=comps, threshold=threshold)
    name = f"cross-compartment replication of {feature} ~ phenotype over {comps}"
    if d.task != "B": return _skip(name, "task B only", **P)
    zs, ps, used = [], [], []
    for comp in comps:
        t = _unit_features(d, c, target, comp, threshold)
        if t is None: continue
        r, note = _pheno_test(t, feature, c, d, c["direction"], True)
        if r is None: continue
        z = stats.norm.isf(max(min(r["p"], 1 - 1e-12), 1e-12)); zs.append(z); ps.append(r["p"]); used.append(comp)
    if len(zs) < 2: return _skip(name, f"effect estimable in {len(zs)} compartment(s) only", **P)
    zs = np.array(zs); Z = float(zs.sum() / np.sqrt(len(zs))); p = float(stats.norm.sf(Z))
    Q = float(((zs - zs.mean()) ** 2).sum()); pQ = float(stats.chi2.sf(Q, len(zs) - 1))
    return dict(test=name + f" (Stouffer over {len(used)} compartments; heterogeneity Q p={pQ:.3g})", stat=Z, p=p, per_compartment={k: float(v) for k, v in zip(used, ps)}, heterogeneity_p=pQ, gene_involving=FEATURES[feature][1], params=P)


def t_compartment_specificity_of_effect(d, c, rng, feature="state", target=None, compartment=None, threshold=0.0):
    """Is the phenotype effect SPECIFIC to this compartment? OLS feature ~ phenotype * in_compartment + C(batch); one-sided test on the interaction."""
    if feature not in FEATURES: return _skip("specificity of effect", "unknown feature", feature=feature)
    target = target or c["cell_type"]; comp = compartment or c["niche"]; P = dict(feature=feature, target=target, compartment=comp, threshold=threshold)
    name = f"compartment-specific effect: {feature} ~ phenotype x [{comp} vs others] (interaction, OLS over units)"
    if d.task != "B": return _skip(name, "task B only", **P)
    up, down = c["_pheno_up"], c["_pheno_down"]; frames = []
    for cp in sorted(d.obs.niche.unique()):
        t = _unit_features(d, c, target, cp, threshold)
        if t is None: continue
        t = t.dropna(subset=[feature]); t = t[t.group.isin([up, down])]; t["inC"] = int(cp == comp); frames.append(t)
    if not frames: return _skip(name, "no data", **P)
    T = pd.concat(frames)
    if T.inC.sum() < 2 * MIN_UNITS or (T.inC == 0).sum() < 2 * MIN_UNITS: return _skip(name, "too few units inside/outside compartment", **P)
    import statsmodels.formula.api as smf
    T = T.assign(y=T[feature].astype(float), pheno=(T.group == up).astype(int), cov=T["batch"].astype(str) if "batch" in T.columns else "1")
    fit = smf.ols("y ~ pheno * inC" + (" + C(cov)" if T["cov"].nunique() > 1 else ""), data=T).fit()
    st = float(fit.params["pheno:inC"]); p2 = float(fit.pvalues["pheno:inC"])
    return dict(test=name, stat=st, p=one_sided(p2, st, c["direction"]), n=len(T), gene_involving=FEATURES[feature][1], params=P)


TOOLS = {
    "N1_gene_to_cell": {
        "specificity": (t_specificity, "gene in target cells vs reference cells, per unit (optionally within one compartment)", {"target": "cell type", "reference": "cell type | list | 'all_other'", "within": "compartment | null"}),
        "marker_auroc": (t_marker_auroc, "per-unit AUROC of the gene for target vs reference cells", {"target": "cell type", "reference": "cell type | list | 'all_other'"}),
        "program_coexpr": (t_program_coexpr, "gene tracks the target's identity program within target cells (identity vs state gene)", {"target": "cell type", "n_markers": "int"}),
        "detection_specificity": (t_detection_specificity, "share of cells expressing the gene, target vs reference, per unit", {"target": "cell type", "reference": "...", "threshold": "float"}),
    },
    "N2_cell_to_niche": {
        "state_in_compartment": (t_state_in_compartment, "gene in target cells in the compartment vs the same cell type in other compartments", {"target": "cell type", "compartment": "label | list", "other": "label | list | 'all_other'"}),
        "abundance_in_compartment": (t_abundance_in_compartment, "target cell fraction per unit, compartment vs others (gene-independent)", {"target": "cell type", "compartment": "...", "other": "..."}),
        "target_vs_reference_in_compartment": (t_target_vs_reference_in_compartment, "inside the compartment, gene in target vs a reference cell type", {"target": "cell type", "reference": "cell type | list", "compartment": "..."}),
    },   # program_conservation removed from the catalogue: it is invariant to compartment labels (identity programs are consistent under ANY labelling), so it passes under NC_organ and is not evidence for the cell->compartment link
    "N3_niche_to_phenotype": {
        "unit_feature_vs_phenotype": (t_unit_feature_vs_phenotype, "per-unit summary vs phenotype (stratified by model, Stouffer) or vs time; feature in " + ", ".join(f"'{k}'" for k in FEATURES), {"feature": "|".join(FEATURES), "target": "cell type", "compartment": "...", "threshold": "float", "stratify": "bool"}),
        "feature_vs_phenotype_adjusted": (t_feature_vs_phenotype_adjusted, "OLS per-unit feature ~ phenotype + model covariate", {"feature": "|".join(FEATURES), "target": "cell type", "compartment": "...", "threshold": "float", "covariate": "obs column"}),
        "pseudobulk_de": (t_pseudobulk_de, "pydeseq2 NB GLM on per-unit pseudobulk counts ~ model + phenotype (published, replicate-calibrated)", {"target": "cell type", "compartment": "...", "covariate": "obs column"}),
        "cross_compartment_replication": (t_cross_compartment_replication, "does the effect replicate across compartments (Stouffer) and is it heterogeneous (Cochran Q)", {"feature": "|".join(FEATURES), "target": "cell type", "compartments": "list | null", "threshold": "float"}),
        "compartment_specificity_of_effect": (t_compartment_specificity_of_effect, "is the phenotype effect specific to this compartment (phenotype x compartment interaction)", {"feature": "|".join(FEATURES), "target": "cell type", "compartment": "...", "threshold": "float"}),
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
    lines = [f"- {name}: {desc}\n    params: {schema}" for name, (fn, desc, schema) in TOOLS[node].items()]
    if node == "N3_niche_to_phenotype": lines.append("  feature meanings: " + "; ".join(f"{k} = {v[0]}" for k, v in FEATURES.items()))
    return "\n".join(lines)


# ============================================================================= v2 additions: activity-based N1, organ-level N2, phenotype-stratified nulls
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_RES = {}


def _lr():
    if "lr" not in _RES:
        p = f"{_HERE}/resources/lr_mouseconsensus.csv"; _RES["lr"] = pd.read_csv(p) if _os.path.exists(p) else pd.DataFrame(columns=["ligand", "receptor"])
    return _RES["lr"]


def _tri():
    if "tri" not in _RES:
        p = f"{_HERE}/resources/collectri_mouse.csv"; _RES["tri"] = pd.read_csv(p) if _os.path.exists(p) else pd.DataFrame(columns=["source_genesymbol", "target_genesymbol", "is_stimulation", "is_inhibition"])
    return _RES["tri"]


def _match_case(names, universe):
    """map resource symbols onto the dataset's gene symbols case-insensitively (mouse 'Edn1' <-> human 'EDN1')."""
    up = {}
    for g in universe: up.setdefault(g.upper(), g)
    return [up[x.upper()] for x in names if x.upper() in up]


def partners_of(gene, universe=None):
    """(role, partner genes) from the LIANA mouse consensus resource: ligand -> its receptors, receptor -> its ligands. Case-insensitive."""
    lr = _lr(); out = {}; G = gene.upper()
    r = lr[lr.ligand.str.upper() == G].receptor.unique().tolist()
    if r: out["ligand"] = _match_case(r, universe) if universe is not None else r
    l = lr[lr.receptor.str.upper() == G].ligand.unique().tolist()
    if l: out["receptor"] = _match_case(l, universe) if universe is not None else l
    return out


def _unpaired_strat(d, mask_a, mask_b, v, dirn, name, gi, P, strat="group"):
    """Mann-Whitney over units; if a background covariate (phenotype) is present, per-level MW combined by Stouffer so the
    organ contrast is never confounded by the phenotype split."""
    a, b = _unit_stat(d, mask_a, v), _unit_stat(d, mask_b, v)
    if strat in d.obs.columns and d.obs[strat].nunique() > 1:
        lv = d.obs.groupby("unit")[strat].first(); zs, ws, na, nb = [], [], 0, 0
        for g in lv.unique():
            aa, bb = a[a.index.isin(lv[lv == g].index)], b[b.index.isin(lv[lv == g].index)]
            if len(aa) < 2 or len(bb) < 2: continue
            _, p2 = stats.mannwhitneyu(aa, bb, alternative="two-sided"); st = float(np.median(aa) - np.median(bb))
            p1 = one_sided(p2, st, dirn); zs.append(stats.norm.isf(max(min(p1, 1 - 1e-12), 1e-12))); ws.append(np.sqrt(len(aa) + len(bb))); na += len(aa); nb += len(bb)
        if len(zs) >= 1 and na >= MIN_UNITS and nb >= MIN_UNITS:
            z = float(np.dot(ws, zs) / np.sqrt(np.dot(ws, ws))); st = float(np.median(a) - np.median(b))
            return dict(test=name + f" (Mann-Whitney over units, stratified by {strat}, Stouffer)", stat=st, p=float(stats.norm.sf(z)), n=f"{na} vs {nb}", gene_involving=gi, params=P)
    return _unpaired(a, b, dirn, name, gi, P)


def _unit_means_matrix(d, mask):
    """units x genes matrix of mean log-expression over `mask` cells (sparse indicator matmul)."""
    from scipy import sparse as sps
    idx = np.flatnonzero(mask); units = pd.Series(d.obs.unit.values[idx]); codes, uniq = pd.factorize(units)
    n = np.bincount(codes); keep = n >= MIN_CELLS_UNIT
    I = sps.csr_matrix((np.ones(len(idx)) / n[codes], (codes, np.arange(len(idx)))), shape=(len(uniq), len(idx)))
    M = np.asarray((I @ d.X[idx]).todense())
    return pd.DataFrame(M[keep], index=uniq[keep], columns=d.genes)


def _perm_within_unit(d, v, mask, rng):
    out = v.copy(); idx = np.flatnonzero(mask)
    for u, ii in pd.Series(idx).groupby(d.obs.unit.values[idx]).indices.items():
        j = idx[ii]; out[j] = v[j[rng.permutation(len(j))]]
    return out


# ----------------------------------------------------------------------------- N1 (activity / state)

def t_state_program_coexpr(d, c, rng, target=None, n_genes=30):
    """Within target cells, the gene co-varies with the cell type's PHENOTYPE-RESPONSE program (genes up in hypertensive units, focal gene excluded).
    The functional-gene counterpart of identity-program co-expression: 'is this gene part of how this cell type responds'."""
    target = target or c["cell_type"]; g = c["gene"]; P = dict(target=target, n_genes=int(n_genes)); name = f"state-program co-expression: {g} ~ {target} phenotype-response program"
    if "group" not in d.obs.columns or d.obs.group.nunique() < 2: return _skip(name, "no phenotype covariate", **P)
    inX = (d.obs.cell_type == target).values
    if inX.sum() < 100: return _skip(name, "too few target cells", **P)
    M = _unit_means_matrix(d, inX); grp = d.obs.groupby("unit").group.first().reindex(M.index)
    up, down = (c.get("_pheno_up") or "hypertensive"), (c.get("_pheno_down") or "normotensive")
    A, B = M[grp == up], M[grp == down]
    if len(A) < 2 or len(B) < 2: return _skip(name, f"units {len(A)} vs {len(B)}", **P)
    t = (A.mean() - B.mean()) / (np.sqrt(A.var(ddof=1) / len(A) + B.var(ddof=1) / len(B)) + 1e-9)
    prog = [x for x in t.sort_values(ascending=False).index if x != g][:int(n_genes)]; P["program"] = prog[:8]
    gi = [d.gidx[x] for x in prog]; v = _gene_vec(d, g); sub = np.flatnonzero(inX)
    score = np.asarray(d.X[sub][:, gi].mean(1)).ravel(); rs = []
    for u, ii in pd.Series(sub).groupby(d.obs.unit.values[sub]).indices.items():
        if len(ii) >= 20 and np.std(v[sub][ii]) > 0: rs.append(stats.spearmanr(v[sub][ii], score[ii])[0])
    rs = np.array([r for r in rs if np.isfinite(r)])
    if len(rs) < MIN_UNITS + 1: return _skip(name, "too few units", **P)
    _, p = stats.wilcoxon(rs); med = float(np.median(rs))
    return dict(test=name + " (per-unit Spearman > 0, Wilcoxon over units)", stat=med, p=one_sided(p, med, "up"), n_units=len(rs), gene_involving=True, params=P)


def _top_subtype(d, v, inX, threshold):
    L2 = d.obs.cell_type_L2.values
    sub = np.flatnonzero(inX); labs = pd.Series(L2[sub]); ok = labs.value_counts(); ok = ok[ok >= 20].index
    if len(ok) < 2: return None, None
    m = pd.Series(v[sub]).groupby(labs.values).mean().reindex(ok); return m.idxmax(), ok


def t_subtype_localization(d, c, rng, target=None, threshold=0.0, B=199):
    """Within target cells, gene-high cells concentrate in one L2 subtype (a state within the type, not the whole type).
    Statistic: over units, share of gene-high cells in the top subtype minus that subtype's overall share. Null: gene permuted within unit (subtype re-chosen)."""
    target = target or c["cell_type"]; g = c["gene"]; P = dict(target=target, threshold=threshold); name = f"subtype localization: {g}-high {target} cells concentrate in one L2 subtype"
    if "cell_type_L2" not in d.obs.columns: return _skip(name, "no L2 labels", **P)
    inX = (d.obs.cell_type == target).values; v = _gene_vec(d, g)
    if inX.sum() < 100: return _skip(name, "too few target cells", **P)
    def stat(vv):
        top, ok = _top_subtype(d, vv, inX, threshold)
        if top is None: return np.nan, None
        L2 = d.obs.cell_type_L2.values; vals = []
        for u, ii in pd.Series(np.flatnonzero(inX)).groupby(d.obs.unit.values[inX]).indices.items():
            j = np.flatnonzero(inX)[ii]; hi = vv[j] > threshold
            if hi.sum() < 5 or len(j) < 20: continue
            vals.append((L2[j][hi] == top).mean() - (L2[j] == top).mean())
        return (float(np.mean(vals)) if len(vals) >= MIN_UNITS else np.nan), top
    obs, top = stat(v)
    if not np.isfinite(obs): return _skip(name, "too few units / subtypes", **P)
    null = [stat(_perm_within_unit(d, v, inX, rng))[0] for _ in range(int(B))]; null = np.array([x for x in null if np.isfinite(x)])
    p = (1 + np.sum(null >= obs)) / (1 + len(null)); P["top_subtype"] = str(top)
    return dict(test=name + f" [{top}] (within-unit gene permutation null)", stat=obs, p=float(p), gene_involving=True, params=P)


def t_coexpression_neighbourhood(d, c, rng, target=None, k=20, n_cells=3000):
    """The genes most co-expressed with the focal gene inside target cells are themselves target-specific: the gene sits in the
    target's own co-expression network rather than a housekeeping/stress module. Null: random gene sets of the same size."""
    target = target or c["cell_type"]; g = c["gene"]; P = dict(target=target, k=int(k)); name = f"co-expression neighbourhood: top-{k} partners of {g} in {target} are {target}-specific"
    inX = (d.obs.cell_type == target).values
    if inX.sum() < 200 or (~inX).sum() < 200: return _skip(name, "too few cells", **P)
    sub = rng.choice(np.flatnonzero(inX), min(int(n_cells), int(inX.sum())), replace=False); rest = rng.choice(np.flatnonzero(~inX), min(int(n_cells), int((~inX).sum())), replace=False)
    Xs = d.X[sub]; det = np.asarray((Xs > 0).mean(0)).ravel(); pool = np.flatnonzero(det >= 0.05); pool = pool[pool != d.gidx[g]]
    if len(pool) < 200: return _skip(name, "too few detected genes", **P)
    v = np.asarray(Xs[:, d.gidx[g]].todense()).ravel()
    if np.std(v) == 0: return _skip(name, "gene not variable in target cells", **P)
    D = np.asarray(Xs[:, pool].todense()); D = (D - D.mean(0)) / (D.std(0) + 1e-9); vz = (v - v.mean()) / v.std()
    cors = vz @ D / len(vz); top = pool[np.argsort(-cors)[:int(k)]]
    lfc = np.asarray(Xs.mean(0)).ravel() - np.asarray(d.X[rest].mean(0)).ravel()
    obs = float(lfc[top].mean()); null = np.array([lfc[rng.choice(pool, int(k), replace=False)].mean() for _ in range(499)])
    p = (1 + np.sum(null >= obs)) / 500.0; P["partners"] = [d.genes[i] for i in top[:8]]
    return dict(test=name + " (random-gene-set null)", stat=obs, p=float(p), gene_involving=True, params=P)


def t_receptor_partner_in_target(d, c, rng, target=None, reference="all_other", role=None):
    """'Acts-on' evidence: the gene's ligand/receptor PARTNERS (LIANA mouse consensus) are expressed in the target cell type
    (partner program mean, target vs reference, paired over units)."""
    target = target or c["cell_type"]; g = c["gene"]; P = dict(target=target, reference=reference, role=role); pr = partners_of(g, d.genes)
    name = f"receptor/ligand partner in target: partners of {g} expressed in {target} vs {reference}"
    if not pr: return _skip(name, f"{g} not in the ligand-receptor resource", **P)
    role = role or ("ligand" if "ligand" in pr else "receptor"); parts = [x for x in pr.get(role, []) if x in d.gidx]
    if not parts: return _skip(name, f"no {role} partners of {g} on panel", **P)
    P["role"] = role; P["partners"] = parts[:8]; name += f" [{g} as {role}: {', '.join(parts[:5])}]"
    inX = (d.obs.cell_type == target).values; ref = _ctmask(d, reference); ref = ~inX if ref is None else (ref & ~inX)
    score = np.asarray(d.X[:, [d.gidx[x] for x in parts]].mean(1)).ravel()
    if inX.sum() < 30 or ref.sum() < 30: return _skip(name, "too few cells", **P)
    return _paired(_unit_stat(d, inX, score), _unit_stat(d, ref, score), "up", name, True, P)


def t_regulon_activity(d, c, rng, target=None, min_targets=10):
    """If the gene is a transcription factor (CollecTRI), its regulon activity (stimulated targets minus inhibited targets) tracks the
    gene within target cells: the TF is ACTIVE there, not merely expressed. Per-unit Spearman, Wilcoxon over units."""
    target = target or c["cell_type"]; g = c["gene"]; P = dict(target=target, min_targets=int(min_targets)); name = f"regulon activity: {g} regulon (CollecTRI) active in {target}"
    tri = _tri(); reg = tri[tri.source_genesymbol.str.upper() == g.upper()]
    if len(reg) == 0: return _skip(name, f"{g} is not a TF in CollecTRI", **P)
    st = _match_case(reg[reg.is_stimulation == True].target_genesymbol.unique(), d.genes); ih = _match_case(reg[reg.is_inhibition == True].target_genesymbol.unique(), d.genes)
    if len(st) + len(ih) < int(min_targets): return _skip(name, f"only {len(st) + len(ih)} regulon targets on panel", **P)
    P["n_targets"] = len(st) + len(ih); inX = (d.obs.cell_type == target).values; sub = np.flatnonzero(inX)
    if len(sub) < 100: return _skip(name, "too few target cells", **P)
    act = np.asarray(d.X[sub][:, [d.gidx[x] for x in st]].mean(1)).ravel() if st else np.zeros(len(sub))
    if ih: act = act - np.asarray(d.X[sub][:, [d.gidx[x] for x in ih]].mean(1)).ravel()
    v = _gene_vec(d, g)[sub]; rs = []
    for u, ii in pd.Series(sub).groupby(d.obs.unit.values[sub]).indices.items():
        if len(ii) >= 20 and np.std(v[ii]) > 0: rs.append(stats.spearmanr(v[ii], act[ii])[0])
    rs = np.array([r for r in rs if np.isfinite(r)])
    if len(rs) < MIN_UNITS + 1: return _skip(name, "too few units", **P)
    _, p = stats.wilcoxon(rs); med = float(np.median(rs))
    return dict(test=name + f" ({len(st)} activating / {len(ih)} repressing targets; per-unit Spearman > 0, Wilcoxon over units)", stat=med, p=one_sided(p, med, "up"), n_units=len(rs), gene_involving=True, params=P)


# ----------------------------------------------------------------------------- N2 (organ-level)

def t_subtype_organ_restriction(d, c, rng, target=None, compartment=None, other="all_other", threshold=0.0, B=199):
    """The gene-high L2 subtype of the target type is enriched in the compartment: share of that subtype among target cells,
    compartment units vs other units. Null: gene permuted within unit (subtype re-chosen), so the subtype choice is accounted for."""
    target = target or c["cell_type"]; comp = compartment or c["niche"]; g = c["gene"]; P = dict(target=target, compartment=comp, other=other, threshold=threshold)
    name = f"subtype organ restriction: {g}-high L2 subtype of {target} enriched in {comp} vs {other}"
    if "cell_type_L2" not in d.obs.columns: return _skip(name, "no L2 labels", **P)
    inX = (d.obs.cell_type == target).values; inC = _cmask(d, comp); oth = _cmask(d, other); oth = ~inC if oth is None else (oth & ~inC); v = _gene_vec(d, g)
    if inC is None or (inX & inC).sum() < 50 or (inX & oth).sum() < 50: return _skip(name, "too few target cells on one side", **P)
    L2 = d.obs.cell_type_L2.values
    def stat(vv):
        top, ok = _top_subtype(d, vv, inX, threshold)
        if top is None: return np.nan, None
        share = (L2 == top).astype(float)
        a = _unit_stat(d, inX & inC, share, minc=20); b = _unit_stat(d, inX & oth, share, minc=20)
        if len(a) < 2 or len(b) < 2: return np.nan, top
        return float(a.mean() - b.mean()), top
    obs, top = stat(v)
    if not np.isfinite(obs): return _skip(name, "too few units / subtypes", **P)
    null = [stat(_perm_within_unit(d, v, inX, rng))[0] for _ in range(int(B))]; null = np.array([x for x in null if np.isfinite(x)])
    p = (1 + np.sum(null >= obs)) / (1 + len(null)); P["top_subtype"] = str(top)
    return dict(test=name + f" [{top}] (within-unit gene permutation null)", stat=obs, p=float(p), gene_involving=True, params=P)


def t_partner_colocalization(d, c, rng, target=None, compartment=None, other="all_other", partner_types="all", role=None):
    """'Acts-on' evidence at the organ level: the gene's ligand/receptor partners are expressed in the compartment (in all cells or in
    `partner_types`) more than in other compartments — the signalling counterpart lives where the claim says."""
    target = target or c["cell_type"]; comp = compartment or c["niche"]; g = c["gene"]; P = dict(target=target, compartment=comp, other=other, partner_types=partner_types, role=role)
    pr = partners_of(g, d.genes); name = f"partner co-localization: partners of {g} in {comp} vs {other}"
    if not pr: return _skip(name, f"{g} not in the ligand-receptor resource", **P)
    role = role or ("ligand" if "ligand" in pr else "receptor"); parts = [x for x in pr.get(role, []) if x in d.gidx]
    if not parts: return _skip(name, f"no {role} partners on panel", **P)
    P["role"] = role; P["partners"] = parts[:8]; name += f" [{', '.join(parts[:5])}]"
    inC = _cmask(d, comp); oth = _cmask(d, other); oth = ~inC if oth is None else (oth & ~inC)
    if inC is None: return _skip(name, "compartment not found", **P)
    m = np.ones(len(d.obs), bool) if partner_types in ("all", None) else _ctmask(d, partner_types)
    if m is None or (m & inC).sum() < 30 or (m & oth).sum() < 30: return _skip(name, "too few partner-type cells", **P)
    score = np.asarray(d.X[:, [d.gidx[x] for x in parts]].mean(1)).ravel()
    return _unpaired_strat(d, m & inC, m & oth, score, "up", name, True, P)


def t_state_in_compartment_strat(d, c, rng, target=None, compartment=None, other="all_other"):
    """Gene in target cells in the compartment vs the same cell type elsewhere, stratified by the phenotype background."""
    target = target or c["cell_type"]; comp = compartment or c["niche"]; g = c["gene"]; v = _gene_vec(d, g); P = dict(target=target, compartment=comp, other=other)
    name = f"state in compartment: {g} in {target}, {comp} vs {other}"
    inX = (d.obs.cell_type == target).values; inC = _cmask(d, comp); oth = _cmask(d, other); oth = ~inC if oth is None else (oth & ~inC)
    if inC is None or (inX & inC).sum() < 30: return _skip(name, "too few target cells in compartment", **P)
    if (inX & oth).sum() < 30: return _skip(name, f"{target} absent from other compartments (compartment-restricted cell type)", **P)
    return _unpaired_strat(d, inX & inC, inX & oth, v, "up", name, True, P)


def t_abundance_in_compartment_strat(d, c, rng, target=None, compartment=None, other="all_other"):
    """Target cell-type fraction per unit, compartment vs others, stratified by the phenotype background (gene-independent)."""
    target = target or c["cell_type"]; comp = compartment or c["niche"]; P = dict(target=target, compartment=comp, other=other)
    name = f"abundance in compartment: {target} fraction, {comp} vs {other}"
    inX = (d.obs.cell_type == target).values.astype(float); inC = _cmask(d, comp); oth = _cmask(d, other); oth = ~inC if oth is None else (oth & ~inC)
    if inC is None: return _skip(name, "compartment not found", **P)
    if (inX.astype(bool) & ~inC).sum() < 30:      # the cell type exists only in this compartment: its presence here is definitional, not evidence
        return _skip(name, f"{target} is compartment-restricted (absent elsewhere): abundance in {comp} is definitional, not an explanation", **P)
    return _unpaired_strat(d, inC, oth, inX, "up", name, False, P)


TOOLS["N1_gene_to_cell"].update({
    "state_program_coexpr": (t_state_program_coexpr, "gene co-varies with the target's PHENOTYPE-RESPONSE program within target cells (functional/state gene evidence)", {"target": "cell type", "n_genes": "int"}),
    "subtype_localization": (t_subtype_localization, "gene-high target cells concentrate in one L2 subtype (state within the type); permutation null", {"target": "cell type", "threshold": "float"}),
    "coexpression_neighbourhood": (t_coexpression_neighbourhood, "the gene's top co-expressed partners inside target cells are target-specific (gene sits in the target's network)", {"target": "cell type", "k": "int"}),
    "receptor_partner_in_target": (t_receptor_partner_in_target, "ACTS-ON evidence: the gene's ligand/receptor partners (LIANA) are expressed in the target vs reference", {"target": "cell type", "reference": "cell type | list | 'all_other'", "role": "'ligand' | 'receptor' | null"}),
    "regulon_activity": (t_regulon_activity, "if the gene is a TF (CollecTRI): its regulon activity tracks the gene within target cells (TF is active there)", {"target": "cell type", "min_targets": "int"}),
})
TOOLS["N2_cell_to_niche"].update({
    "state_in_compartment": (t_state_in_compartment_strat, "gene in target cells in the compartment vs the same cell type in other compartments (stratified by phenotype background)", {"target": "cell type", "compartment": "label | list", "other": "label | list | 'all_other'"}),
    "abundance_in_compartment": (t_abundance_in_compartment_strat, "target cell fraction per unit, compartment vs others (gene-independent; stratified by phenotype)", {"target": "cell type", "compartment": "...", "other": "..."}),
    "subtype_organ_restriction": (t_subtype_organ_restriction, "the gene-high L2 subtype of the target type is enriched in the compartment (permutation null accounts for subtype choice)", {"target": "cell type", "compartment": "...", "other": "...", "threshold": "float"}),
    "partner_colocalization": (t_partner_colocalization, "ACTS-ON at organ level: the gene's ligand/receptor partners are expressed in the compartment (in all cells or in partner_types) vs other compartments", {"target": "cell type", "compartment": "...", "other": "...", "partner_types": "cell type | list | 'all'", "role": "'ligand' | 'receptor' | null"}),
})


# ============================================================================= task C (developmental time) additions + species-compartment N2

def _pb_units(d, c, target, comp):
    """per-unit pseudobulk counts (all genes) over target cells in compartment, with unit meta."""
    inX = (d.obs.cell_type == target).values; inC = _cmask(d, comp)
    if inC is None: return None, None
    g = c["gene"]; gi = d.gidx[g]; ov = (getattr(d, "_counts_override", None) or {}).get(g); rows, meta = [], []
    for u, ii in d.obs.groupby("unit").indices.items():
        sel = ii[inX[ii] & inC[ii]]
        if len(sel) < 10: continue
        row = np.asarray(d.counts[sel].sum(0)).ravel()
        if ov is not None: row[gi] = ov[sel].sum()
        rows.append(row); meta.append(dict(unit=u, time=float(d.obs.time.values[ii[0]]) if "time" in d.obs.columns else np.nan, batch=str(d.obs.batch.values[ii[0]]) if "batch" in d.obs.columns else "1", n=len(sel)))
    if not rows: return None, None
    return pd.DataFrame(np.vstack(rows), columns=d.genes, index=[m["unit"] for m in meta]), pd.DataFrame(meta).set_index("unit")


def t_pseudobulk_de_time(d, c, rng, target=None, compartment=None):
    """Task C: per-unit pseudobulk counts of the gene in target cells within the compartment, negative-binomial GLM count ~ time
    with log library-size offset (statsmodels NB2, alpha estimated). Published replicate-level model; one-sided in the claimed direction."""
    target = target or c["cell_type"]; comp = compartment or c["niche"]; g = c["gene"]; P = dict(target=target, compartment=comp)
    name = f"pseudobulk NB GLM vs time: {g} in {target} within {comp} ~ time (log-offset)"
    if d.task not in ("C", "S"): return _skip(name, "task C/S only", **P)
    if getattr(d, "counts", None) is None: return _skip(name, "raw counts not available", **P)
    M, md = _pb_units(d, c, target, comp)
    if M is None or len(M) < 5: return _skip(name, f"{0 if M is None else len(M)} units with >=10 target cells", **P)
    y = M[g].values.astype(float); lib = M.sum(1).values.astype(float); t = md.time.values.astype(float)
    if y.sum() < 5 or np.std(t) == 0: return _skip(name, "no counts or no time variation", **P)
    import statsmodels.api as sm
    Xd = sm.add_constant((t - t.mean()) / (t.std() + 1e-9))
    try:
        fit = sm.NegativeBinomial(y, Xd, exposure=lib).fit(disp=0, maxiter=200)
        st = float(fit.params[1]); p2 = float(fit.pvalues[1])
    except Exception as e:
        return _skip(name, f"NB GLM failed: {str(e)[:80]}", **P)
    if not np.isfinite(p2): return _skip(name, "NB GLM returned NaN p", **P)
    return dict(test=name, stat=st, p=one_sided(p2, st, c["direction"]), n=len(M), gene_involving=True, params=P)


def t_trend_replication_across_compartments(d, c, rng, feature="state", target=None, compartments=None, threshold=0.0):
    """Task C: does the temporal trend of the per-unit feature REPLICATE across compartments (species)? Per-compartment Spearman vs time ->
    Stouffer combined (shared trend) + Cochran Q heterogeneity. The conservation test for a developmental program."""
    if feature not in FEATURES: return _skip("trend replication", "unknown feature", feature=feature)
    target = target or c["cell_type"]; comps = compartments or sorted(d.obs.niche.unique()); P = dict(feature=feature, target=target, compartments=comps, threshold=threshold)
    name = f"trend replication across compartments: {feature} ~ time in each of {comps}"
    if d.task not in ("C", "S"): return _skip(name, "task C/S only", **P)
    if d.task == "S":
        g_ = _claim_gate(c, "conserved", name, P)
        if g_: return g_
    zs, per, used = [], {}, []
    for comp in comps:
        t = _unit_features(d, c, target, comp, threshold)
        if t is None: continue
        t = t.dropna(subset=[feature, "time"])
        if len(t) < 5 or np.std(t.time) == 0: continue
        r, p2 = stats.spearmanr(t[feature], t.time); p1 = one_sided(p2, r, c["direction"])
        zs.append(stats.norm.isf(max(min(p1, 1 - 1e-12), 1e-12))); per[comp] = (float(r), float(p1)); used.append(comp)
    if len(zs) < 2: return _skip(name, f"trend estimable in {len(zs)} compartment(s) only", **P)
    zs = np.array(zs); Z = float(zs.sum() / np.sqrt(len(zs))); p = float(stats.norm.sf(Z)); Q = float(((zs - zs.mean()) ** 2).sum()); pQ = float(stats.chi2.sf(Q, len(zs) - 1))
    return dict(test=name + f" (Stouffer over {len(used)}; heterogeneity Q p={pQ:.3g})", stat=Z, p=p, per_compartment=per, heterogeneity_p=pQ, gene_involving=FEATURES[feature][1], params=P)


def t_feature_vs_time_adjusted(d, c, rng, feature="state", target=None, threshold=0.0):
    """Task C: OLS per-unit feature ~ time + C(species) pooled over ALL compartments — the species-adjusted shared temporal trend."""
    if feature not in FEATURES: return _skip("adjusted trend", "unknown feature", feature=feature)
    target = target or c["cell_type"]; P = dict(feature=feature, target=target, threshold=threshold); name = f"{feature} ~ time adjusted for species (OLS over all units)"
    if d.task not in ("C", "S"): return _skip(name, "task C/S only", **P)
    frames = [t for comp in sorted(d.obs.niche.unique()) for t in [_unit_features(d, c, target, comp, threshold)] if t is not None]
    if not frames: return _skip(name, "no data", **P)
    T = pd.concat(frames).dropna(subset=[feature, "time"])
    if len(T) < 8: return _skip(name, f"{len(T)} units", **P)
    import statsmodels.formula.api as smf
    T = T.assign(y=T[feature].astype(float), tt=T.time.astype(float), cov=T.batch.astype(str))
    fit = smf.ols("y ~ tt + C(cov)" if T["cov"].nunique() > 1 else "y ~ tt", data=T).fit(); st = float(fit.params["tt"]); p2 = float(fit.pvalues["tt"])
    return dict(test=name, stat=st, p=one_sided(p2, st, c["direction"]), n=len(T), gene_involving=FEATURES[feature][1], params=P)


def t_program_conservation_across_species(d, c, rng, target=None, compartment=None, other="all_other", n_markers=30):
    """Species compartments only: the target's identity program in this species is the same program elsewhere (marker log-FC agreement).
    Gene-independent conservation evidence; NOT used for organ compartments (invariant to organ labels)."""
    if d.meta.get("compartment_kind") != "species": return _skip("program conservation", "only defined for species compartments", target=target, compartment=compartment)
    g_ = _claim_gate(c, "conserved", "program conservation across species", dict(target=target, compartment=compartment))
    if g_: return g_
    return t_compartment_program_conservation(d, c, rng, target=target, compartment=compartment, other=other, n_markers=n_markers)


TOOLS["N3_niche_to_phenotype"].update({
    "pseudobulk_de_time": (t_pseudobulk_de_time, "task C: NB GLM of per-unit pseudobulk gene counts in target cells within the compartment ~ time (published replicate-level model)", {"target": "cell type", "compartment": "label"}),
    "trend_replication_across_compartments": (t_trend_replication_across_compartments, "task C: does the temporal trend replicate across compartments/species (Stouffer + heterogeneity Q) — conservation of the program", {"feature": "|".join(FEATURES), "target": "cell type", "compartments": "list | null", "threshold": "float"}),
    "feature_vs_time_adjusted": (t_feature_vs_time_adjusted, "task C: per-unit feature ~ time + C(species) over all units (species-adjusted shared trend)", {"feature": "|".join(FEATURES), "target": "cell type", "threshold": "float"}),
})
TOOLS["N2_cell_to_niche"].update({
    "program_conservation_across_species": (t_program_conservation_across_species, "species compartments only: the target's identity program in this species matches other species (gene-independent conservation)", {"target": "cell type", "compartment": "...", "other": "...", "n_markers": "int"}),
})


# ============================================================================= task S: gene -> cell type -> developmental TRAJECTORY -> SPECIES (conserved | divergent)
# N2 = the time tools (trajectory in a chosen species / pooled); N3 = does that trajectory replicate across species (conserved) or differ in one (divergent).

def _claim_gate(c, kind, name, P):
    """conserved tools only for conserved chains; divergent tools only for divergent chains (a divergence signal is not support for conservation, and vice versa)."""
    sc = c.get("species_claim") or "conserved"
    if kind == "divergent" and sc == "conserved": return _skip(name, "this chain claims a CONSERVED program; divergence tests do not support it", **P)
    if kind == "conserved" and sc != "conserved": return _skip(name, f"this chain claims DIVERGENCE in {sc}; conservation tests do not support it", **P)
    return None


def _norm_progress(T):
    """developmental progress normalised within species: rank of time / n units -> [0,1]; removes species tempo differences before comparing slopes/onsets."""
    T = T.copy(); T["prog"] = T.groupby("species").time.rank(method="average") / T.groupby("species").time.transform("count"); return T


def _species_units(d, c, target, feature, threshold=0.0):
    frames = []
    for spc in sorted(d.obs.niche.unique()):
        t = _unit_features(d, c, target, spc, threshold)
        if t is None: continue
        t = t.dropna(subset=[feature, "time"]); t["species"] = spc; frames.append(t)
    return pd.concat(frames) if frames else None


def t_species_time_interaction(d, c, rng, feature="state", target=None, species=None, threshold=0.0):
    """DIVERGENT evidence: the temporal slope of the per-unit feature in `species` differs from the other species
    (OLS feature ~ time * in_species; two-sided test on the interaction)."""
    if feature not in FEATURES: return _skip("interaction", "unknown feature", feature=feature)
    target = target or c["cell_type"]; species = species or c.get("species"); P = dict(feature=feature, target=target, species=species, threshold=threshold)
    name = f"species x progress interaction: {feature} trajectory in {species} vs other species (within-species normalised developmental progress)"
    g_ = _claim_gate(c, "divergent", name, P)
    if g_: return g_
    if not species: return _skip(name, "divergent chains only (a species is required)", **P)
    T = _species_units(d, c, target, feature, threshold)
    if T is None or (T.species == species).sum() < 5 or (T.species != species).sum() < 5: return _skip(name, "too few units in/out of species", **P)
    import statsmodels.formula.api as smf
    T = _norm_progress(T); T = T.assign(y=T[feature].astype(float), tt=T.prog - 0.5, inS=(T.species == species).astype(int))
    fit = smf.ols("y ~ tt * inS", data=T).fit(); st = float(fit.params["tt:inS"]); p2 = float(fit.pvalues["tt:inS"])
    return dict(test=name, stat=st, p=p2, n=len(T), gene_involving=FEATURES[feature][1], params=P)


def t_stage_aligned_profile_correlation(d, c, rng, feature="state", target=None, species_a=None, species_b=None, n_bins=6, threshold=0.0, B=199):
    """CONSERVED evidence: bin each species' units into stage-rank quantiles, average the feature per bin, and correlate the two
    profiles (Spearman). Null: time permuted within each species."""
    if feature not in FEATURES: return _skip("profile correlation", "unknown feature", feature=feature)
    target = target or c["cell_type"]; sps = sorted(d.obs.niche.unique())
    species_a = species_a or ("mouse" if "mouse" in sps else sps[0]); species_b = species_b or ("human" if "human" in sps else sps[-1])
    P = dict(feature=feature, target=target, species_a=species_a, species_b=species_b, n_bins=int(n_bins), threshold=threshold)
    name = f"stage-aligned profile correlation: {feature} of {target}, {species_a} vs {species_b}"
    g_ = _claim_gate(c, "conserved", name, P)
    if g_: return g_
    T = _species_units(d, c, target, feature, threshold)
    if T is None: return _skip(name, "no data", **P)
    A, Bt = T[T.species == species_a], T[T.species == species_b]
    if len(A) < 6 or len(Bt) < 6: return _skip(name, f"units {len(A)} vs {len(Bt)}", **P)
    def prof(t, times):
        q = pd.qcut(pd.Series(times).rank(method="first"), int(n_bins), labels=False); return pd.Series(t[feature].values).groupby(q.values).mean().values
    def corr(ta, tb): return stats.spearmanr(prof(A, ta), prof(Bt, tb))[0]
    obs = corr(A.time.values, Bt.time.values)
    if not np.isfinite(obs): return _skip(name, "profile undefined", **P)
    null = np.array([corr(rng.permutation(A.time.values), rng.permutation(Bt.time.values)) for _ in range(int(B))]); null = null[np.isfinite(null)]
    p = (1 + np.sum(null >= obs)) / (1 + len(null))
    return dict(test=name + f" ({n_bins} stage bins; within-species time-permutation null)", stat=float(obs), p=float(p), gene_involving=FEATURES[feature][1], params=P)


def t_onset_shift(d, c, rng, feature="state", target=None, species=None, level=0.5, threshold=0.0, B=199):
    """DIVERGENT / heterochrony evidence: developmental time (log dpc) at which the per-unit feature first crosses `level` x its species
    maximum, in `species` vs the mean of the other species. Two-sided; null: time permuted within each species. NOTE: postnatal dpc are approximate."""
    if feature not in FEATURES: return _skip("onset shift", "unknown feature", feature=feature)
    target = target or c["cell_type"]; species = species or c.get("species"); P = dict(feature=feature, target=target, species=species, level=level, threshold=threshold)
    name = f"onset shift (heterochrony): normalised developmental progress at {level:.0%} of max {feature} of {target}, {species} vs other species"
    g_ = _claim_gate(c, "divergent", name, P)
    if g_: return g_
    if not species: return _skip(name, "divergent chains only (a species is required)", **P)
    T = _species_units(d, c, target, feature, threshold)
    if T is None or T.species.nunique() < 2: return _skip(name, "need >= 2 species", **P)
    T = _norm_progress(T); T = T.assign(time=T.prog)     # onsets compared on the [0,1] progress axis
    def onset(t, times):
        o = np.argsort(times); y = t[feature].values[o]; x = np.asarray(times)[o]
        if y.max() <= 0 or len(y) < 5: return np.nan
        ys = pd.Series(y).rolling(3, center=True, min_periods=1).mean().values; thr = level * ys.max(); k = np.flatnonzero(ys >= thr)
        return float(x[k[0]]) if len(k) else np.nan
    def stat(perm):
        vals = {}
        for spc, t in T.groupby("species"):
            tm = rng.permutation(t.time.values) if perm else t.time.values; vals[spc] = onset(t, tm)
        if species not in vals or not np.isfinite(vals[species]): return np.nan
        oth = [v for k, v in vals.items() if k != species and np.isfinite(v)]
        return vals[species] - np.mean(oth) if oth else np.nan
    obs = stat(False)
    if not np.isfinite(obs): return _skip(name, "onset undefined", **P)
    null = np.array([stat(True) for _ in range(int(B))]); null = null[np.isfinite(null)]
    p = (1 + np.sum(np.abs(null) >= abs(obs))) / (1 + len(null))
    return dict(test=name + " (within-species time-permutation null, two-sided)", stat=float(obs), p=float(p), gene_involving=FEATURES[feature][1], params=P)


def t_state_in_species(d, c, rng, target=None, species=None, other="all_other"):
    """DIVERGENT evidence: gene level in target cells in `species` vs the same cell type in the other species (units differ -> Mann-Whitney), two-sided."""
    target = target or c["cell_type"]; species = species or c.get("species"); P = dict(target=target, species=species, other=other)
    name = f"species-level difference: {c['gene']} in {target}, {species} vs {other}"
    g_ = _claim_gate(c, "divergent", name, P)
    if g_: return g_
    if not species: return _skip(name, "divergent chains only (a species is required)", **P)
    v = _gene_vec(d, c["gene"]); inX = (d.obs.cell_type == target).values; inC = _cmask(d, species); oth = _cmask(d, other); oth = ~inC if oth is None else (oth & ~inC)
    if (inX & inC).sum() < 30 or (inX & oth).sum() < 30: return _skip(name, "too few target cells on one side", **P)
    a, b = _unit_stat(d, inX & inC, v), _unit_stat(d, inX & oth, v)
    if len(a) < MIN_UNITS or len(b) < MIN_UNITS: return _skip(name, f"units {len(a)} vs {len(b)}", **P)
    _, p = stats.mannwhitneyu(a, b, alternative="two-sided"); st = float(np.median(a) - np.median(b))
    return dict(test=name + " (Mann-Whitney over units, two-sided)", stat=st, p=float(p), n=f"{len(a)} vs {len(b)}", gene_involving=True, params=P)


# task-aware catalogues ---------------------------------------------------------------------------
_N2_S = {
    "unit_feature_vs_time": (t_unit_feature_vs_phenotype, "per-unit feature (state | prevalence | abundance) ~ developmental time within one species (Spearman); feature in " + ", ".join(f"'{k}'" for k in FEATURES), {"feature": "|".join(FEATURES), "target": "cell type", "compartment": "species", "threshold": "float"}),
    "pseudobulk_de_time": TOOLS["N3_niche_to_phenotype"]["pseudobulk_de_time"],
    "feature_vs_time_adjusted": TOOLS["N3_niche_to_phenotype"]["feature_vs_time_adjusted"],
    "subtype_progression": (t_subtype_organ_restriction, "the gene-high dev_state substate of the target is enriched in one species' units vs the other species (permutation null); 'other' is a SPECIES name or 'all_other', never a substate label", {"target": "cell type", "compartment": "species", "other": "species | 'all_other'", "threshold": "float"}),
}
_N3_S = {
    "trend_replication_across_species": (t_trend_replication_across_compartments, "CONSERVED: the temporal trend replicates in every species (Stouffer over species; heterogeneity Q reported)", {"feature": "|".join(FEATURES), "target": "cell type", "compartments": "list of species | null", "threshold": "float"}),
    "stage_aligned_profile_correlation": (t_stage_aligned_profile_correlation, "CONSERVED: stage-binned profile of the feature correlates between two species (time-permutation null)", {"feature": "|".join(FEATURES), "target": "cell type", "species_a": "species", "species_b": "species", "n_bins": "int"}),
    "program_conservation_across_species": TOOLS["N2_cell_to_niche"]["program_conservation_across_species"],
    "species_time_interaction": (t_species_time_interaction, "DIVERGENT: the temporal slope in one species differs from the others (OLS time x species interaction)", {"feature": "|".join(FEATURES), "target": "cell type", "species": "species"}),
    "onset_shift": (t_onset_shift, "DIVERGENT (heterochrony): the developmental time at which the feature reaches 50% of its max is shifted in one species (permutation null; postnatal dpc approximate)", {"feature": "|".join(FEATURES), "target": "cell type", "species": "species", "level": "float"}),
    "state_in_species": (t_state_in_species, "DIVERGENT: gene level in the target cell type differs in one species vs the others (two-sided)", {"target": "cell type", "species": "species", "other": "..."}),
}
TOOLS_S = {"N1_gene_to_cell": TOOLS["N1_gene_to_cell"], "N2_cell_to_niche": _N2_S, "N3_niche_to_phenotype": _N3_S}


def tools_for(d):
    return TOOLS_S if getattr(d, "task", None) == "S" else TOOLS


def run_tool(node, tool, d, c, rng, params):        # task-aware override of the earlier definition
    T = tools_for(d)
    if tool not in T[node]: r = _skip(f"{tool}", "unknown tool for this node", **(params or {})); r["tool"] = tool; r["gene_involving"] = False; return r
    fn = T[node][tool][0]
    import inspect
    sig = inspect.signature(fn).parameters; accepted = {k: v for k, v in (params or {}).items() if v is not None and k in sig}
    dropped = [k for k in (params or {}) if k not in sig and k not in ("target",)]
    try:
        r = fn(d, c, rng, **accepted)
        if dropped: r["ignored_params"] = dropped
    except TypeError as e:
        r = _skip(f"{tool}", f"bad parameters: {e}", **(params or {})); r["tool"] = tool; r["gene_involving"] = False; return r
    except Exception as e:
        r = _skip(f"{tool}", f"error: {type(e).__name__}: {str(e)[:120]}", **(params or {})); r["tool"] = tool; r["gene_involving"] = False; return r
    r["tool"] = tool; r.setdefault("params", params or {}); r.setdefault("gene_involving", False)
    return r


def catalogue_text(node, d):
    lines = [f"- {name}: {desc}\n    params: {schema}" for name, (fn, desc, schema) in tools_for(d)[node].items()]
    if node in ("N3_niche_to_phenotype", "N2_cell_to_niche"): lines.append("  feature meanings: " + "; ".join(f"{k} = {v[0]}" for k, v in FEATURES.items()))
    return "\n".join(lines)
