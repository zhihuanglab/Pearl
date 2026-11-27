"""The AD demo: STARmap PLUS 13-month AD mouse brain, plaque-adjacent niche endpoint (task A), plus the library of earlier Pearl
results on it (19 benchmark claims with NC_gene controls and 68 genes of the AD GWAS screen) for follow-up questions."""
from __future__ import annotations

import json
from pathlib import Path

from .data import PearlDataset

ROOT = Path(__file__).resolve().parent.parent / "demo"
DEMOS = {"AD": dict(file="AD/ad_starmap_plaque.h5ad", mapping=dict(cell_type="cell_type", niche="niche", section="sample", unit="sample"),
                    niche_notes="plaque_adjacent = cells next to amyloid plaques (Micro 2.6x / Astro 1.7x enriched); plaque_intermediate; plaque_distant",
                    description="STARmap PLUS, 13-month AD mouse brain (2 sections, 20,006 cells x 2,766 genes); endpoint = plaque-adjacent niche")}


def list_demos():
    return {k: v["description"] for k, v in DEMOS.items() if (ROOT / v["file"]).exists()}


def load_demo(name="AD") -> PearlDataset:
    spec = DEMOS[name]; path = ROOT / spec["file"]
    if not path.exists(): raise FileNotFoundError(f"demo data missing: {path}")
    return PearlDataset.from_h5ad(path, name=name, normalize=False, niche_notes=spec["niche_notes"], **spec["mapping"])


def library_dir(name="AD"):
    return ROOT / name / "library"


def demo_hypotheses(name="AD"):
    return json.loads((ROOT / name / "hypotheses.json").read_text())["hypotheses"]


def demo_examples(name="AD"):
    f = ROOT / name / "examples.json"
    return json.loads(f.read_text()) if f.exists() else {"hypotheses": [], "followups": {}}
