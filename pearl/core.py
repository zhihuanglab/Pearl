"""The Pearl front door: set up a dataset, state a hypothesis, verify it, keep the result.

    import pearl
    ds = pearl.PearlDataset.from_h5ad("my.h5ad", cell_type="celltype", niche="domain", unit="sample", group="condition",
                                      phenotype_up="disease", phenotype_down="control")
    p = pearl.Pearl(ds, llm=pearl.PearlLLM("openai", api_key="sk-..."), skill="my_study")
    res = p.verify(pearl.PearlHypothesis("Spp1", direction="up"), controls=True)
    print(res["CES"], res["best_chain"], res["margin"])
"""
from __future__ import annotations

import json
import threading
import time
import uuid
import zlib
from dataclasses import asdict
from pathlib import Path

from .agent import PearlAgent, PearlConfig, PearlHypothesis, endpoint_text
from .controls import controls_for
from .data import PearlDataset, to_json
from .llm import PearlLLM, parse_json
from .skill import PearlSkillMemory, default_workspace

__all__ = ["Pearl"]


class Pearl:
    def __init__(self, dataset: PearlDataset, llm: PearlLLM | None = None, skill="default", config: PearlConfig | None = None, workspace=None):
        self.d = dataset
        self.llm = llm or PearlLLM()
        self.workspace = Path(workspace or default_workspace()); (self.workspace / "runs").mkdir(parents=True, exist_ok=True)
        self.skill = (skill if isinstance(skill, PearlSkillMemory) or skill is None else PearlSkillMemory(skill, self.workspace))
        self.config = config or PearlConfig()

    def __repr__(self):
        return f"Pearl({self.d!r}, {self.llm!r}, skill={self.skill.key if self.skill else None})"

    # -- hypothesis from free text --------------------------------------------------------------------
    def parse_hypothesis(self, text: str) -> PearlHypothesis:
        """Turn a free-text hypothesis into gene + direction (+ endpoint niche) using the LLM and the dataset's labels."""
        d = self.d
        niche_rule = (f'"niche": one of {d.niches} — the niche/compartment named as the endpoint (or null if none is named)' if d.task == "A"
                      else '"niche": null')
        prompt = f"""Extract the testable core of a biological hypothesis for a dataset.
Dataset: {d.name}; endpoint: {endpoint_text(d, dict(gene='GENE', direction='up', niche=None))}
Genes are on the measured panel; cell types present: {', '.join(d.cell_types[:60])}

HYPOTHESIS: {text}

Return JSON only: {{"gene": "<the official symbol of the one gene the hypothesis is about, spelled as on this dataset's panel (e.g. {d.genes[0]}); map protein names and aliases such as IL-33 or Cathepsin B to the gene symbol>", "direction": "up|down", {niche_rule}}}"""
        j = parse_json(self.llm(prompt)[0]) or {}
        g = d.find_gene(str(j.get("gene", "")).strip())
        if g is None: raise ValueError(f"could not find a measured gene in the hypothesis (parsed: {j.get('gene')!r})")
        ni = j.get("niche") if d.task == "A" and j.get("niche") in d.niches else None
        dirn = j.get("direction") if j.get("direction") in ("up", "down") else "up"
        return PearlHypothesis(gene=g, direction=dirn, niche=ni, text=text)

    # -- verification ---------------------------------------------------------------------------------
    def verify(self, hypothesis, controls=False, on_event=None, run_id=None, save=True, learn=True):
        """Verify one hypothesis. `hypothesis`: PearlHypothesis, a gene symbol, or free text (parsed with the LLM).
        controls: False, True (all controls that apply to this dataset) or a list of control names. Returns the result dict."""
        h = self._as_hypothesis(hypothesis)
        g = self.d.find_gene(h.gene)
        if g is None: raise ValueError(f"gene {h.gene!r} is not on the measured panel of {self.d.name}")
        h.gene = g
        if self.d.task == "A" and h.niche and h.niche not in self.d.niches: raise ValueError(f"niche {h.niche!r} not in {self.d.niches}")
        run_id = run_id or time.strftime("%Y%m%d-%H%M%S") + "_" + uuid.uuid4().hex[:6]
        rdir = self.workspace / "runs" / run_id
        if save: rdir.mkdir(parents=True, exist_ok=True)
        lock = threading.Lock(); evf = open(rdir / "events.jsonl", "a") if save else None

        def emit(e):
            e = dict(e, run_id=run_id)
            if evf:
                with lock: evf.write(json.dumps(e, default=to_json) + "\n"); evf.flush()
            if on_event: on_event(e)

        arms = {"POS": self.d}
        if controls:
            avail = controls_for(self.d); names = list(avail) if controls is True else [c for c in controls if c in avail]
            seed = zlib.crc32(h.gene.encode()) % (2 ** 31) + 1
            for k in names: arms[k] = avail[k](self.d, dict(gene=h.gene), seed)
        meta = dict(run_id=run_id, created=time.strftime("%Y-%m-%dT%H:%M:%S"), dataset=self.d.summary(), hypothesis=asdict(h),
                    config=asdict(self.config), llm=dict(provider=self.llm.provider, model=self.llm.model),
                    skill=self.skill.key if self.skill else None, arms_planned=list(arms))
        emit(dict(event="run_start", **{k: meta[k] for k in ("created", "hypothesis", "config", "llm", "skill", "arms_planned")}, dataset=self.d.name))
        out = {}
        try:
            for arm, dd in arms.items():
                # controls never write to the skill memory, so the memory reflects the real data only
                agent = PearlAgent(dd, self.llm, self.skill, self.config, emit=emit, arm=arm)
                out[arm] = agent.run(h, learn=learn and arm == "POS")
        finally:
            pass
        pos = out["POS"]; ctl = {k: v["CES"] for k, v in out.items() if k != "POS"}
        # NC_species only breaks a DIVERGENT chain; a conserved program survives it by construction, so it is not a negative there
        conserved = bool(pos["best_chain"]) and pos["best_chain"].endswith("->conserved")
        ctl_m = {k: v for k, v in ctl.items() if not (k == "NC_species" and conserved)}
        result = dict(meta, arms=out, CES=pos["CES"], p_best=pos["p_best"], best_chain=pos["best_chain"], best_iteration=pos["best_iteration"],
                      controls=ctl, margin=(pos["CES"] - max(ctl_m.values())) if ctl_m else None,
                      cost_usd=round(sum(v["cost_usd"] for v in out.values()), 4), secs=round(sum(v["secs"] for v in out.values()), 1))
        emit(dict(event="run_done", CES=result["CES"], best_chain=result["best_chain"], margin=result["margin"], controls=ctl, cost_usd=result["cost_usd"]))
        if save:
            (rdir / "result.json").write_text(json.dumps(result, indent=1, default=to_json))
            evf.close()
        return result

    def verify_many(self, hypotheses, controls=False, on_event=None):
        """Verify several hypotheses in order (the skill memory carries lessons from one to the next)."""
        return [self.verify(h, controls=controls, on_event=on_event) for h in hypotheses]

    def _as_hypothesis(self, h):
        if isinstance(h, PearlHypothesis): return h
        if isinstance(h, dict): return PearlHypothesis(**h)
        if isinstance(h, str) and self.d.find_gene(h.strip()): return PearlHypothesis(gene=h.strip())
        if isinstance(h, str): return self.parse_hypothesis(h)
        raise TypeError("hypothesis must be a PearlHypothesis, a dict, a gene symbol or free text")


def load_result(run_id_or_path, workspace=None):
    p = Path(run_id_or_path)
    if not p.exists(): p = Path(workspace or default_workspace()) / "runs" / str(run_id_or_path)
    if p.is_dir(): p = p / "result.json"
    return json.loads(p.read_text())


def list_results(workspace=None, dataset=None):
    """[(run_id, dataset, gene, CES, best_chain, created)] for every saved run in the workspace."""
    rows = []
    for f in sorted((Path(workspace or default_workspace()) / "runs").glob("*/result.json")):
        try: r = json.loads(f.read_text())
        except Exception: continue
        if dataset and r["dataset"]["name"] != dataset: continue
        rows.append(dict(run_id=r["run_id"], dataset=r["dataset"]["name"], gene=r["hypothesis"]["gene"], direction=r["hypothesis"]["direction"],
                         CES=r["CES"], margin=r.get("margin"), best_chain=r["best_chain"], created=r["created"], model=r["llm"]["model"]))
    return rows
