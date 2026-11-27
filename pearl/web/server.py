"""Pearl local web app: pick a reference dataset (or add your own .h5ad), type a hypothesis, watch the agent optimise the evidence
chain live, keep every result, and ask follow-up questions over the stored evidence.

    pearl serve --port 8765            (then open http://127.0.0.1:8765)

The API key you enter is kept in this server's memory only; it is never written to disk.
"""
from __future__ import annotations

import asyncio
import json
import os
import threading
import time
import traceback
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .. import demo as demo_mod
from ..agent import PearlConfig, PearlHypothesis
from ..controls import controls_for
from ..core import Pearl, list_results, load_result
from ..data import PearlDataset, to_json
from ..investigator import PearlInvestigator
from ..llm import DEFAULT_MODEL, PearlLLM
from ..skill import PearlSkillMemory, default_workspace, delete_skill, list_skills
from ..tools import list_tools

STATIC = Path(__file__).parent / "static"


# ----------------------------------------------------------------------------- request bodies

class Settings(BaseModel):
    provider: str = "openai"
    model: str | None = None
    api_key: str | None = None
    base_url: str | None = None


class InspectReq(BaseModel):
    path: str


class RegisterReq(BaseModel):
    name: str
    path: str
    mapping: dict


class ParseReq(BaseModel):
    dataset: str
    text: str


class RunReq(BaseModel):
    dataset: str
    gene: str | None = None
    direction: str = "up"
    niche: str | None = None
    text: str | None = None
    controls: bool = False
    iterations: int = 5
    skill: str | None = "default"


class AskReq(BaseModel):
    dataset: str
    question: str
    history: list = []
    compare_prior: bool = False
    skill: str | None = "default"


class SkillReq(BaseModel):
    key: str


# ----------------------------------------------------------------------------- app state

class State:
    def __init__(self, workspace):
        self.ws = Path(workspace); self.ws.mkdir(parents=True, exist_ok=True); (self.ws / "uploads").mkdir(exist_ok=True)
        self.reg_path = self.ws / "datasets.json"
        self.registry = json.loads(self.reg_path.read_text()) if self.reg_path.exists() else {}
        self.loaded, self.loading, self.load_err = {}, set(), {}
        self.settings = Settings(provider=os.environ.get("PEARL_PROVIDER", "openai"), model=os.environ.get("PEARL_MODEL"))
        self.jobs = {}; self.lock = threading.Lock()

    def llm(self):
        s = self.settings
        return PearlLLM(s.provider, model=s.model or DEFAULT_MODEL.get(s.provider), api_key=s.api_key or None, base_url=s.base_url or None)

    def datasets(self):
        out = [dict(name=k, kind="demo", description=v, path=str(demo_mod.ROOT / demo_mod.DEMOS[k]["file"])) for k, v in demo_mod.list_demos().items()]
        out += [dict(name=k, kind="user", description=v.get("description", ""), path=v["path"]) for k, v in self.registry.items()]
        for o in out:
            o["status"] = "loaded" if o["name"] in self.loaded else "loading" if o["name"] in self.loading else "error" if o["name"] in self.load_err else "not loaded"
            if o["name"] in self.load_err: o["error"] = self.load_err[o["name"]]
        return out

    def get(self, name, wait=True):
        if name in self.loaded: return self.loaded[name]
        if name in demo_mod.DEMOS: fn = lambda: demo_mod.load_demo(name)
        elif name in self.registry:
            spec = self.registry[name]; fn = lambda: PearlDataset.from_h5ad(spec["path"], name=name, **spec["mapping"])
        else: raise HTTPException(404, f"unknown dataset {name}")
        with self.lock:
            if name in self.loaded: return self.loaded[name]
            self.loading.add(name)
        try:
            d = fn(); self.loaded[name] = d; self.load_err.pop(name, None); return d
        except Exception as e:
            self.load_err[name] = f"{type(e).__name__}: {e}"; raise HTTPException(400, self.load_err[name])
        finally:
            self.loading.discard(name)

    def library_dirs(self, name):
        return [demo_mod.library_dir(name)] if name in demo_mod.DEMOS else []


class Job:
    def __init__(self, run_id, req):
        self.id, self.req = run_id, req; self.events = []; self.status = "running"; self.result = None; self.error = None
        self.created = time.strftime("%Y-%m-%dT%H:%M:%S")

    def push(self, e):
        self.events.append(json.loads(json.dumps(e, default=to_json)))


# ----------------------------------------------------------------------------- app

def generic_followups(d):
    ct = d.cell_types[0] if d.cell_types else "this cell type"; ni = d.niches[0] if d.niches else "this niche"
    return {"Mechanism": [f"Which genes have the strongest evidence in {ct}, and how large are their control margins?",
                          f"Which cell types carry the strongest {ni} gene programs here?"],
            "Drug targets": ["Which tested genes would be the most defensible drug targets here, and on which cell type would a drug act?",
                             "Which strong chains involve druggable proteins (receptors, enzymes, secreted factors)?"],
            "Next experiments": ["Which chains are strong but rest on one weak node, and what experiment would firm them up?",
                                 "Propose three follow-up experiments that would test whether the strongest chain is causal."]}


def create_app(workspace=None):
    st = State(workspace or default_workspace())
    app = FastAPI(title="Pearl", docs_url="/api/docs")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    # -- settings ---------------------------------------------------------------------------------------
    @app.get("/api/status")
    def status():
        s = st.settings
        env_key = bool(os.environ.get("OPENAI_API_KEY" if s.provider == "openai" else "ANTHROPIC_API_KEY"))
        return dict(workspace=str(st.ws), provider=s.provider, model=s.model or DEFAULT_MODEL.get(s.provider), base_url=s.base_url,
                    key_set=bool(s.api_key) or env_key, key_source="session" if s.api_key else ("environment" if env_key else None),
                    default_models=DEFAULT_MODEL, skills=list_skills(st.ws))

    @app.post("/api/settings")
    def set_settings(s: Settings):
        if s.provider not in DEFAULT_MODEL: raise HTTPException(400, "provider must be openai or anthropic")
        keep = st.settings.api_key if (s.api_key is None and s.provider == st.settings.provider) else s.api_key
        st.settings = Settings(provider=s.provider, model=s.model or None, api_key=keep or None, base_url=s.base_url or None)
        return status()

    # -- datasets ---------------------------------------------------------------------------------------
    @app.get("/api/datasets")
    def datasets():
        return st.datasets()

    @app.get("/api/datasets/{name}")
    def dataset(name: str):
        d = st.get(name)
        out = d.summary(); out["controls"] = list(controls_for(d)); out["tools"] = list_tools(d)
        ex = demo_mod.demo_examples(name) if name in demo_mod.DEMOS else {"hypotheses": [], "followups": {}}
        out["examples"] = ex["hypotheses"]; out["followups"] = ex["followups"] or generic_followups(d)
        out["library_genes"] = PearlInvestigator(d, st.llm(), workspace=st.ws, library_dirs=st.library_dirs(name)).store.genes
        return out

    @app.get("/api/datasets/{name}/genes")
    def genes(name: str, q: str = "", limit: int = 30):
        d = st.get(name); ql = q.lower()
        hits = [g for g in d.genes if g.lower().startswith(ql)] if ql else d.genes
        return hits[:limit]

    @app.post("/api/datasets/inspect")
    def inspect(r: InspectReq):
        import anndata as ad
        p = Path(r.path).expanduser()
        if not p.exists() or p.suffix != ".h5ad": raise HTTPException(400, f"not an existing .h5ad file: {p}")
        a = ad.read_h5ad(p, backed="r"); obs = a.obs
        cols = []
        for c in obs.columns:
            s = obs[c]; n = int(s.nunique())
            cols.append(dict(name=c, n_unique=n, numeric=bool(str(s.dtype) not in ("category", "object") and n > 2),
                             examples=[str(x) for x in s.astype(str).unique()[:6]]))
        guess = {}
        low = {c.lower(): c for c in obs.columns}
        for key, cands in dict(cell_type=["cell_type", "celltype", "cell_types", "annotation", "final_ct", "celltype_l1"], niche=["niche", "domain", "region", "subregion", "cniche"],
                               unit=["patient", "donor", "mouse_id", "sample", "individual", "animal"], section=["section", "slide", "sample", "slice_id"],
                               group=["condition", "group", "disease", "phenotype", "label"], time=["age", "time", "timepoint", "day"]).items():
            for c in cands:
                if c in low: guess[key] = low[c]; break
        return dict(path=str(p), n_obs=int(a.n_obs), n_vars=int(a.n_vars), obs=cols, obsm=list(a.obsm.keys()), layers=list(a.layers.keys()), guess=guess)

    @app.post("/api/datasets/upload")
    async def upload(file: UploadFile = File(...)):
        if not file.filename.endswith(".h5ad"): raise HTTPException(400, "upload an .h5ad file")
        dest = st.ws / "uploads" / Path(file.filename).name
        with open(dest, "wb") as f:
            while chunk := await file.read(1 << 22): f.write(chunk)
        return dict(path=str(dest))

    @app.post("/api/datasets/register")
    def register(r: RegisterReq):
        name = "".join(ch for ch in r.name if ch.isalnum() or ch in "_-")[:40]
        if not name or name in demo_mod.DEMOS: raise HTTPException(400, "choose another dataset name")
        mapping = {k: v for k, v in r.mapping.items() if (v not in (None, "", "none")) or k == "spatial_key"}
        if mapping.get("spatial_key") in ("", "none"): mapping["spatial_key"] = None
        for k in ("max_cells_per_unit",):
            if k in mapping: mapping[k] = int(mapping[k])
        st.registry[name] = dict(path=r.path, mapping=mapping, description=mapping.pop("description", ""))
        st.loaded.pop(name, None); st.load_err.pop(name, None)
        try:
            d = st.get(name)
        except HTTPException as e:
            st.registry.pop(name, None); raise e
        st.reg_path.write_text(json.dumps(st.registry, indent=1))
        return d.summary()

    @app.delete("/api/datasets/{name}")
    def unregister(name: str):
        """Removes the dataset from the registry (the .h5ad file itself is left untouched)."""
        if name not in st.registry: raise HTTPException(404, "not a registered user dataset")
        st.registry.pop(name); st.loaded.pop(name, None); st.reg_path.write_text(json.dumps(st.registry, indent=1))
        return dict(ok=True)

    # -- skill memory -----------------------------------------------------------------------------------
    @app.get("/api/skills")
    def skills():
        return [PearlSkillMemory(k, st.ws).summary() for k in list_skills(st.ws)]

    @app.post("/api/skills")
    def new_skill(r: SkillReq):
        try: return PearlSkillMemory(r.key, st.ws).summary()
        except ValueError as e: raise HTTPException(400, str(e))

    @app.get("/api/skills/{key}")
    def skill(key: str):
        s = PearlSkillMemory(key, st.ws); d = s.load()
        return dict(s.summary(), lessons=d["lessons"], stats=d["stats"], investigator=d.get("investigator", {}))

    @app.post("/api/skills/{key}/reset")
    def reset_skill(key: str):
        s = PearlSkillMemory(key, st.ws); s.reset(); return s.summary()

    @app.delete("/api/skills/{key}")
    def remove_skill(key: str):
        delete_skill(key, st.ws); return dict(ok=True)

    # -- hypotheses and runs ----------------------------------------------------------------------------
    @app.post("/api/parse")
    def parse(r: ParseReq):
        d = st.get(r.dataset)
        try: h = Pearl(d, llm=st.llm(), skill=None, workspace=st.ws).parse_hypothesis(r.text)
        except Exception as e: raise HTTPException(400, str(e))
        return dict(gene=h.gene, direction=h.direction, niche=h.niche, text=h.text)

    @app.post("/api/runs")
    def start(r: RunReq):
        d = st.get(r.dataset)
        llm = st.llm()
        if not llm.api_key: raise HTTPException(400, "no API key: open Settings and enter your key")
        run_id = time.strftime("%Y%m%d-%H%M%S") + "_" + uuid.uuid4().hex[:6]
        job = Job(run_id, r.model_dump()); st.jobs[run_id] = job
        pearl = Pearl(d, llm=llm, skill=r.skill or None, config=PearlConfig(iterations=max(1, min(int(r.iterations), 10))), workspace=st.ws)

        def work():
            try:
                job.push(dict(event="parsing", text=r.text))
                h = pearl._as_hypothesis(PearlHypothesis(gene=r.gene, direction=r.direction, niche=r.niche, text=r.text) if r.gene else r.text)
                job.push(dict(event="parsed", gene=h.gene, direction=h.direction, niche=h.niche, text=h.text))
                job.result = pearl.verify(h, controls=r.controls, on_event=job.push, run_id=run_id); job.status = "done"
            except Exception as e:
                job.error = f"{type(e).__name__}: {e}"; job.status = "error"
                job.push(dict(event="error", message=job.error, trace=traceback.format_exc()[-1500:]))
        threading.Thread(target=work, daemon=True).start()
        return dict(run_id=run_id)

    @app.get("/api/runs")
    def runs(dataset: str | None = None):
        rows = list_results(st.ws, dataset)
        live = [dict(run_id=j.id, dataset=j.req["dataset"], gene=j.req.get("gene") or (j.req.get("text") or "")[:30], status=j.status, created=j.created)
                for j in st.jobs.values() if j.status == "running"]
        return dict(saved=sorted(rows, key=lambda r: r["created"], reverse=True), running=live)

    @app.get("/api/runs/{run_id}")
    def run(run_id: str):
        j = st.jobs.get(run_id)
        if j and j.status != "done": return dict(status=j.status, error=j.error, events=j.events)
        try: res = load_result(run_id, st.ws)
        except Exception: raise HTTPException(404, "run not found")
        ev = st.ws / "runs" / run_id / "events.jsonl"
        events = [json.loads(l) for l in ev.read_text().splitlines()] if ev.exists() else []
        return dict(status="done", result=res, events=events)

    @app.get("/api/runs/{run_id}/download")
    def download(run_id: str):
        p = st.ws / "runs" / run_id / "result.json"
        if not p.exists(): raise HTTPException(404, "run not found")
        return FileResponse(p, filename=f"pearl_{run_id}.json", media_type="application/json")

    @app.get("/api/runs/{run_id}/events")
    async def stream(run_id: str, start: int = 0):
        j = st.jobs.get(run_id)
        if j is None: raise HTTPException(404, "no live run with this id")

        async def gen():
            i = start
            while True:
                while i < len(j.events):
                    yield f"data: {json.dumps(j.events[i])}\n\n"; i += 1
                if j.status != "running" and i >= len(j.events):
                    yield f"data: {json.dumps(dict(event='stream_end', status=j.status))}\n\n"; break
                await asyncio.sleep(0.3)
        return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    # -- follow-up questions ----------------------------------------------------------------------------
    @app.post("/api/ask")
    async def ask(r: AskReq):
        d = st.get(r.dataset); llm = st.llm()
        if not llm.api_key: raise HTTPException(400, "no API key: open Settings and enter your key")
        inv = PearlInvestigator(d, llm, workspace=st.ws, library_dirs=st.library_dirs(r.dataset), skill=r.skill or None)
        return await asyncio.to_thread(inv.ask, r.question, r.history, r.compare_prior)

    @app.exception_handler(Exception)
    async def err(request, exc):
        return JSONResponse(status_code=500, content={"detail": f"{type(exc).__name__}: {exc}"})

    return app


def serve(host="127.0.0.1", port=8765, workspace=None, open_browser=False):
    import uvicorn
    app = create_app(workspace)
    if open_browser:
        import webbrowser
        threading.Timer(1.0, lambda: webbrowser.open(f"http://{host}:{port}")).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")
