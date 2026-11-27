"""Web API test with the mock LLM (no API calls)."""
import json
import tempfile
import time

from fastapi.testclient import TestClient

import pearl.web.server as srv
from test_pipeline import MockLLM


def test_web_flow():
    ws = tempfile.mkdtemp()
    app = srv.create_app(ws)
    srv.State.llm = lambda self: MockLLM()            # replace the real LLM
    c = TestClient(app)
    assert c.get("/").status_code == 200
    ds = c.get("/api/datasets").json(); assert ds[0]["name"] == "AD"
    info = c.get("/api/datasets/AD").json(); assert info["task"] == "A" and len(info["examples"]) == 6 and set(info["followups"]) == {"Mechanism", "Drug targets", "Next experiments"} and len(info["library_genes"]) == 87
    assert "Trem2" in c.get("/api/datasets/AD/genes?q=trem").json()
    r = c.post("/api/runs", json=dict(dataset="AD", gene="Trem2", niche="plaque_adjacent", iterations=2, controls=True, skill="webtest")).json()
    lines = [l for l in c.get(f"/api/runs/{r['run_id']}/events").text.splitlines() if l.startswith("data:")]
    evs = [json.loads(l[5:]) for l in lines]
    assert evs[-1]["event"] == "stream_end" and evs[-1]["status"] == "done", evs[-3:]
    res = c.get(f"/api/runs/{r['run_id']}").json(); assert res["result"]["best_chain"].startswith("Micro")
    assert c.get("/api/runs").json()["saved"][0]["run_id"] == r["run_id"]
    assert any(s["key"] == "webtest" for s in c.get("/api/skills").json())
    ans = c.post("/api/ask", json=dict(dataset="AD", question="Is Trem2 supported?", compare_prior=True)).json()
    assert "Trem2" in ans["answer"] and "prior_answer" in ans
    insp = c.post("/api/datasets/inspect", json=dict(path=info["tools"] and str(srv.demo_mod.ROOT / "AD/ad_starmap_plaque.h5ad"))).json()
    assert insp["guess"]["cell_type"] == "cell_type"
    reg = c.post("/api/datasets/register", json=dict(name="AD_copy", path=insp["path"], mapping=dict(cell_type="cell_type", niche="niche", unit="sample", section="sample"))).json()
    assert reg["task"] == "A" and reg["n_obs"] == 20006
    print("web ok", len(evs), "events")


if __name__ == "__main__":
    test_web_flow()
