"""Offline tests: the full verify loop, controls, skill memory and investigator with a scripted (mock) LLM. No API calls."""
import json
import tempfile

import pearl
from pearl.llm import PearlLLM


class MockLLM(PearlLLM):
    """Answers each Pearl prompt type with a fixed, valid JSON reply."""

    def __init__(self, cell_type="Micro"):
        super().__init__("openai", model="mock", api_key="none"); self.ct = cell_type; self.n = 0

    def __call__(self, prompt):
        self.n += 1
        if "Propose ONE" in prompt:
            ct = self.ct if "iteration 1:" not in prompt else "Astro"
            return json.dumps({"reasoning": "mock", "cell_type": ct, "niche": "plaque_adjacent", "hypothesis": "mock chain"}), 0.0
        if "CURRENT NODE: N1" in prompt:
            return json.dumps({"reasoning": "mock", "tests": [{"tool": "specificity", "params": {}}, {"tool": "marker_auroc", "params": {}},
                                                               {"tool": "local_contrast", "params": {}}], "stop": True}), 0.0
        if "CURRENT NODE: N2" in prompt:
            return json.dumps({"reasoning": "mock", "tests": [{"tool": "state_in_region", "params": {"region_out": "plaque_distant"}},
                                                               {"tool": "gene_high_fraction_in_region", "params": {}},
                                                               {"tool": "abundance_in_region", "params": {}}], "stop": True}), 0.0
        if "lessons" in prompt and "Trajectory" in prompt:
            return json.dumps({"lessons": ["state_in_region against plaque_distant is informative"]}), 0.0
        if "EVIDENCE TOOLS" in prompt:
            if "WHAT YOU HAVE LOOKED UP" not in prompt:
                return json.dumps({"queries": [{"tool": "gene", "args": {"name": "Trem2"}}]}), 0.0
            return json.dumps({"answer": "Trem2 -> Micro scores 2.22.", "genes": ["Trem2"], "lessons": []}), 0.0
        return json.dumps({"gene": "Trem2", "direction": "up", "niche": "plaque_adjacent"}), 0.0


def test_verify_and_investigate():
    ws = tempfile.mkdtemp()
    d = pearl.load_demo("AD")
    p = pearl.Pearl(d, llm=MockLLM(), skill="test", config=pearl.PearlConfig(iterations=2), workspace=ws)
    events = []
    res = p.verify(pearl.PearlHypothesis("Trem2", "up", niche="plaque_adjacent"), controls=True, on_event=events.append)
    assert res["best_chain"].startswith("Micro") and res["CES"] > 1.0
    assert set(res["arms"]) == {"POS", "NC_gene"} and res["margin"] is not None
    kinds = {e["event"] for e in events}
    assert {"run_start", "chain_start", "plan", "test", "node_done", "chain_done", "run_done"} <= kinds
    assert pearl.load_result(res["run_id"], ws)["CES"] == res["CES"]
    assert pearl.PearlSkillMemory("test", ws).summary()["n_lessons"] == 1
    h = p.parse_hypothesis("Trem2 goes up in microglia near plaques")
    assert h.gene == "Trem2" and h.niche == "plaque_adjacent"
    inv = pearl.PearlInvestigator(d, MockLLM(), workspace=ws, library_dirs=[pearl.library_dir("AD")])
    ans = inv.ask("Is Trem2 supported?")
    assert "Trem2" in ans["answer"] and ans["queries"]
    print(res["CES"], res["margin"], res["best_chain"], len(events))


if __name__ == "__main__":
    test_verify_and_investigate()
