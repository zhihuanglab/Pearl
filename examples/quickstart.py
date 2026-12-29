"""Pearl quick start on the AD demo.  Usage:  set OPENAI_API_KEY in your environment, then run python examples/quickstart.py"""
import pearl

ds = pearl.load_demo("AD")
print(ds)
llm = pearl.PearlLLM("openai")                      # reads OPENAI_API_KEY; pearl.PearlLLM("anthropic") reads ANTHROPIC_API_KEY
p = pearl.Pearl(ds, llm=llm, skill="quickstart", config=pearl.PearlConfig(iterations=3))


def show(e):
    if e["event"] == "chain_start": print(f"\niteration {e['chain']}: {e['cell_type']} -> {e['niche']}\n  {e['reasoning']}")
    elif e["event"] == "test" and not e["skipped"]: print(f"    {e['node'][:2]} {e['tool']:<34} P = {e['p']:.3g}")
    elif e["event"] == "chain_done": print(f"  chain CES = {e['CES']:.2f}" + ("  (abandoned)" if e["abandoned"] else ""))


res = p.verify(pearl.PearlHypothesis("Trem2", "up", niche="plaque_adjacent", text="Trem2 is induced in plaque-associated microglia"),
               controls=True, on_event=show)
print(f"\nCES {res['CES']:.2f}  best chain {res['best_chain']}  margin over controls {res['margin']:+.2f}  cost ${res['cost_usd']:.2f}")
print(pearl.chain_table(res).head(12).to_string())

inv = pearl.PearlInvestigator(ds, llm, library_dirs=[pearl.library_dir("AD")], skill="quickstart")
ans = inv.ask("Which genes have the strongest plaque-adjacent microglial evidence here, and where does Trem2 rank?")
print("\n" + ans["answer"])
