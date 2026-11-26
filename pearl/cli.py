"""Command line:  pearl serve | pearl verify | pearl ask | pearl skills | pearl runs"""
from __future__ import annotations

import argparse
import json
import sys


def _dataset(args):
    import pearl
    if args.dataset in pearl.list_demos(): return pearl.load_demo(args.dataset)
    mapping = json.loads(args.mapping) if args.mapping else {}
    return pearl.PearlDataset.from_h5ad(args.dataset, **mapping)


def _llm(args):
    import pearl
    return pearl.PearlLLM(args.provider, model=args.model, api_key=args.api_key, base_url=args.base_url)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pearl", description="Pearl: verify hierarchical hypotheses on spatial and single-cell omics")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="launch the local web app"); s.add_argument("--host", default="127.0.0.1"); s.add_argument("--port", type=int, default=8765)
    s.add_argument("--workspace"); s.add_argument("--open", action="store_true")
    for name in ("verify", "ask"):
        p = sub.add_parser(name)
        p.add_argument("--dataset", required=True, help="demo name (AD) or path to an .h5ad")
        p.add_argument("--mapping", help='JSON column mapping for an .h5ad, e.g. \'{"cell_type":"celltype","niche":"domain","unit":"sample"}\'')
        p.add_argument("--provider", default="openai", choices=["openai", "anthropic"]); p.add_argument("--model"); p.add_argument("--api-key"); p.add_argument("--base-url")
        p.add_argument("--skill", default="default"); p.add_argument("--workspace")
    v = sub.choices["verify"]
    v.add_argument("--gene"); v.add_argument("--direction", default="up"); v.add_argument("--niche"); v.add_argument("--text", help="free-text hypothesis")
    v.add_argument("--iterations", type=int, default=5); v.add_argument("--controls", action="store_true")
    a = sub.choices["ask"]; a.add_argument("question"); a.add_argument("--compare-prior", action="store_true")
    k = sub.add_parser("skills", help="list / show / reset skill memories"); k.add_argument("action", choices=["list", "show", "reset"]); k.add_argument("key", nargs="?")
    k.add_argument("--workspace")
    r = sub.add_parser("runs", help="list saved results"); r.add_argument("--workspace"); r.add_argument("--dataset")
    args = ap.parse_args(argv)

    import pearl
    if args.cmd == "serve":
        from .web.server import serve
        print(f"Pearl web app: http://{args.host}:{args.port}  (Ctrl+C to stop)")
        serve(args.host, args.port, args.workspace, args.open); return
    if args.cmd == "skills":
        if args.action == "list":
            for key in pearl.list_skills(args.workspace): print(json.dumps(pearl.PearlSkillMemory(key, args.workspace).summary()))
        elif args.action == "show": print(json.dumps(pearl.PearlSkillMemory(args.key, args.workspace).load(), indent=1))
        else: pearl.PearlSkillMemory(args.key, args.workspace).reset(); print("reset", args.key)
        return
    if args.cmd == "runs":
        for row in pearl.list_results(args.workspace, args.dataset): print(json.dumps(row))
        return
    d = _dataset(args); llm = _llm(args)
    if args.cmd == "verify":
        p = pearl.Pearl(d, llm=llm, skill=args.skill, config=pearl.PearlConfig(iterations=args.iterations), workspace=args.workspace)
        h = pearl.PearlHypothesis(args.gene, args.direction, niche=args.niche, text=args.text) if args.gene else args.text
        if h is None: sys.exit("give --gene or --text")
        def show(e):
            k = e["event"]
            if k == "chain_start": print(f"[{e['arm']}] iteration {e['chain']}: {e['cell_type']} -> {e['niche']}")
            elif k == "test" and not e["skipped"]: print(f"    {e['node'][:2]} {e['tool']:<32} p={e['p']:.3g}")
            elif k == "chain_done": print(f"  chain CES {e['CES']:.2f}" + ("  (abandoned)" if e["abandoned"] else ""))
        res = p.verify(h, controls=args.controls, on_event=show)
        print(json.dumps(dict(run_id=res["run_id"], CES=res["CES"], best_chain=res["best_chain"], margin=res["margin"], controls=res["controls"], cost_usd=res["cost_usd"]), indent=1))
    else:
        libs = [pearl.library_dir(args.dataset)] if args.dataset in pearl.list_demos() else []
        ans = pearl.PearlInvestigator(d, llm, workspace=args.workspace, library_dirs=libs, skill=args.skill).ask(args.question, compare_prior=args.compare_prior)
        print(ans["answer"])
        if args.compare_prior: print("\n--- without Pearl evidence ---\n" + ans["prior_answer"])


if __name__ == "__main__":
    main()
