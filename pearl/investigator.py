"""PearlInvestigator: ask follow-up questions about a dataset, answered from Pearl's stored evidence chains.

The investigator queries the evidence library (PearlEvidenceStore) over a few rounds, then answers. It reads what earlier Pearl
runs found; it never re-runs a test. With `compare_prior=True` the same question is also answered by the same model with no
evidence, so the contribution of Pearl's evidence can be seen side by side.

    inv = pearl.PearlInvestigator(ds, llm, library_dirs=[pearl.demo.library_dir("AD")])
    ans = inv.ask("Which microglial genes near plaques have the strongest evidence, and is Trem2 among them?")
    print(ans["answer"])
"""
from __future__ import annotations

import json
import time

from .agent import endpoint_text
from .evidence import PearlEvidenceStore
from .llm import PearlLLMError, parse_json
from .skill import PearlSkillMemory

HOWTO = """How to read Pearl's results: a chain is gene -> cell type -> niche (-> phenotype/time/species), tested node by node
(N1 gene->cell type, N2 cell type->niche, N3 niche->endpoint); each node's p is the harmonic mean p of its tests, the chain's p
is its largest node p, and score (CES) = -log10(chain p). A control arm (NC_gene, NC_pheno, NC_time, ...) repeats the search on
data with the gene map or a label permuted; margin = real score minus the best control score. ABANDONED marks a chain dropped
mid-run, so its score is partial (a lower bound, not a refutation). Genes not listed were not tested here."""


class PearlInvestigator:
    def __init__(self, dataset, llm, workspace=None, library_dirs=(), skill: PearlSkillMemory | str | None = None, rounds=4):
        self.d, self.llm, self.rounds = dataset, llm, rounds
        self.store = PearlEvidenceStore(dataset.name, workspace, library_dirs)
        self.skill = PearlSkillMemory(skill, workspace) if isinstance(skill, str) else skill

    def refresh(self, workspace=None, library_dirs=()):
        self.store = PearlEvidenceStore(self.d.name, workspace, library_dirs)

    def _head(self, question, history):
        d = self.d
        conv = ""
        if history:
            conv = "\nEARLIER IN THIS CONVERSATION:\n" + "\n".join(f"  Q: {h['question']}\n  A: {h['answer'][:800]}" for h in history[-4:]) + "\n"
        return f"""You are a scientific investigator on a spatial / single-cell omics dataset. Pearl is an agent that has already tested
gene -> cell type -> niche chains here and recorded what every test showed. Your competence is knowing what that evidence means
and how to interrogate it.

DATASET: {d.name} ({d.summary()['task_name']}; {d.resolution}; {d.obs.unit.nunique()} units)
Endpoint: {endpoint_text(d, dict(gene='GENE', direction='up', niche=None))}
Cell-type labels: {", ".join(d.cell_types)}
Niches: {", ".join(d.niches)}
{conv}
QUESTION: {question}
"""

    def ask(self, question, history=None, compare_prior=False, on_event=None):
        """Answer a follow-up question. Returns dict(answer, records, queries, cost_usd[, prior_answer])."""
        emit = on_event or (lambda e: None)
        t0 = time.time(); cost = 0.0; transcript, queries = [], []
        skill_txt = self.skill.investigator_text(self.d.name) if self.skill else ""
        head = self._head(question, history)
        answer, lessons = None, []
        for r in range(self.rounds + 1):
            final = r == self.rounds
            body = head + f"""
{HOWTO}
{skill_txt}
{self.store.overview()}
EVIDENCE TOOLS -- query Pearl's previous results before you answer:
{self.store.tool_help()}
"""
            if transcript: body += "\nWHAT YOU HAVE LOOKED UP SO FAR:\n" + "\n\n".join(transcript) + "\n"
            body += ("\nNow answer, using Pearl's results and your own knowledge as you see fit; say which Pearl results you relied on and "
                     "where you went beyond them.\nReturn JSON only: {\"answer\": \"<markdown answer>\", \"genes\": [\"<genes you discuss>\"], "
                     "\"lessons\": [\"<optional short reusable notes about reading THIS dataset's Pearl evidence>\"]}"
                     if final else
                     f"\nEither query the evidence or answer now.\nTo query (round {r + 1} of {self.rounds}, up to 6 tools): "
                     "{\"queries\": [{\"tool\": \"<name>\", \"args\": {...}}]}\nTo answer: {\"answer\": \"<markdown answer>\", \"genes\": [...], \"lessons\": [...]}\nReturn JSON only.")
            try:
                txt, c = self.llm(body); cost += c
            except PearlLLMError as e:
                return dict(question=question, answer=f"(LLM error: {e})", queries=queries, cost_usd=cost)
            j = parse_json(txt) or {}
            if j.get("answer"):
                answer = j["answer"]; lessons = [l for l in (j.get("lessons") or []) if isinstance(l, str)]; break
            qs = j.get("queries") or []
            if not qs and not final: continue
            for q in qs[:6]:
                tool = str(q.get("tool", "")); res = self.store.call(tool, q.get("args") or {})
                transcript.append(f"> {tool}({json.dumps(q.get('args') or {})})\n{res[:2500]}")
                queries.append(dict(tool=tool, args=q.get("args") or {}, result=res[:2500]))
                emit(dict(event="query", tool=tool, args=q.get("args") or {}, chars=len(res)))
        if answer is None: answer = "(no answer was produced)"
        if self.skill and lessons: self.skill.investigator_add(self.d.name, lessons)
        out = dict(question=question, answer=answer, queries=queries, lessons=lessons, cost_usd=round(cost, 4), secs=round(time.time() - t0, 1),
                   n_genes_in_library=len(self.store.genes))
        if compare_prior:
            prompt = self._head(question, history) + ("\nYou have no measured results for this dataset; answer from your own knowledge of the biology.\n"
                                                       "Return JSON only: {\"answer\": \"<markdown answer>\"}")
            try:
                txt, c = self.llm(prompt); out["prior_answer"] = (parse_json(txt) or {}).get("answer") or txt; out["cost_usd"] = round(cost + c, 4)
            except PearlLLMError as e:
                out["prior_answer"] = f"(LLM error: {e})"
        emit(dict(event="answer", cost_usd=out["cost_usd"]))
        return out
