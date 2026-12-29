<p align="center"><img src="docs/pearl_logo@2x.png" alt="Pearl" width="360"></p>

# Pearl

Pearl verifies hierarchical biological hypotheses on spatial and single-cell omics data.

A hypothesis is often stated coarsely: *a gene is associated with a niche, a phenotype, age or a species difference*. The
mechanism behind it is hierarchical: the gene acts in a particular cell type, the cell type changes in a particular niche, and the
niche tracks the endpoint. Pearl searches the data for these hidden levels, tests every link with published statistics, and
returns a **chain evidence score (CES)** together with the full evidence chain.

<p align="center"><img src="docs/pearl_overview.png" alt="Pearl overview: iterative hypothesis verification, within-node exploration and the across-node constraint" width="900"></p>

```
gene ──N1──> cell type ──N2──> niche ──N3──> phenotype / time / species
```

- Over *T* iterations an LLM agent proposes one chain per iteration. It sees only the gene, the endpoint, the label names in the
  dataset, its own earlier test results and the skill memory. It never sees expression values.
- Inside each node, the agent chooses 3–6 tests and their comparison objects over up to 3 rounds. Every executed test counts,
  failures included.
- Scoring:
  - **node *P*** = harmonic mean *P* of all tests at the node.
  - **chain *P*** = the largest node *P* (intersection–union: the weakest link decides).
  - **CES** = −log10 of the best chain *P*.
  - A chain is abandoned as soon as one node is weaker than the best chain so far.
- Optional **negative controls** run the same search on data with one link broken (the gene map rotated or permuted, or the
  phenotype, time or compartment labels permuted). The **margin** is CES on the real data minus the best control CES.
- A **skill memory**, stored under a key you choose, carries each test's track record and short lessons from one hypothesis to
  the next.
- The **investigator** answers follow-up questions from the stored evidence chains of a dataset. It never re-runs a test.

## Demo

The AD demo in the local web app (`pearl serve`). The hypothesis is typed in plain language and names no cell type: "IL-33
rises next to amyloid plaques in the Alzheimer's brain."

- **Iteration 1** tried astrocytes, the textbook source of IL-33. The gene-to-cell-type node failed (*P* = 0.98, CES 0.01).
- **Iteration 2** moved to oligodendrocytes (MOL) and reached CES 1.71 (node *P* 0.005 and 0.020), a margin of +0.58 over the
  NC_gene control. This matches the report of disease-associated oligodendrocytes near plaques (Kenigsbuch et al., Nat
  Neurosci 2022).
- **Iterations 3 and 4** tested oligodendrocyte precursors (OPC) and endothelial cells; neither came close.

The video then asks a drug-target follow-up question, compared with the same model answering without Pearl's evidence.

**1. Pick a dataset and type the hypothesis.** Pearl reads the gene, direction and endpoint from the sentence.

<p align="center"><img src="docs/demo_1_hypothesis.gif" alt="Typing a free-text hypothesis" width="900"></p>

**2. Watch the optimisation (16x).** Each iteration is a strand of beads, gene → cell type → niche. A link darkens as its node's
*P* gets smaller. The astrocyte chain fails at the first link, the oligodendrocyte chain becomes the best chain, and the agent
notebook shows the reasoning and every test. The NC_gene control then runs the same search on permuted data.

<p align="center"><img src="docs/demo_2_optimisation.gif" alt="Live chain optimisation" width="900"></p>

**3. Inspect the evidence.** Switch between the real data and the control, and open the best chain to see each test, its *P*
and why the agent chose it.

<p align="center"><img src="docs/demo_3_evidence.gif" alt="Inspecting the best chain" width="900"></p>

**4. Ask a follow-up question.** A drug-target question answered from Pearl's stored evidence, next to the same model's
answer without it. Then the saved results and the memory key.

<p align="center"><img src="docs/demo_4_followup.gif" alt="Follow-up question" width="900"></p>

Full-resolution video of the whole session: [docs/pearl_demo.mp4](docs/pearl_demo.mp4) (1 min 56 s; the analysis is shown at
16x and the follow-up wait at 5x). A single-loop GIF of the whole session is at [docs/pearl_demo.gif](docs/pearl_demo.gif).
This live run used gpt-6.1-sol with T = 4 and cost $0.23.

## Install

```bash
conda create -n pearl python=3.11 -y && conda activate pearl
pip install -e ".[all]"          # core + Anthropic SDK + web app
```

## Quick start (Python)

```python
import pearl

ds  = pearl.load_demo("AD")                         # STARmap PLUS, 13-month AD mouse brain; endpoint: plaque-adjacent niche
llm = pearl.PearlLLM("openai")                       # reads OPENAI_API_KEY; or pearl.PearlLLM("anthropic") with ANTHROPIC_API_KEY
p   = pearl.Pearl(ds, llm=llm, skill="my_ad_study")  # the skill memory key

res = p.verify(pearl.PearlHypothesis("Trem2", direction="up", niche="plaque_adjacent"), controls=True)
print(res["CES"], res["best_chain"], res["margin"])

# a free-text hypothesis is parsed into gene + direction (+ niche) by the same model
res = p.verify("Apoe is induced in plaque-associated microglia")

# live progress: every proposal, plan, test result and chain score is an event
res = p.verify("Gfap", on_event=lambda e: print(e["event"], e.get("tool", ""), e.get("p", "")))

# follow-up questions over the stored evidence (your runs plus the AD demo library of 87 genes)
inv = pearl.PearlInvestigator(ds, llm, library_dirs=[pearl.library_dir("AD")], skill="my_ad_study")
print(inv.ask("Which microglial genes have the strongest evidence near plaques, and how large are their control margins?")["answer"])
```

`pearl.chain_table(res)` flattens a result into one row per executed test.

## Your own data

```python
ds = pearl.PearlDataset.from_h5ad(
    "lung_xenium.h5ad",
    cell_type="final_CT", niche="CNiche",          # labels
    unit="patient", section="sample",               # biological replicate and tissue section
    group="condition", phenotype_up="fibrosis", phenotype_down="unaffected",   # -> phenotype endpoint
    counts_layer="counts", spatial_key="spatial")
```

| You map | Task | Chain |
|---|---|---|
| `niche` only | A, niche endpoint | gene → cell type → niche |
| `group` + `phenotype_up/down` | B, phenotype endpoint | gene → cell type → niche → phenotype |
| `time` | C, time endpoint | gene → cell type → niche → time |
| `species` + `time` | S, cross-species | gene → cell type → developmental trajectory → conserved or divergent |

- Data with coordinates (`obsm["spatial"]`, or `x`/`y` columns) uses the **spatial** test library. Its nulls are unit-level rank
  tests when there are 4 or more units, otherwise spin (rotation) nulls within each section.
- Without coordinates, Pearl uses the **single-cell** library. There the compartment is an organ or region, inference is at the
  unit level, and pseudobulk DE uses pydeseq2 when raw counts are available.
- Spot data with deconvolved proportions is supported through `proportions_key`.

## Web app

```bash
pearl serve --port 8765     # then open http://127.0.0.1:8765
```

- **Verify.**
  1. Pick a reference dataset in the sentence "In [dataset], I think …" (the AD demo, or add your own .h5ad by path or upload
     and map its columns).
  2. Type the hypothesis in plain language. Pearl reads the target gene, direction and endpoint from the text, then shows you
     how it read it.
  3. Watch the optimisation live. Each iteration is a strand of beads (gene → cell type → niche → endpoint). A thread darkens
     and thickens as its node's *P* gets smaller, and the best chain is pinned on top.
  - The agent notebook beside the strands shows the reasoning and every test as they happen. Click a strand to see all of its
    tests.
- **Ask.** Follow-up questions over the stored evidence chains, with example questions in three groups: mechanism, drug
  targets and next experiments. You can also get the same model's answer without Pearl's evidence, for comparison.
- **Results.** Every run is saved under `~/.pearl/runs/<run_id>/` (`result.json`, `events.jsonl`). Reopen or download any of
  them.
- **Memory.** Create, open, clear or delete memory keys (the skill memory).

The API key is entered under the model button at the top right. It stays in the server's memory and is never written to disk.
`OPENAI_API_KEY` or `ANTHROPIC_API_KEY` from the environment is used when set. Default models: `gpt-6.1-sol` (OpenAI, the
model used in the paper) and `claude-opus-5-5` (Anthropic). Any OpenAI-compatible server works through Base URL.

## Command line

```bash
pearl verify --dataset AD --gene Trem2 --niche plaque_adjacent --iterations 5 --controls --skill my_ad_study
pearl verify --dataset data.h5ad --mapping '{"cell_type":"celltype","niche":"domain","unit":"sample"}' --text "Spp1 rises in macrophages in the tumour core"
pearl ask --dataset AD "Is Ctsb supported in plaque-adjacent microglia?" --compare-prior
pearl skills list | pearl skills show my_ad_study | pearl skills reset my_ad_study
pearl runs --dataset AD
```

## Layout

```
pearl/
  data.py          PearlDataset, .h5ad loader, shared statistics (spin nulls, one-sided p)
  tools/           spatial.py (spatial test library), singlecell.py (single-cell + cross-species), resources/ (LIANA, CollecTRI)
  controls.py      negative controls (NC_gene, NC_pheno, NC_time, NC_organ, NC_species)
  agent.py         PearlAgent: chain proposal, node loop, HMP/IUT scoring, early abandonment, reflection
  core.py          Pearl: verify(), parse_hypothesis(), result storage
  skill.py         PearlSkillMemory: keyed skill memory
  evidence.py      PearlEvidenceStore: queryable library of stored results
  investigator.py  PearlInvestigator: follow-up questions
  llm.py           PearlLLM: OpenAI-compatible and Anthropic providers, token and cost accounting
  web/             FastAPI server + static front end (no build step)
demo/AD/           demo dataset, the 19 literature hypotheses, and the stored evidence library (87 genes)
tests/             offline tests with a scripted LLM (no API calls)
```

Run the tests with `cd tests && pytest -q`.

## License

Pearl is released under the Penn Academic Software License for internal research and non-commercial use; see [LICENSE](LICENSE).
For commercial use, contact the Zhi Huang lab at the University of Pennsylvania.
