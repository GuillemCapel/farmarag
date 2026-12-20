<div align="center">

# FarmaRAG

**Grounded, cited answers about medicines, straight from the official Spanish drug labels (AEMPS CIMA).**

Hybrid retrieval · local LLMs · citation verification · safety guardrails · reproducible evaluation

[![CI](https://github.com/TopG-6/farmarag/actions/workflows/ci.yml/badge.svg)](https://github.com/TopG-6/farmarag/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue)
![Cost](https://img.shields.io/badge/runs-100%25%20local%20·%200%20€-0e6b55)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

<img src="docs/demo.png" alt="FarmaRAG web UI: answer with clickable citations and the cited label sections" width="900">

</div>

---

## Why

A drug label (*ficha técnica* / SmPC) is the legal source of truth for a medicine: dosing, contraindications,
pregnancy, interactions, adverse reactions. It is also 20–60 pages long. A general-purpose chatbot answers
these questions fluently, but it can invent a dose, and you have no way to check where the answer came from.

FarmaRAG answers **only** from the official labels published by the Spanish Medicines Agency (AEMPS), cites the
**exact section** of every claim (e.g. *§ 4.2 Posología*), checks that the cited text really supports the
sentence, and **refuses** when the information is not there.

It runs entirely on a laptop: open-source models, no API keys, zero cost.

## Highlights

| | |
|---|---|
| **Section-aware ingestion** | Pulls labels from the public CIMA REST API, cleans HTML (tables included) and chunks *within* regulatory sections, so every passage maps to a citable section. |
| **Hybrid retrieval** | BM25 + multilingual dense embeddings fused with Reciprocal Rank Fusion, then a multilingual cross-encoder reranker. Exact NumPy search: no vector DB needed at this scale. |
| **Query understanding** | Resolves brand names and typos to the active ingredient (*Nolotil → metamizol*, *ibuprofreno → ibuprofeno*), predicts the target label section from the question (*“¿puedo conducir?” → § 4.7*), and expands patient language into clinical terms (*“¿engorda?” → aumento de peso*). |
| **Verified citations** | Each sentence must cite a passage that contains its content words **and every number it states**; invalid citations are stripped and unsupported sentences flagged. |
| **Guardrails** | Out-of-scope and unknown-drug detection *before* calling the LLM, `NO_CONSTA` abstention when the passages do not contain the answer, emergency detection (overdose → 112 / Servicio de Información Toxicológica). |
| **Zero cost, any backend** | Ollama (default), any OpenAI-compatible server (LM Studio, llama.cpp, vLLM), or a deterministic **extractive** mode with no LLM at all. Falls back automatically if the LLM is down. |
| **Measured, not guessed** | 237 hand-labelled questions (technical, colloquial, brand names, typos, two-drug interactions, and questions that must be refused), an ablation of every retrieval component, and a **held-out set** never used for tuning. |
| **Production habits** | Typed, tested (fixtures + mocked API, offline CI), FastAPI service, CLI, Docker Compose with Ollama, lint/format gates. |

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion (offline)"]
        A[AEMPS CIMA<br/>REST API] --> B[HTML → clean text<br/>tables flattened]
        B --> C[Section-aware<br/>chunking]
        C --> D[(Index<br/>BM25 + embeddings)]
    end

    subgraph Query["Question answering"]
        Q[Question] --> U[Query understanding<br/>drug resolver · section intent<br/>lay→clinical expansion]
        U --> R1[BM25]
        U --> R2[Dense]
        R1 --> F[RRF fusion<br/>+ drug filter<br/>+ section prior]
        R2 --> F
        F --> RR[Cross-encoder<br/>reranker]
        RR --> G{Scope guard}
        G -- refuse --> X[Polite refusal]
        G -- answer --> L[Local LLM<br/>Ollama / llama.cpp]
        L --> V[Citation &<br/>grounding check]
        V --> OUT[Answer + cited<br/>sections + warnings]
    end
    D -.-> R1
    D -.-> R2
```

## Results

All numbers below are real runs over the **44 indexed labels (2,459 passages)**, reproducible with `farmarag eval`.
This table uses the **zero-download configuration** (character-n-gram hashing instead of a neural embedder,
no reranker, extractive answers), so every gain comes from the retrieval design itself.

**Retrieval ablation.** Each row adds one component (Hit@k = a passage from the right drug *and* the right
label section appears in the top k).

| Configuration | Hit@1 dev | Hit@5 dev | MRR@10 dev | Hit@1 held-out | Hit@5 held-out | MRR@10 held-out |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 46.0 | 64.7 | 0.544 | 48.9 | 68.1 | 0.577 |
| Hybrid (BM25 + dense, RRF) | 40.7 | 66.0 | 0.508 | 46.8 | 63.8 | 0.546 |
| + drug resolver (brands, typos) | 52.0 | 77.3 | 0.626 | 53.2 | 83.0 | 0.644 |
| + section prior | 82.0 | 93.3 | 0.865 | 76.6 | 91.5 | 0.830 |
| **+ lay→clinical expansion** | **84.0** | **96.0** | **0.886** | **78.7** | **91.5** | **0.848** |

**Scope guard and answers.**

| | Dev (178 q.) | Held-out (59 q.) |
|---|---:|---:|
| Correct refusals: out of scope / drug not indexed | 100 % | 90 % |
| False refusals on answerable questions | 0 % | 0 % |
| Answers with ≥ 1 citation | 100 % | 100 % |
| Citation precision (cited passage is from the right drug + section) | 72.6 % | 73.8 % |
| p50 latency, retrieval + extractive answer | 4 ms | 4 ms |

Takeaways:

- **Domain structure beats generic retrieval.** Knowing *which drug* and *which section* a question targets
  lifts Hit@1 from 46 % to 84 %. The biggest single gain is the section prior (+30 points).
- **No overfitting to the dev set:** the held-out set, written after the rules were frozen, stays at 91.5 % Hit@5.
- **Brand names and typos are solved** (100 % Hit@5); colloquial questions (*“¿engorda?”*, *“¿da sueño?”*)
  remain the hardest style (82–89 %).
- The held-out set did its job: it exposed a bug (typo matching across a stop word turned
  *“del ketoprofeno”* into *dexketoprofeno*), which was fixed and covered by a regression test. The remaining
  miss is *tapentadol*, a drug name without a typical INN suffix: a known limit of the rule-based detector.

Full reports: [`eval/results/`](eval/results).

## Quickstart

```bash
git clone https://github.com/TopG-6/farmarag && cd farmarag
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[models]"

farmarag ingest          # download 44 drug labels from AEMPS CIMA (~2 min, cached)
farmarag index           # build the hybrid index (downloads a ~220 MB embedding model once)

ollama pull qwen2.5:3b   # free local LLM (https://ollama.com). Skip it to use extractive mode.
farmarag serve           # → http://127.0.0.1:8000
```

No LLM installed? Everything still works with grounded extractive answers:

```bash
FARMARAG_LLM_PROVIDER=extractive farmarag serve
```

Or run the whole stack (app + Ollama) with Docker:

```bash
docker compose up --build   # first start ingests and indexes automatically
```

### CLI

```console
$ farmarag ask "¿Puedo tomar Nolotil si tomo Sintrom?"

Según la ficha técnica:
Por consiguiente, metamizol se debe usar con precaución en pacientes que están tomando dosis bajas
de ácido acetilsalicílico como cardioprotector. [1]
...

  [1] METAMIZOL TEVA-RATIOPHARM 575 mg CAPSULAS DURAS EFG · 4.5 Interacción con otros medicamentos…
      https://cima.aemps.es/cima/dochtml/ft/72616/4.5/FichaTecnica.html
  [3] ACENOCUMAROL AUROVITAS 1 MG COMPRIMIDOS EFG · 4.5 Interacción con otros medicamentos…
      https://cima.aemps.es/cima/dochtml/ft/88278/4.5/FichaTecnica.html
  ⚠ Información extraída de fichas técnicas de la AEMPS (CIMA). No sustituye la consulta con un médico…
  generator=extractive confidence=0.67 grounding=1.00 timings={'retrieval': 5.9, 'generation': 0.8}
```

### API

```bash
curl -s localhost:8000/api/ask -H 'content-type: application/json' \
     -d '{"question": "¿El omeprazol interacciona con el clopidogrel?"}'
```

Returns the answer, the citations (drug, section, snippet, link to the official section), a grounding score,
retrieval confidence, warnings and per-stage timings. Interactive docs at `/docs`.

## How it works

**1. Ingestion.** For each active ingredient in [`data/drugs.txt`](data/drugs.txt), FarmaRAG picks one marketed,
single-ingredient product whose label is available by sections, downloads all sections as HTML and converts them
to text, keeping tables row by row. Responses are cached on disk, so re-runs are offline and polite to the public API.

**2. Chunking.** Chunks never cross a section boundary (paragraph packing with overlap, ~1,200 characters).
Each chunk is indexed with a contextual header (`Ibuprofeno — 4.2 Posología y forma de administración`),
which helps both retrievers.

**3. Retrieval.** The question is analysed first. Which drug or drugs? (generic name, brand alias or a typo,
with a guard so that *esomeprazol* is never “corrected” to *omeprazol*). Which section is it about? (regex
intents over 14 SmPC sections). Is it phrased in patient language? Then BM25 (Spanish stemming) and dense
retrieval run over the passages of the detected drugs, their rankings are fused with RRF, passages from the
predicted sections are boosted, and a cross-encoder reranks the top 20.

**4. Scope guard.** Before any LLM call, the question is refused if it is out of scope (no known drug and no
clinical intent), mentions a drug that is not indexed (INN-suffix detection: *-prazol, -sartán, -statina…*),
or retrieval confidence is too low.

**5. Generation.** A local LLM answers in Spanish using only the numbered passages, citing each sentence as `[n]`,
or replies `NO_CONSTA` when the answer is not there.

**6. Verification.** Citations are parsed and checked: out-of-range ones are removed, and each sentence counts as
*supported* only if a cited passage contains ≥ 60 % of its content words and **all of its numbers**. A dose with
a wrong number is caught even if the wording matches.

## Evaluation

Relevance is defined at **section level**: a retrieved passage is relevant when it belongs to the right drug
**and** to one of the label sections that answer the question (e.g. *ibuprofeno · 4.2*). This keeps the labels
robust to label updates and to chunking changes. Gold sections were checked against the label text.

| Set | Answerable | Must refuse | Styles |
|---|---:|---:|---|
| [`questions.jsonl`](eval/questions.jsonl) (dev) | 150 | 28 | technical, colloquial, brand names, typos, two-drug interactions |
| [`questions_heldout.jsonl`](eval/questions_heldout.jsonl) | 47 | 12 | same mix, written after the rules were frozen |

```bash
farmarag eval                                    # retrieval ablation + scope guard (dev set)
farmarag eval --questions eval/questions_heldout.jsonl --out eval/results/heldout
farmarag eval --generation                       # + end-to-end answers with the configured LLM
```

## Project structure

```
src/farmarag/
├── ingest/        CIMA client, HTML cleaning, section-aware chunking
├── retrieval/     index, BM25 + dense, RRF, query understanding, reranker
├── generation/    LLM backends, prompts, extractive answers, citation checks
├── eval/          dataset, IR metrics, ablation runner and report
├── guardrails.py  scope, unknown drugs, emergencies, disclaimers
├── pipeline.py    retrieve → guard → generate → verify
├── api.py         FastAPI app (+ web UI in web/)
└── cli.py         farmarag ingest | index | ask | serve | eval | info
tests/             offline tests: fictional fixtures, mocked CIMA API, scripted LLMs
eval/              questions, generators and saved reports
```

## Limitations and next steps

- **One product per active ingredient.** Labels of different brands of the same molecule are near-identical,
  but strengths and pharmaceutical forms differ. Next: index every presentation and let the user choose.
- **Lexical grounding check.** Fast and transparent, but it cannot catch a paraphrase that changes the meaning.
  Next: an NLI model or an LLM judge for faithfulness.
- **Hand-made query rules.** The section intents and the colloquial thesaurus are explainable and cheap, but manual.
  Next: learn them from query logs or with a small classifier.
- **Ficha técnica only.** The patient leaflet (*prospecto*, `tipoDoc=2`) is supported by the client and would
  suit lay questions better.

## Disclaimer and data

FarmaRAG is a portfolio and research project, **not a medical device** and not medical advice. Always follow
the advice of a doctor or pharmacist. Drug information comes from the public
[CIMA](https://cima.aemps.es) service of the *Agencia Española de Medicamentos y Productos Sanitarios* (AEMPS)
and is downloaded at runtime; it is not redistributed in this repository.

---

<div align="center">
Built by <b>Guillem Capel Solé</b> · MIT License
</div>
