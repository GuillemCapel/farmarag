<div align="center">

# FarmaRAG

**Grounded, cited answers about medicines, straight from the official Spanish drug labels (AEMPS CIMA).**

Hybrid retrieval · local LLMs · citation verification · safety guardrails · reproducible evaluation

[![CI](https://github.com/GuillemCapel/farmarag/actions/workflows/ci.yml/badge.svg)](https://github.com/GuillemCapel/farmarag/actions/workflows/ci.yml)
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
| **Query understanding** | Resolves brand names and typos to the active ingredient (*Nolotil → metamizol*, *ibuprofreno → ibuprofeno*) before any model sees the question, predicts the target label section (*“¿puedo conducir?” → § 4.7*), expands patient language into clinical terms (*“¿engorda?” → aumento de peso*), and adds pharmacological classes to interaction questions, because labels describe interactions by class (*Sintrom → anticoagulantes orales*). |
| **Verified citations** | Each sentence must cite a passage that contains its content words **and every number it states**; invalid citations are stripped and unsupported sentences flagged. |
| **Guardrails** | Out-of-scope and unknown-drug detection *before* calling the LLM (thresholds calibrated on the dev set only), `NO_CONSTA` abstention when the passages do not contain the answer, emergency detection (overdose → 112 / Servicio de Información Toxicológica). |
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

Real runs over the **44 indexed labels (2,459 passages)**, reproducible with `farmarag eval`. Relevance = a passage
from the **right drug and the right label section** (see [Evaluation](#evaluation)). Dev questions were used to
design and calibrate the system; **held-out questions were written afterwards and never used for tuning.**

### Retrieval ablation

Each row adds one component to the previous one.

| Configuration | Hit@1 dev | Hit@5 dev | MRR@10 dev | Hit@1 held-out | Hit@5 held-out | MRR@10 held-out |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 46.0 | 64.7 | 0.544 | 48.9 | 68.1 | 0.577 |
| Dense (multilingual MiniLM) | 35.3 | 57.3 | 0.459 | 40.4 | 59.6 | 0.489 |
| Hybrid (BM25 + dense, RRF) | 47.3 | 68.7 | 0.563 | 46.8 | 74.5 | 0.577 |
| + drug resolver (brands, typos) | 55.3 | 82.7 | 0.670 | 57.4 | 89.4 | 0.685 |
| + section prior | 85.3 | 96.7 | 0.898 | 85.1 | 95.7 | 0.900 |
| + query expansion (lay terms, drug classes) | 84.0 | 97.3 | 0.895 | 83.0 | 95.7 | 0.890 |
| **+ cross-encoder rerank (full system)** | **90.7** | **96.7** | **0.932** | **87.2** | **97.9** | **0.922** |

### Safety and answers

| | Dev | Held-out |
|---|---:|---:|
| Correct refusals before the LLM: out of scope / drug not indexed | 100 % (22/22) | 100 % (10/10) |
| False refusals on answerable questions | 0 % (0/150) | 0 % (0/47) |
| **End-to-end with a local LLM** (Qwen2.5-3B, held-out, 59 questions) | | |
| Refusals on unanswerable questions (incl. info not in the label, e.g. prices) | | 100 % |
| Answers with at least one citation | | 100 % |
| Citation precision (cited passage is the right drug + section) | | 87.1 % |
| Grounding (answer sentences supported by their cited passage) | | 82.9 % |
| Answered (not refused) answerable questions | | 74.5 % |

### What the numbers say

- **Domain structure beats generic retrieval.** Knowing *which drug* and *which section* a question targets
  takes Hit@1 from 46 % to 85 %. The section prior alone is worth +30 points; the reranker adds the last 5.
- **It generalises.** The held-out set stays at 97.9 % Hit@5 and 0 % false refusals. It also earned its keep:
  it exposed a typo-matching bug (*“del ketoprofeno”* was being corrected to *dexketoprofeno*), now fixed
  and covered by a regression test.
- **The weak link is the small LLM, and the guardrails catch it.** On a 2-core CPU, a 3B model refuses 1 in 4
  answerable questions out of caution and occasionally picks the wrong number from a passage. Citation and
  grounding checks flag unsupported sentences in the UI. A 7B model (`ollama pull qwen2.5:7b`) is the
  recommended setting on a 16 GB laptop.
- **No GPU, no API, no money:** the zero-download mode (hashing embeddings, no reranker, extractive answers)
  still reaches 83 % Hit@1 / 95 % Hit@5 on dev in ~3 ms per question ([report](eval/results/baseline-dev/report.md)).

Full reports: [`eval/results/`](eval/results). Measured on a 2-vCPU / 8 GB machine: retrieval with
reranking ≈ 2.4 s, answer generation ≈ 25–50 s. Both are much faster on a normal laptop.

## Quickstart

```bash
git clone https://github.com/GuillemCapel/farmarag && cd farmarag
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[models]"

farmarag ingest          # download 44 drug labels from AEMPS CIMA (~2 min, cached)
farmarag index           # build the hybrid index (downloads a ~220 MB embedding model once)

ollama pull qwen2.5:7b   # free local LLM (https://ollama.com); qwen2.5:3b on machines with 8 GB RAM
FARMARAG_LLM_MODEL=qwen2.5:7b farmarag serve   # → http://127.0.0.1:8000
```

Any OpenAI-compatible local server works too, e.g. llama.cpp (the setup used for the reported numbers):

```bash
pip install "llama-cpp-python[server]"
python -m llama_cpp.server --model qwen2.5-3b-instruct-q4_k_m.gguf --model_alias qwen2.5-3b --port 8081
FARMARAG_LLM_PROVIDER=openai FARMARAG_OPENAI_BASE_URL=http://localhost:8081/v1 \
FARMARAG_LLM_MODEL=qwen2.5-3b farmarag serve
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
$ farmarag ask "¿La domperidona pasa a la leche materna?"

La domperidona se excreta por la leche humana y los lactantes reciben menos del 0,1% de la dosis
materna ajustada por el peso [1].

  [1] DOMPERIDONA GAMIR 10 mg, CÁPSULAS DURAS · 4.6.2 Lactancia
      https://cima.aemps.es/cima/dochtml/ft/57096/4.6.2/FichaTecnica.html
  ⚠ Información extraída de fichas técnicas de la AEMPS (CIMA). No sustituye la consulta con un médico…
  generator=openai-compatible:qwen2.5-3b confidence=1.00 grounding=1.00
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
with guards so that *esomeprazol* is never “corrected” to *omeprazol*). Which section is it about? (regex
intents over 14 SmPC sections; two drugs in one question imply § 4.5 interactions). Is it phrased in patient
language? Brand names are then replaced by the active ingredient for every model, BM25 (Spanish stemming) and
dense retrieval run over the passages of the detected drugs, their rankings are fused with RRF, passages from
the predicted sections are boosted, and a multilingual cross-encoder reranks the top 10.

**4. Scope guard.** Before any LLM call, the question is refused if it is out of scope (no known drug and no
clinical intent), mentions a drug that is not indexed (INN-suffix detection: *-prazol, -sartán, -statina…*),
or retrieval confidence is too low. Thresholds and the reranker pool size were calibrated on the dev set with
[`eval/calibrate.py`](eval/calibrate.py), which refuses to run on the held-out file.

**5. Generation.** A local LLM answers in Spanish using only the numbered passages, citing each sentence as `[n]`,
or replies `NO_CONSTA` when the answer is not there. The prompt also tells it how the question named each drug
(*«orfidal» se refiere a lorazepam*) and, for interactions, each drug's class: small models do not know Spanish
brand names, and without this they refuse questions whose answer is right in front of them.

**6. Verification.** Citations are parsed and checked: out-of-range ones are removed, and each sentence counts as
*supported* only if a cited passage contains ≥ 60 % of its content words and **all of its numbers**. A dose with
a wrong number is caught even if the wording matches. Unsupported sentences are shown to the user as a warning.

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

The end-to-end evaluation runs in two phases (retrieve everything, free the embedding and reranking models,
then generate), so a local LLM fits in the same 8 GB of RAM.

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
- **Small local LLMs.** A 3B model misses two-step inferences (*Sintrom is an oral anticoagulant, and the
  metamizol label warns about oral anticoagulants*) and sometimes quotes the wrong number from a passage.
  Retrieval finds the right passage; a 7B+ model or a hosted model would close most of the gap.
- **Lexical grounding check.** Fast and transparent, but it cannot catch a paraphrase that changes the meaning
  or a correct number taken from the wrong context. Next: an NLI model or an LLM judge for faithfulness.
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
