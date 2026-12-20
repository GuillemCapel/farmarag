# FarmaRAG evaluation report

- Corpus: **44 drugs**, **2459 chunks** (AEMPS CIMA, fichas técnicas)
- Embedder: `hashing-2048` · Reranker: `None`
- Questions: 47 answerable + 12 that should be refused (0 skipped)

## Retrieval ablation (answerable questions, relevance = right drug + right section)

| Configuration | Hit@1 | Hit@3 | Hit@5 | MRR@10 | nDCG@10 | Drug@1 | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 48.9 | 61.7 | 68.1 | 0.577 | 0.398 | 78.7 | 2 |
| Dense | 23.4 | 34.0 | 42.6 | 0.333 | 0.256 | 76.6 | 2 |
| Hybrid (RRF) | 46.8 | 57.4 | 63.8 | 0.546 | 0.378 | 80.9 | 5 |
| + drug resolver | 53.2 | 68.1 | 83.0 | 0.644 | 0.467 | 100.0 | 5 |
| + section prior | 76.6 | 87.2 | 91.5 | 0.830 | 0.690 | 100.0 | 4 |
| + lay→clinical expansion | 78.7 | 89.4 | 91.5 | 0.848 | 0.707 | 100.0 | 4 |

### Hit@5 by question style (+ lay→clinical expansion)

| brand | lay | multi_drug | technical | typo |
|---:|---:|---:|---:|---:|
| 100.0 | 81.8 | 100.0 | 100.0 | 100.0 |

## Scope guard (before calling the LLM)

| Correct refusals (out of scope / unknown drug) | False refusals (answerable) |
|---:|---:|
| 90.0 % (n=10) | 0.0 % (n=47) |

## End-to-end answers (`extractive`, n=59)

| Answer rate | Cited answers | Citation precision | Grounding | Refusal on unanswerable | p50 s | p95 s |
|---:|---:|---:|---:|---:|---:|---:|
| 100.0 | 100.0 | 73.8 | 100.0 | 75.0 | 0.0 | 0.0 |

_Generated 2026-12-20 15:44_
