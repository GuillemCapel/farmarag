# FarmaRAG evaluation report

- Corpus: **44 drugs**, **2459 chunks** (AEMPS CIMA, fichas técnicas)
- Embedder: `hashing-2048` · Reranker: `None`
- Questions: 150 answerable + 28 that should be refused (0 skipped)

## Retrieval ablation (answerable questions, relevance = right drug + right section)

| Configuration | Hit@1 | Hit@3 | Hit@5 | MRR@10 | nDCG@10 | Drug@1 | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 46.0 | 59.3 | 64.7 | 0.544 | 0.388 | 74.7 | 1 |
| Dense | 20.7 | 40.7 | 50.7 | 0.341 | 0.237 | 79.3 | 1 |
| Hybrid (RRF) | 40.7 | 58.0 | 66.0 | 0.508 | 0.342 | 79.3 | 2 |
| + drug resolver | 49.3 | 69.3 | 74.7 | 0.599 | 0.438 | 100.0 | 2 |
| + section prior | 80.7 | 87.3 | 90.7 | 0.850 | 0.714 | 100.0 | 2 |
| + query expansion | 83.3 | 91.3 | 94.7 | 0.878 | 0.744 | 100.0 | 2 |

### Hit@5 by question style (+ query expansion)

| brand | lay | multi_drug | technical | typo |
|---:|---:|---:|---:|---:|
| 95.0 | 89.4 | 100.0 | 98.4 | 90.0 |

## Scope guard (before calling the LLM)

| Correct refusals (out of scope / unknown drug) | False refusals (answerable) |
|---:|---:|
| 100.0 % (n=22) | 0.0 % (n=150) |

## End-to-end answers (`extractive`, n=178)

| Answer rate | Cited answers | Citation precision | Grounding | Refusal on unanswerable | p50 s | p95 s |
|---:|---:|---:|---:|---:|---:|---:|
| 100.0 | 100.0 | 72.2 | 100.0 | 78.6 | 0.0 | 0.0 |

_Generated 2026-12-20 20:33_
