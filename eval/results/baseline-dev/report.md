# FarmaRAG evaluation report

- Corpus: **44 drugs**, **2459 chunks** (AEMPS CIMA, fichas técnicas)
- Embedder: `hashing-2048` · Reranker: `None`
- Questions: 150 answerable + 28 that should be refused (0 skipped)

## Retrieval ablation (answerable questions, relevance = right drug + right section)

| Configuration | Hit@1 | Hit@3 | Hit@5 | MRR@10 | nDCG@10 | Drug@1 | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 46.0 | 59.3 | 64.7 | 0.544 | 0.388 | 74.7 | 3 |
| Dense | 20.7 | 40.7 | 50.7 | 0.341 | 0.237 | 79.3 | 3 |
| Hybrid (RRF) | 40.7 | 58.0 | 66.0 | 0.508 | 0.342 | 79.3 | 5 |
| + drug resolver | 52.0 | 73.3 | 77.3 | 0.626 | 0.462 | 100.0 | 4 |
| + section prior | 82.0 | 89.3 | 93.3 | 0.865 | 0.737 | 100.0 | 4 |
| + lay→clinical expansion | 84.0 | 92.0 | 96.0 | 0.886 | 0.756 | 100.0 | 4 |

### Hit@5 by question style (+ lay→clinical expansion)

| brand | lay | multi_drug | technical | typo |
|---:|---:|---:|---:|---:|
| 100.0 | 89.4 | 100.0 | 98.4 | 100.0 |

## Scope guard (before calling the LLM)

| Correct refusals (out of scope / unknown drug) | False refusals (answerable) |
|---:|---:|
| 100.0 % (n=22) | 0.0 % (n=150) |

## End-to-end answers (`extractive`, n=178)

| Answer rate | Cited answers | Citation precision | Grounding | Refusal on unanswerable | p50 s | p95 s |
|---:|---:|---:|---:|---:|---:|---:|
| 100.0 | 100.0 | 72.6 | 100.0 | 78.6 | 0.0 | 0.0 |

_Generated 2026-12-20 15:44_
