# FarmaRAG evaluation report

- Corpus: **44 drugs**, **2459 chunks** (AEMPS CIMA, fichas técnicas)
- Embedder: `fastembed:sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` · Reranker: `fastembed:BAAI/bge-reranker-v2-m3-int8`
- Questions: 47 answerable + 12 that should be refused (0 skipped)

## Retrieval ablation (answerable questions, relevance = right drug + right section)

| Configuration | Hit@1 | Hit@3 | Hit@5 | MRR@10 | nDCG@10 | Drug@1 | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 48.9 | 61.7 | 68.1 | 0.577 | 0.398 | 78.7 | 1 |
| Dense | 40.4 | 55.3 | 59.6 | 0.489 | 0.278 | 72.3 | 8 |
| Hybrid (RRF) | 46.8 | 63.8 | 74.5 | 0.577 | 0.381 | 78.7 | 8 |
| + drug resolver | 57.4 | 76.6 | 89.4 | 0.685 | 0.489 | 100.0 | 8 |
| + section prior | 85.1 | 95.7 | 95.7 | 0.900 | 0.771 | 100.0 | 9 |
| + query expansion | 83.0 | 95.7 | 95.7 | 0.890 | 0.781 | 100.0 | 10 |
| + cross-encoder rerank | 87.2 | 97.9 | 97.9 | 0.922 | 0.787 | 100.0 | 2452 |

### Hit@5 by question style (+ cross-encoder rerank)

| brand | lay | multi_drug | technical | typo |
|---:|---:|---:|---:|---:|
| 100.0 | 95.5 | 100.0 | 100.0 | 100.0 |

## Scope guard (before calling the LLM)

| Correct refusals (out of scope / unknown drug) | False refusals (answerable) |
|---:|---:|
| 100.0 % (n=10) | 0.0 % (n=47) |

## End-to-end answers (`openai-compatible:qwen2.5-3b`, n=59)

| Answer rate | Cited answers | Citation precision | Grounding | Refusal on unanswerable | p50 s | p95 s |
|---:|---:|---:|---:|---:|---:|---:|
| 74.5 | 100.0 | 87.1 | 82.9 | 100.0 | 37.7 | 52.4 |

_Generated 2026-12-20 19:50_
