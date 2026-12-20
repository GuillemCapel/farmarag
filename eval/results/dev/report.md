# FarmaRAG evaluation report

- Corpus: **44 drugs**, **2459 chunks** (AEMPS CIMA, fichas técnicas)
- Embedder: `fastembed:sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` · Reranker: `fastembed:BAAI/bge-reranker-v2-m3-int8`
- Questions: 150 answerable + 28 that should be refused (0 skipped)

## Retrieval ablation (answerable questions, relevance = right drug + right section)

| Configuration | Hit@1 | Hit@3 | Hit@5 | MRR@10 | nDCG@10 | Drug@1 | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 46.0 | 59.3 | 64.7 | 0.544 | 0.388 | 74.7 | 1 |
| Dense | 35.3 | 51.3 | 57.3 | 0.459 | 0.282 | 67.3 | 8 |
| Hybrid (RRF) | 47.3 | 60.7 | 68.7 | 0.563 | 0.394 | 78.7 | 9 |
| + drug resolver | 55.3 | 74.0 | 82.7 | 0.670 | 0.511 | 100.0 | 9 |
| + section prior | 85.3 | 92.7 | 96.7 | 0.898 | 0.786 | 100.0 | 10 |
| + query expansion | 84.0 | 94.0 | 97.3 | 0.895 | 0.803 | 100.0 | 10 |
| + cross-encoder rerank | 90.7 | 95.3 | 96.7 | 0.932 | 0.789 | 100.0 | 2378 |

### Hit@5 by question style (+ cross-encoder rerank)

| brand | lay | multi_drug | technical | typo |
|---:|---:|---:|---:|---:|
| 90.0 | 93.6 | 100.0 | 100.0 | 100.0 |

## Scope guard (before calling the LLM)

| Correct refusals (out of scope / unknown drug) | False refusals (answerable) |
|---:|---:|
| 100.0 % (n=22) | 0.0 % (n=150) |

_Generated 2026-12-20 19:38_
