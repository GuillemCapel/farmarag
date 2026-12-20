"""Calibrate the reranker confidence threshold and candidate pool size on the DEV set.

Usage: python eval/calibrate.py eval/questions.jsonl [candidates]
Writes eval/results/calibration.json. Never run this on the held-out set.
"""

import json
import sys
import time
from pathlib import Path

from farmarag.config import get_settings
from farmarag.eval.dataset import load_questions
from farmarag.pipeline import FarmaRAG
from farmarag.retrieval.query import unknown_drug_mentions

path = Path(sys.argv[1])
candidates = int(sys.argv[2]) if len(sys.argv) > 2 else 20
assert "heldout" not in path.name, "calibration must only use the dev set"

rag = FarmaRAG.from_settings(get_settings())
cfg = rag.retrieval_config.with_(candidates=candidates)
rows = []
for q in load_questions(path):
    t = time.perf_counter()
    res = rag.retriever.retrieve(q.question, top_k=5, config=cfg)
    rows.append(
        {
            "id": q.id,
            "type": q.type,
            "confidence": res.confidence,
            "has_drug": bool(res.detected_drugs),
            "has_section": bool(res.predicted_sections),
            "unknown_drug": bool(unknown_drug_mentions(q.question, rag.resolver)),
            "hit1": bool(res.results) and q.is_relevant(res.results[0].chunk),
            "hit5": any(q.is_relevant(r.chunk) for r in res.results),
            "ms": (time.perf_counter() - t) * 1000,
        }
    )

ans = [r for r in rows if r["type"] == "answerable"]
print(
    f"candidates={candidates}  hit@1={sum(r['hit1'] for r in ans) / len(ans):.3f}  "
    f"hit@5={sum(r['hit5'] for r in ans) / len(ans):.3f}  "
    f"p50={sorted(r['ms'] for r in rows)[len(rows) // 2]:.0f} ms"
)
for thr in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2):
    false_ref = sum(r["confidence"] < thr for r in ans if r["has_drug"]) / len(ans)
    print(f"  threshold {thr:<6} false refusals (drug detected) = {false_ref:.3f}")
print("lowest answerable confidences:", sorted(round(r["confidence"], 4) for r in ans)[:12])
neg = [r for r in rows if r["type"] in ("out_of_scope", "not_in_corpus")]
print(
    "negatives (conf, has_drug, has_section, unknown):",
    [(round(r["confidence"], 3), r["has_drug"], r["has_section"], r["unknown_drug"]) for r in neg],
)
out = Path("eval/results/calibration.json")
out.write_text(json.dumps({"candidates": candidates, "rows": rows}, indent=1), encoding="utf-8")
