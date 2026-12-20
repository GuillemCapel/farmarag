"""Evaluation runner: retrieval ablation, abstention and end-to-end answer quality."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

from farmarag.config import Settings
from farmarag.eval.dataset import EvalQuestion, load_questions
from farmarag.eval.metrics import hit_at_k, mean, ndcg_at_k, percentile, reciprocal_rank
from farmarag.pipeline import FarmaRAG
from farmarag.retrieval.retriever import RetrievalConfig, Retriever
from farmarag.text import normalize

_OFF = {"drug_filter": False, "section_prior": False, "query_expansion": False, "rerank": False}
ABLATIONS: list[tuple[str, RetrievalConfig]] = [
    ("BM25", RetrievalConfig("bm25", **_OFF)),
    ("Dense", RetrievalConfig("dense", **_OFF)),
    ("Hybrid (RRF)", RetrievalConfig("hybrid", **_OFF)),
    ("+ drug resolver", RetrievalConfig("hybrid", **{**_OFF, "drug_filter": True})),
    (
        "+ section prior",
        RetrievalConfig("hybrid", **{**_OFF, "drug_filter": True, "section_prior": True}),
    ),
    (
        "+ query expansion",
        RetrievalConfig(
            "hybrid",
            **{**_OFF, "drug_filter": True, "section_prior": True, "query_expansion": True},
        ),
    ),
    (
        "+ cross-encoder rerank",
        RetrievalConfig(
            "hybrid", drug_filter=True, section_prior=True, query_expansion=True, rerank=True
        ),
    ),
]


def _supported(retriever: Retriever, cfg: RetrievalConfig) -> bool:
    has_dense = retriever.embedder is not None and retriever.index.embeddings is not None
    if cfg.mode in ("dense", "hybrid") and not has_dense:
        return False
    return not (cfg.rerank and retriever.reranker is None)


def evaluate_retrieval(
    retriever: Retriever, questions: list[EvalQuestion], cfg: RetrievalConfig, k: int = 10
) -> dict:
    rows = []
    for q in questions:
        start = time.perf_counter()
        res = retriever.retrieve(q.question, top_k=k, config=cfg)
        latency = (time.perf_counter() - start) * 1000
        rel = [q.is_relevant(r.chunk) for r in res.results]
        n_rel = sum(q.is_relevant(c) for c in retriever.index.chunks)
        rows.append(
            {
                "id": q.id,
                "style": q.style,
                "hit@1": hit_at_k(rel, 1),
                "hit@3": hit_at_k(rel, 3),
                "hit@5": hit_at_k(rel, 5),
                "mrr@10": reciprocal_rank(rel, 10),
                "ndcg@10": ndcg_at_k(rel, 10, n_rel),
                "drug@1": float(
                    bool(res.results)
                    and normalize(res.results[0].chunk.drug_key) in {normalize(d) for d in q.drugs}
                ),
                "latency_ms": latency,
                "first_relevant_rank": next((i + 1 for i, r in enumerate(rel) if r), None),
            }
        )
    metrics = {
        m: mean([r[m] for r in rows])
        for m in ("hit@1", "hit@3", "hit@5", "mrr@10", "ndcg@10", "drug@1")
    }
    metrics["latency_p50_ms"] = percentile([r["latency_ms"] for r in rows], 50)
    metrics["latency_p95_ms"] = percentile([r["latency_ms"] for r in rows], 95)
    by_style: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        by_style[r["style"]].append(r["hit@5"])
    metrics["hit@5_by_style"] = {s: mean(v) for s, v in sorted(by_style.items())}
    return {"metrics": metrics, "rows": rows}


def evaluate_abstention(rag: FarmaRAG, questions: list[EvalQuestion]) -> dict:
    """Retrieval-time scope guard (before any LLM call)."""
    rows = []
    for q in questions:
        if q.type == "not_in_label":
            continue  # only detectable after reading the passages (LLM stage)
        res = rag.retrieve(q.question)
        check = rag.scope_check(q.question, res)
        rows.append(
            {"id": q.id, "type": q.type, "abstained": check.abstain, "reason": check.reason}
        )
    answerable = [r for r in rows if r["type"] == "answerable"]
    negatives = [r for r in rows if r["type"] != "answerable"]
    return {
        "metrics": {
            "false_abstention_rate": mean([float(r["abstained"]) for r in answerable]),
            "correct_abstention_rate": mean([float(r["abstained"]) for r in negatives]),
            "n_answerable": len(answerable),
            "n_should_abstain": len(negatives),
        },
        "rows": rows,
    }


def evaluate_generation(rag: FarmaRAG, questions: list[EvalQuestion]) -> dict:
    # Two phases so that retrieval models and a local LLM never need RAM at the same time.
    retrievals = []
    for q in questions:
        start = time.perf_counter()
        retrievals.append((rag.retrieve(q.question), (time.perf_counter() - start) * 1000))
    rag.release_retrieval_models()

    rows = []
    for q, (retrieval, retrieval_ms) in zip(questions, retrievals, strict=True):
        start = time.perf_counter()
        ans = rag.answer(q.question, retrieval, retrieval_ms=retrieval_ms)
        latency = retrieval_ms + (time.perf_counter() - start) * 1000
        cited_chunks = [c.chunk_id for c in ans.citations]
        by_id = {c.id: c for c in rag.index.chunks}
        precise = [q.is_relevant(by_id[cid]) for cid in cited_chunks if cid in by_id]
        rows.append(
            {
                "id": q.id,
                "type": q.type,
                "abstained": ans.abstained,
                "n_citations": len(ans.citations),
                "citation_precision": mean([float(p) for p in precise]) if precise else None,
                "grounding": ans.grounding,
                "generator": ans.generator,
                "latency_ms": latency,
                "answer": ans.answer,
            }
        )
    answerable = [r for r in rows if r["type"] == "answerable"]
    answered = [r for r in answerable if not r["abstained"]]
    negatives = [r for r in rows if r["type"] != "answerable"]
    generators = sorted({r["generator"] for r in rows if r["generator"]})
    return {
        "metrics": {
            "generator": ", ".join(generators) or "-",
            "answer_rate": mean([float(not r["abstained"]) for r in answerable]),
            "cited_answer_rate": mean([float(r["n_citations"] > 0) for r in answered]),
            "citation_precision": mean(
                [r["citation_precision"] for r in answered if r["citation_precision"] is not None]
            ),
            "grounding": mean([r["grounding"] for r in answered if r["grounding"] is not None]),
            "abstention_on_unanswerable": mean([float(r["abstained"]) for r in negatives]),
            "latency_p50_ms": percentile([r["latency_ms"] for r in rows], 50),
            "latency_p95_ms": percentile([r["latency_ms"] for r in rows], 95),
            "n_questions": len(rows),
        },
        "rows": rows,
    }


# ----------------------------------------------------------------------------- report


def _pct(x: float) -> str:
    return f"{100 * x:.1f}"


def render_report(summary: dict) -> str:
    c = summary["corpus"]
    lines = [
        "# FarmaRAG evaluation report",
        "",
        f"- Corpus: **{c['n_drugs']} drugs**, **{c['n_chunks']} chunks** "
        "(AEMPS CIMA, fichas técnicas)",
        f"- Embedder: `{c['embedder']}` · Reranker: `{c['reranker']}`",
        f"- Questions: {summary['n_answerable']} answerable + {summary['n_negative']} that "
        f"should be refused ({summary['skipped_questions']} skipped)",
        "",
        "## Retrieval ablation (answerable questions, relevance = right drug + right section)",
        "",
        "| Configuration | Hit@1 | Hit@3 | Hit@5 | MRR@10 | nDCG@10 | Drug@1 | p50 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, res in summary["retrieval"].items():
        m = res["metrics"]
        lines.append(
            f"| {name} | {_pct(m['hit@1'])} | {_pct(m['hit@3'])} | {_pct(m['hit@5'])} | "
            f"{m['mrr@10']:.3f} | {m['ndcg@10']:.3f} | {_pct(m['drug@1'])} | "
            f"{m['latency_p50_ms']:.0f} |"
        )
    best_name = list(summary["retrieval"])[-1]
    styles = summary["retrieval"][best_name]["metrics"]["hit@5_by_style"]
    lines += [
        "",
        f"### Hit@5 by question style ({best_name})",
        "",
        "| " + " | ".join(styles) + " |",
        "|" + "---:|" * len(styles),
        "| " + " | ".join(_pct(v) for v in styles.values()) + " |",
        "",
        "## Scope guard (before calling the LLM)",
        "",
    ]
    a = summary["abstention"]["metrics"]
    lines += [
        "| Correct refusals (out of scope / unknown drug) | False refusals (answerable) |",
        "|---:|---:|",
        f"| {_pct(a['correct_abstention_rate'])} % (n={a['n_should_abstain']}) | "
        f"{_pct(a['false_abstention_rate'])} % (n={a['n_answerable']}) |",
    ]
    if summary.get("generation"):
        g = summary["generation"]["metrics"]
        lines += [
            "",
            f"## End-to-end answers (`{g['generator']}`, n={g['n_questions']})",
            "",
            "| Answer rate | Cited answers | Citation precision | Grounding "
            "| Refusal on unanswerable | p50 s | p95 s |",
            "|---:|---:|---:|---:|---:|---:|---:|",
            f"| {_pct(g['answer_rate'])} | {_pct(g['cited_answer_rate'])} | "
            f"{_pct(g['citation_precision'])} | {_pct(g['grounding'])} | "
            f"{_pct(g['abstention_on_unanswerable'])} | {g['latency_p50_ms'] / 1000:.1f} | "
            f"{g['latency_p95_ms'] / 1000:.1f} |",
        ]
    lines += ["", f"_Generated {summary['created_at']}_", ""]
    return "\n".join(lines)


def run_full_evaluation(
    settings: Settings,
    questions_path: Path,
    out_dir: Path,
    *,
    generation: bool = False,
    limit: int = 0,
    rag: FarmaRAG | None = None,
) -> dict:
    rag = rag or FarmaRAG.from_settings(settings)
    questions = load_questions(questions_path)
    known = {normalize(d) for d in rag.index.drug_keys}

    usable, skipped = [], 0
    for q in questions:
        if q.type == "answerable" and not all(normalize(d) in known for d in q.drugs):
            skipped += 1
            continue
        if q.type == "not_in_corpus" and any(normalize(d) in known for d in q.drugs):
            skipped += 1
            continue
        usable.append(q)
    answerable = [q for q in usable if q.type == "answerable"]

    retriever = rag.retriever
    retrieval = {}
    for name, cfg in ABLATIONS:
        cfg = cfg.with_(
            candidates=settings.candidates,
            rrf_k=settings.rrf_k,
            section_boost=settings.section_boost,
        )
        if _supported(retriever, cfg):
            retrieval[name] = evaluate_retrieval(retriever, answerable, cfg)

    summary: dict = {
        "created_at": time.strftime("%Y-%m-%d %H:%M"),
        "corpus": {
            "n_drugs": len(rag.index.drug_keys),
            "n_chunks": len(rag.index),
            "embedder": rag.index.embedder_name,
            "reranker": getattr(retriever.reranker, "name", None),
        },
        "n_answerable": len(answerable),
        "n_negative": len(usable) - len(answerable),
        "skipped_questions": skipped,
        "retrieval": retrieval,
        "abstention": evaluate_abstention(rag, usable),
    }
    if generation:
        subset = usable[:limit] if limit else usable
        summary["generation"] = evaluate_generation(rag, subset)

    out_dir.mkdir(parents=True, exist_ok=True)
    if "generation" in summary:
        # Answers quote label text: keep them in a separate (git-ignored) file for inspection.
        with (out_dir / "answers.jsonl").open("w", encoding="utf-8") as fh:
            for row in summary["generation"]["rows"]:
                fh.write(
                    json.dumps({"id": row["id"], "answer": row.pop("answer")}, ensure_ascii=False)
                    + "\n"
                )
    (out_dir / "results.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "report.md").write_text(render_report(summary), encoding="utf-8")
    return summary
