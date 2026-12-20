"""Hybrid retriever: BM25 + dense -> RRF -> section prior -> cross-encoder rerank."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from farmarag.models import RetrievalResult, RetrievedChunk
from farmarag.retrieval.embeddings import Embedder
from farmarag.retrieval.fusion import reciprocal_rank_fusion
from farmarag.retrieval.index import Index
from farmarag.retrieval.query import (
    DrugResolver,
    drug_classes,
    expand_query,
    predict_sections,
    section_matches,
)
from farmarag.retrieval.rerank import Reranker, sigmoid
from farmarag.text import normalize, tokenize


@dataclass(frozen=True)
class RetrievalConfig:
    mode: Literal["bm25", "dense", "hybrid"] = "hybrid"
    drug_filter: bool = True
    section_prior: bool = True
    query_expansion: bool = True
    rerank: bool = True
    candidates: int = 10
    rrf_k: int = 60
    section_boost: float = 0.5

    def with_(self, **kwargs) -> RetrievalConfig:
        return replace(self, **kwargs)


def lexical_coverage(query: str, doc_tokens: set[str]) -> float:
    """Share of the query's content tokens that appear in a passage."""
    q = set(tokenize(query))
    return len(q & doc_tokens) / len(q) if q else 0.0


def canonicalize(query: str, mentions, *, with_classes: bool = False) -> str:
    """Replace brand names / typos by the canonical drug name ("Seguril" -> "furosemida").

    With ``with_classes`` the pharmacological classes are added in brackets, because labels
    describe interactions by class: "metamizol (pirazolonas) ... acenocumarol (anticoagulantes
    orales)"."""
    text = normalize(query)
    for m in mentions:
        name = normalize(m.drug_key)
        classes = drug_classes(m.drug_key) if with_classes else []
        text = text.replace(m.surface, f"{name} ({', '.join(classes)})" if classes else name)
    return text


class Retriever:
    def __init__(
        self,
        index: Index,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        resolver: DrugResolver | None = None,
    ) -> None:
        self.index = index
        self.embedder = embedder
        self.reranker = reranker
        self.resolver = resolver or DrugResolver(index.drug_keys)

    def _ranking(self, scores: np.ndarray, mask: np.ndarray, depth: int) -> list[int]:
        masked = np.where(mask, scores, -np.inf)
        depth = min(depth, int(mask.sum()))
        if depth <= 0:
            return []
        top = np.argpartition(-masked, depth - 1)[:depth]
        top = top[np.argsort(-masked[top], kind="stable")]
        return [int(i) for i in top if np.isfinite(masked[i])]

    def retrieve(
        self, query: str, top_k: int = 5, config: RetrievalConfig | None = None
    ) -> RetrievalResult:
        cfg = config or RetrievalConfig()
        mentions = self.resolver.mentions(query)
        drugs = [m.drug_key for m in mentions]
        # Models never saw brand names or typos: "Nolotil" -> "metamizol" for every retriever.
        interaction = len(drugs) >= 2
        # (part of the "drug resolver" component, so the ablation baselines see the raw text)
        canonical = (
            canonicalize(query, mentions, with_classes=interaction and cfg.query_expansion)
            if mentions and cfg.drug_filter
            else query
        )
        sections = predict_sections(query)
        if len(drugs) >= 2 and "4.5" not in sections:
            sections.append("4.5")  # two drugs in one question = an interaction question
        mask = self.index.drug_mask(drugs if cfg.drug_filter else [])
        depth = max(cfg.candidates * 5, 100)

        rankings: list[list[int]] = []
        raw: dict[str, np.ndarray] = {}
        if cfg.mode in ("bm25", "hybrid"):
            lexical_query = expand_query(canonical) if cfg.query_expansion else canonical
            raw["bm25"] = self.index.bm25_scores(lexical_query)
            rankings.append(self._ranking(raw["bm25"], mask, depth))
        if cfg.mode in ("dense", "hybrid"):
            if self.embedder is None or self.index.embeddings is None:
                if cfg.mode == "dense":
                    raise RuntimeError("Dense retrieval requested but no embedder/embeddings")
            else:
                raw["dense"] = self.index.dense_scores(self.embedder.embed_query(canonical))
                rankings.append(self._ranking(raw["dense"], mask, depth))

        fused = reciprocal_rank_fusion(rankings, k=cfg.rrf_k)
        if cfg.section_prior and sections:
            for i in fused:
                if section_matches(self.index.chunks[i].section, sections):
                    fused[i] *= 1.0 + cfg.section_boost

        ordered = sorted(fused, key=fused.__getitem__, reverse=True)
        pool = ordered[: max(cfg.candidates, top_k)] if cfg.rerank and self.reranker else ordered
        final: dict[int, float] = {i: fused[i] for i in pool}
        probs: dict[int, float] = {}

        if cfg.rerank and self.reranker and pool:
            texts = [self.index.chunks[i].embed_text for i in pool]
            p = sigmoid(self.reranker.score(canonical, texts))
            for i, prob in zip(pool, p, strict=True):
                probs[i] = float(prob)
                boost = (
                    1.0 + cfg.section_boost * 0.5
                    if cfg.section_prior
                    and sections
                    and section_matches(self.index.chunks[i].section, sections)
                    else 1.0
                )
                final[i] = float(prob) * boost
            pool = sorted(pool, key=final.__getitem__, reverse=True)

        results = []
        for rank, i in enumerate(pool[:top_k], start=1):
            per = {name: float(arr[i]) for name, arr in raw.items()}
            if i in probs:
                per["rerank"] = probs[i]
            results.append(
                RetrievedChunk(chunk=self.index.chunks[i], score=final[i], rank=rank, scores=per)
            )

        if not results:
            confidence = 0.0
        elif probs:
            confidence = probs[pool[0]]
        else:
            confidence = lexical_coverage(canonical, self.index.token_set(pool[0]))

        return RetrievalResult(
            query=query,
            results=results,
            detected_drugs=drugs,
            drug_aliases={
                m.surface: m.drug_key for m in mentions if m.surface != normalize(m.drug_key)
            },
            predicted_sections=sections,
            confidence=round(float(confidence), 4),
            confidence_source="reranker" if probs else "lexical",
        )
