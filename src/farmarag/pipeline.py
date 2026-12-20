"""The RAG pipeline: retrieve -> guard -> generate -> verify citations."""

from __future__ import annotations

import logging
import time

from farmarag.config import Settings, get_settings
from farmarag.generation.citations import check_grounding, parse_citations, strip_citations
from farmarag.generation.extractive import extractive_answer
from farmarag.generation.llm import LLM, LLMError, build_llm
from farmarag.generation.prompts import NO_ANSWER, SYSTEM_PROMPT, build_user_prompt
from farmarag.guardrails import DISCLAIMER, MSG_NOT_FOUND, pre_generation_check
from farmarag.models import Answer, Citation, RetrievalResult
from farmarag.retrieval.embeddings import Embedder, build_embedder
from farmarag.retrieval.index import Index
from farmarag.retrieval.query import DrugResolver
from farmarag.retrieval.rerank import Reranker, build_reranker
from farmarag.retrieval.retriever import RetrievalConfig, Retriever
from farmarag.text import normalize, tokenize, truncate

log = logging.getLogger(__name__)


class FarmaRAG:
    def __init__(
        self,
        index: Index,
        *,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        llm: LLM | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.index = index
        self.llm = llm
        self.resolver = DrugResolver(index.drug_keys)
        self.retriever = Retriever(index, embedder, reranker, self.resolver)
        s = self.settings
        self.retrieval_config = RetrievalConfig(
            mode=s.retrieval_mode if embedder is not None else "bm25",
            drug_filter=s.drug_filter,
            section_prior=s.section_prior,
            lay_expansion=s.lay_expansion,
            rerank=reranker is not None,
            candidates=s.candidates,
            rrf_k=s.rrf_k,
            section_boost=s.section_boost,
        )

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> FarmaRAG:
        s = settings or get_settings()
        embedder = build_embedder(s.embedder)
        index = Index.load(s.index_dir, expected_embedder=embedder.name if embedder else None)
        return cls(
            index,
            embedder=embedder,
            reranker=build_reranker(s.reranker),
            llm=build_llm(s),
            settings=s,
        )

    # ------------------------------------------------------------------ public API
    def retrieve(self, question: str, top_k: int | None = None) -> RetrievalResult:
        return self.retriever.retrieve(
            question, top_k or self.settings.top_k, self.retrieval_config
        )

    def ask(self, question: str, top_k: int | None = None) -> Answer:
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        retrieval = self.retrieve(question, top_k)
        timings["retrieval"] = (time.perf_counter() - t0) * 1000

        check = pre_generation_check(
            question, retrieval, self.resolver, min_confidence=self.settings.min_confidence
        )
        warnings = list(check.warnings or [])
        if check.abstain:
            return Answer(
                question=question,
                answer=check.message or MSG_NOT_FOUND,
                abstained=True,
                abstain_reason=check.reason,
                warnings=warnings,
                detected_drugs=retrieval.detected_drugs,
                confidence=retrieval.confidence,
                timings_ms=_round(timings),
            )

        passages = retrieval.results
        t1 = time.perf_counter()
        text, generator = self._generate(question, retrieval, warnings)
        timings["generation"] = (time.perf_counter() - t1) * 1000

        if not text or NO_ANSWER in text:
            return Answer(
                question=question,
                answer=MSG_NOT_FOUND,
                abstained=True,
                abstain_reason="not_in_context",
                warnings=warnings,
                generator=generator,
                detected_drugs=retrieval.detected_drugs,
                confidence=retrieval.confidence,
                timings_ms=_round(timings),
            )

        report = check_grounding(text, passages)
        if report.invalid:
            warnings.append(f"Citas inválidas eliminadas: {report.invalid}")
            for n in report.invalid:
                text = text.replace(f"[{n}]", "")
        if report.unsupported:
            warnings.append(
                "Algunas frases no están respaldadas literalmente por las fuentes citadas; "
                "revísalas en la ficha técnica."
            )
        warnings.append(DISCLAIMER)

        cited = report.cited or parse_citations(text)
        citations = [
            Citation(
                index=n,
                chunk_id=passages[n - 1].chunk.id,
                drug_name=passages[n - 1].chunk.drug_name,
                section=passages[n - 1].chunk.section,
                section_title=passages[n - 1].chunk.section_title,
                url=passages[n - 1].chunk.url,
                snippet=truncate(passages[n - 1].chunk.text, 400),
            )
            for n in cited
        ]
        timings["total"] = (time.perf_counter() - t0) * 1000
        return Answer(
            question=question,
            answer=text.strip(),
            citations=citations,
            grounding=report.score,
            unsupported_sentences=report.unsupported,
            warnings=warnings,
            generator=generator,
            detected_drugs=retrieval.detected_drugs,
            confidence=retrieval.confidence,
            timings_ms=_round(timings),
        )

    # ------------------------------------------------------------------ internals
    def _generate(
        self, question: str, retrieval: RetrievalResult, warnings: list[str]
    ) -> tuple[str, str]:
        passages = retrieval.results
        if self.llm is not None:
            try:
                raw = self.llm.generate(SYSTEM_PROMPT, build_user_prompt(question, passages))
                return _clean_llm_output(raw), self.llm.name
            except LLMError as exc:
                if not self.settings.llm_fallback_to_extractive:
                    raise
                log.warning("LLM unavailable, falling back to extractive answer: %s", exc)
                warnings.append("El modelo de lenguaje no está disponible: respuesta extractiva.")
        # Drug names and section words say *where* to look, not *what* to answer.
        ignore = {t for d in retrieval.detected_drugs for t in tokenize(d)}
        return extractive_answer(question, passages, ignore=ignore), "extractive"


def _clean_llm_output(text: str) -> str:
    text = text.strip()
    # Small models sometimes wrap the refusal token in punctuation or prose.
    if normalize(strip_citations(text)).strip(" .") == normalize(NO_ANSWER):
        return NO_ANSWER
    return text


def _round(timings: dict[str, float]) -> dict[str, float]:
    return {k: round(v, 1) for k, v in timings.items()}
