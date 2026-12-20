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
from farmarag.retrieval.query import DrugResolver, drug_classes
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
            query_expansion=s.query_expansion,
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
        t0 = time.perf_counter()
        retrieval = self.retrieve(question, top_k)
        return self.answer(
            question, retrieval, retrieval_ms=(time.perf_counter() - t0) * 1000, t0=t0
        )

    def answer(
        self,
        question: str,
        retrieval: RetrievalResult,
        *,
        retrieval_ms: float = 0.0,
        t0: float | None = None,
    ) -> Answer:
        """Guard, generate and verify, given an already computed retrieval."""
        timings: dict[str, float] = {"retrieval": retrieval_ms}
        t0 = t0 if t0 is not None else time.perf_counter()
        check = self.scope_check(question, retrieval)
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

        report = check_grounding(text, passages, aliases=retrieval.drug_aliases)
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

    def release_retrieval_models(self) -> None:
        """Free the embedding and reranking models (e.g. to leave RAM to a local LLM)."""
        import gc

        self.retriever.embedder = None
        self.retriever.reranker = None
        gc.collect()

    def scope_check(self, question: str, retrieval: RetrievalResult):
        s = self.settings
        return pre_generation_check(
            question,
            retrieval,
            self.resolver,
            min_confidence=s.min_confidence,
            min_rerank_confidence=s.min_rerank_confidence,
            no_drug_min_confidence=s.no_drug_min_confidence,
        )

    # ------------------------------------------------------------------ internals
    def _generate(
        self, question: str, retrieval: RetrievalResult, warnings: list[str]
    ) -> tuple[str, str]:
        passages = retrieval.results
        if self.llm is not None:
            try:
                prompt = build_user_prompt(question, passages, drug_notes(retrieval))
                raw = self.llm.generate(SYSTEM_PROMPT, prompt)
                return _clean_llm_output(raw), self.llm.name
            except LLMError as exc:
                if not self.settings.llm_fallback_to_extractive:
                    raise
                log.warning("LLM unavailable, falling back to extractive answer: %s", exc)
                warnings.append("El modelo de lenguaje no está disponible: respuesta extractiva.")
        # Drug names and section words say *where* to look, not *what* to answer.
        ignore = {t for d in retrieval.detected_drugs for t in tokenize(d)}
        return extractive_answer(question, passages, ignore=ignore), "extractive"


def drug_notes(retrieval: RetrievalResult) -> list[str]:
    """Facts the LLM needs to connect the question with the passages."""
    notes = [
        f"«{alias}» se refiere a {drug} (nombre comercial o variante)."
        for alias, drug in retrieval.drug_aliases.items()
    ]
    if len(retrieval.detected_drugs) >= 2:  # interactions are described by drug class
        notes += [
            f"{d} pertenece a: {', '.join(drug_classes(d))}."
            for d in retrieval.detected_drugs
            if drug_classes(d)
        ]
    return notes


def _clean_llm_output(text: str) -> str:
    text = text.strip()
    # Small models sometimes wrap the refusal token in punctuation or prose.
    if normalize(strip_citations(text)).strip(" .").startswith(normalize(NO_ANSWER)):
        return NO_ANSWER
    return text


def _round(timings: dict[str, float]) -> dict[str, float]:
    return {k: round(v, 1) for k, v in timings.items()}
