"""Safety and scope rules applied around retrieval and generation."""

from __future__ import annotations

from dataclasses import dataclass

from farmarag.models import RetrievalResult
from farmarag.retrieval.query import DrugResolver, is_possible_emergency, unknown_drug_mentions

DISCLAIMER = (
    "Información extraída de fichas técnicas de la AEMPS (CIMA). No sustituye la consulta con un "
    "médico o farmacéutico."
)
EMERGENCY_WARNING = (
    "Si alguien ha tomado una dosis excesiva o se encuentra mal, llama al 112 o al Servicio de "
    "Información Toxicológica (91 562 04 20)."
)
MSG_OUT_OF_SCOPE = (
    "Solo puedo responder preguntas sobre los medicamentos incluidos en el índice, a partir de "
    "su ficha técnica. Prueba a mencionar el medicamento por su nombre."
)
MSG_UNKNOWN_DRUG = "No tengo la ficha técnica de {drugs} en el índice, así que no puedo responder."
MSG_NOT_FOUND = "No he encontrado esa información en las fichas técnicas disponibles."


@dataclass
class PreCheck:
    abstain: bool = False
    reason: str | None = None
    message: str | None = None
    warnings: list[str] | None = None


def pre_generation_check(
    question: str,
    retrieval: RetrievalResult,
    resolver: DrugResolver,
    *,
    min_confidence: float,
    min_rerank_confidence: float | None = None,
    no_drug_min_confidence: float = 0.5,
) -> PreCheck:
    warnings = [EMERGENCY_WARNING] if is_possible_emergency(question) else []

    unknown = unknown_drug_mentions(question, resolver)
    if unknown and not retrieval.detected_drugs:
        return PreCheck(
            True, "unknown_drug", MSG_UNKNOWN_DRUG.format(drugs=", ".join(unknown)), warnings
        )

    if not retrieval.results:
        return PreCheck(True, "no_results", MSG_NOT_FOUND, warnings)

    # No known drug and no clinical intent (dose, side effects, pregnancy...): not our job.
    if not retrieval.detected_drugs and not retrieval.predicted_sections:
        return PreCheck(True, "out_of_scope", MSG_OUT_OF_SCOPE, warnings)

    # Without a recognised drug we need much stronger evidence that the question is in scope.
    if not retrieval.detected_drugs:
        threshold = no_drug_min_confidence
    elif retrieval.confidence_source == "reranker" and min_rerank_confidence is not None:
        threshold = min_rerank_confidence
    else:
        threshold = min_confidence
    if retrieval.confidence < threshold:
        reason = "low_confidence" if retrieval.detected_drugs else "out_of_scope"
        message = MSG_NOT_FOUND if retrieval.detected_drugs else MSG_OUT_OF_SCOPE
        return PreCheck(True, reason, message, warnings)

    return PreCheck(False, None, None, warnings)
