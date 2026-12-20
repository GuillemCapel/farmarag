"""Prompt templates (Spanish, since sources and users are Spanish)."""

from __future__ import annotations

from farmarag.models import RetrievedChunk

NO_ANSWER = "NO_CONSTA"

SYSTEM_PROMPT = f"""Eres FarmaRAG, un asistente que responde preguntas sobre medicamentos usando \
EXCLUSIVAMENTE los fragmentos de fichas técnicas oficiales (AEMPS) que se te proporcionan.

Reglas:
1. Responde en español, de forma clara y breve (máximo 6 frases).
2. Usa solo la información de los fragmentos. No añadas conocimientos propios.
3. Cada frase con información debe terminar con la cita de su fragmento, p. ej. [1] o [2][3].
4. Si los fragmentos no contienen la respuesta, responde exactamente: {NO_ANSWER}
5. No des recomendaciones personalizadas ni diagnósticos: cíñete a lo que dice la ficha.
6. Conserva las cifras (dosis, frecuencias, porcentajes) tal y como aparecen en el fragmento."""


def format_context(passages: list[RetrievedChunk], max_chars_per_passage: int = 1500) -> str:
    blocks = []
    for i, rc in enumerate(passages, start=1):
        c = rc.chunk
        text = c.text if len(c.text) <= max_chars_per_passage else c.text[:max_chars_per_passage]
        blocks.append(f"[{i}] {c.drug_name} — sección {c.section} {c.section_title}\n{text}")
    return "\n\n".join(blocks)


def build_user_prompt(question: str, passages: list[RetrievedChunk]) -> str:
    return (
        f"Fragmentos de fichas técnicas:\n\n{format_context(passages)}\n\n"
        f"Pregunta: {question}\n\n"
        "Respuesta (con citas [n]):"
    )
