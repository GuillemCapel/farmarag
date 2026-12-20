"""Prompt templates (Spanish, since sources and users are Spanish)."""

from __future__ import annotations

from farmarag.models import RetrievedChunk

NO_ANSWER = "NO_CONSTA"

SYSTEM_PROMPT = f"""Eres FarmaRAG, un asistente que responde preguntas sobre medicamentos a partir \
de fragmentos numerados de fichas técnicas oficiales de la AEMPS.

Instrucciones:
- Responde en español, en 2 a 5 frases, basándote en los fragmentos.
- Al final de cada frase, indica entre corchetes el número del fragmento que la respalda: [1].
- Copia las cifras (dosis, frecuencias) exactamente como aparecen.
- No añadas información que no esté en los fragmentos ni des consejos personalizados.
- Solo si ningún fragmento trata el tema de la pregunta, escribe: {NO_ANSWER}

Ejemplo de respuesta:
La dosis recomendada en adultos es de 1 comprimido cada 8 horas [1]. No se deben superar los 3 \
comprimidos al día [1]. En insuficiencia renal hay que reducir la dosis [2]."""


def format_context(passages: list[RetrievedChunk], max_chars_per_passage: int = 1500) -> str:
    blocks = []
    for i, rc in enumerate(passages, start=1):
        c = rc.chunk
        text = c.text if len(c.text) <= max_chars_per_passage else c.text[:max_chars_per_passage]
        blocks.append(f"[{i}] {c.drug_name} — sección {c.section} {c.section_title}\n{text}")
    return "\n\n".join(blocks)


def build_user_prompt(
    question: str, passages: list[RetrievedChunk], drug_notes: list[str] | None = None
) -> str:
    notes = ""
    if drug_notes:
        notes = "Notas sobre la pregunta:\n" + "\n".join(f"- {n}" for n in drug_notes) + "\n\n"
    return (
        f"Fragmentos de fichas técnicas:\n\n{format_context(passages)}\n\n"
        f"{notes}Pregunta: {question}\n\n"
        "Respuesta (con citas [n]):"
    )
