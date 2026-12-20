"""Section-aware chunking.

Drug labels (SmPC / "ficha técnica") have a fixed, regulated structure (4.2 dosing, 4.3
contraindications, 4.8 adverse reactions...). Chunks never cross a section boundary, so every
retrieved passage can be cited with its exact section, and each chunk carries a contextual
header (drug + section) that is prepended at indexing time.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from farmarag.models import Chunk
from farmarag.text import split_sentences


@dataclass(frozen=True)
class Section:
    number: str
    title: str
    text: str
    order: int = 0


def _split_long_paragraph(paragraph: str, max_chars: int) -> list[str]:
    if len(paragraph) <= max_chars:
        return [paragraph]
    pieces: list[str] = []
    current = ""
    for sentence in split_sentences(paragraph):
        while len(sentence) > max_chars:  # pathological sentence: hard split on spaces
            cut = sentence[:max_chars].rsplit(" ", 1)[0] or sentence[:max_chars]
            if current:
                pieces.append(current)
                current = ""
            pieces.append(cut)
            sentence = sentence[len(cut) :].strip()
        if current and len(current) + 1 + len(sentence) > max_chars:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def chunk_text(text: str, max_chars: int = 1200, overlap_chars: int = 200) -> list[str]:
    """Greedy paragraph packing with paragraph-level overlap."""
    paragraphs: list[str] = []
    for para in (p.strip() for p in text.split("\n")):
        if para:
            paragraphs.extend(_split_long_paragraph(para, max_chars))

    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for para in paragraphs:
        if current and size + len(para) + 1 > max_chars:
            chunks.append("\n".join(current))
            # carry over trailing paragraphs as overlap
            overlap: list[str] = []
            carried = 0
            for prev in reversed(current):
                if carried + len(prev) > overlap_chars:
                    break
                overlap.insert(0, prev)
                carried += len(prev) + 1
            current, size = overlap, carried
        current.append(para)
        size += len(para) + 1
    if current:
        chunk = "\n".join(current)
        if not chunks or chunk not in chunks[-1]:
            chunks.append(chunk)
    return chunks


def chunk_sections(
    sections: Iterable[Section],
    *,
    nregistro: str,
    drug_name: str,
    drug_key: str,
    active_ingredients: list[str],
    doc_type: str = "ficha_tecnica",
    url_template: str = "",
    max_chars: int = 1200,
    overlap_chars: int = 200,
) -> list[Chunk]:
    out: list[Chunk] = []
    for section in sections:
        if not section.text.strip():
            continue
        for i, piece in enumerate(chunk_text(section.text, max_chars, overlap_chars)):
            out.append(
                Chunk(
                    id=f"{nregistro}:{section.number}:{i}",
                    nregistro=nregistro,
                    drug_name=drug_name,
                    drug_key=drug_key,
                    active_ingredients=active_ingredients,
                    doc_type=doc_type,
                    section=section.number,
                    section_title=section.title,
                    text=piece,
                    url=url_template.format(nregistro=nregistro, section=section.number),
                )
            )
    return out
