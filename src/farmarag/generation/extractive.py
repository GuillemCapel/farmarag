"""LLM-free answering: pick the most relevant sentences from the retrieved passages.

Used when no LLM is configured, as an automatic fallback when the LLM is unreachable, and as a
deterministic baseline in CI. Every sentence is copied verbatim, so grounding is guaranteed.
"""

from __future__ import annotations

from farmarag.models import RetrievedChunk
from farmarag.text import split_sentences, tokenize

INTRO = "Según la ficha técnica:"


def extractive_answer(
    question: str,
    passages: list[RetrievedChunk],
    *,
    max_sentences: int = 3,
    ignore: set[str] = frozenset(),
) -> str:
    q_tokens = set(tokenize(question)) - ignore
    candidates: list[tuple[float, int, int, str]] = []
    for p_idx, rc in enumerate(passages, start=1):
        for s_idx, sentence in enumerate(split_sentences(rc.chunk.text)):
            tokens = set(tokenize(sentence))
            if len(tokens) < 4:
                continue
            overlap = len(q_tokens & tokens) / (len(q_tokens) or 1)
            # prefer higher-ranked passages and earlier sentences in the section
            score = overlap + 0.15 / p_idx + 0.05 / (s_idx + 1)
            candidates.append((score, p_idx, s_idx, sentence))

    if not candidates:
        return ""
    best = sorted(candidates, key=lambda c: c[0], reverse=True)[:max_sentences]
    best.sort(key=lambda c: (c[1], c[2]))  # keep reading order
    body = "\n".join(f"{s.rstrip()} [{p}]" for _, p, _, s in best)
    return f"{INTRO}\n{body}"
