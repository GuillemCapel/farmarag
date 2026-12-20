"""Citation parsing and a lexical grounding check.

Every answer sentence must cite at least one passage, and the cited passage must contain most of
the sentence's content words (after stemming). This is a cheap, transparent faithfulness signal:
sentences that fail are reported back to the user and counted in the evaluation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from farmarag.models import RetrievedChunk
from farmarag.text import normalize, split_sentences, tokenize

_CITATION_RE = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")
_NUM_RE = re.compile(r"\d+(?:[.,]\d+)?")


def parse_citations(text: str) -> list[int]:
    """All cited passage numbers, in order of first appearance."""
    seen: list[int] = []
    for group in _CITATION_RE.findall(text):
        for num in re.split(r"[,;]", group):
            n = int(num.strip())
            if n not in seen:
                seen.append(n)
    return seen


def strip_citations(text: str) -> str:
    return re.sub(r"\s+([.,;:])", r"\1", _CITATION_RE.sub("", text)).strip()


@dataclass
class GroundingReport:
    cited: list[int]
    invalid: list[int]
    supported: list[str] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)

    @property
    def score(self) -> float | None:
        total = len(self.supported) + len(self.unsupported)
        return len(self.supported) / total if total else None


def check_grounding(
    answer: str,
    passages: list[RetrievedChunk],
    *,
    min_support: float = 0.6,
    aliases: dict[str, str] | None = None,
) -> GroundingReport:
    """Check each sentence against the passages it cites.

    A sentence is *supported* when at least ``min_support`` of its content tokens appear in
    one of its cited passages AND every number it states appears in that passage.
    ``aliases`` maps brand names used in the answer to the active ingredient that the label
    text uses ("orfidal" -> "lorazepam"), so that a brand name never counts as unsupported.
    """
    cited = parse_citations(answer)
    invalid = [n for n in cited if not 1 <= n <= len(passages)]
    report = GroundingReport(cited=[n for n in cited if n not in invalid], invalid=invalid)

    for sentence in split_sentences(answer):
        refs = [n for n in parse_citations(sentence) if 1 <= n <= len(passages)]
        plain = strip_citations(sentence)
        comparable = normalize(plain)
        for alias, drug in (aliases or {}).items():
            comparable = comparable.replace(alias, normalize(drug))
        tokens = set(tokenize(comparable))
        if len(tokens) < 3:  # connectors such as "En resumen:" carry no claim
            continue
        numbers = set(_NUM_RE.findall(plain))
        ok = False
        for n in refs:
            passage = passages[n - 1].chunk
            passage_tokens = set(tokenize(passage.embed_text))
            overlap = len(tokens & passage_tokens) / len(tokens)
            numbers_ok = all(num in passage.embed_text for num in numbers)
            if overlap >= min_support and numbers_ok:
                ok = True
                break
        (report.supported if ok else report.unsupported).append(plain)
    return report
