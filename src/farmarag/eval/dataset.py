"""Evaluation questions.

Relevance is defined at *section level*: a passage is relevant to a question when it belongs to
one of the gold drugs AND to one of the gold label sections (e.g. ibuprofeno · 4.2). This keeps
the labels robust to label updates and to the chunking strategy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from farmarag.models import Chunk
from farmarag.retrieval.query import section_matches
from farmarag.text import normalize

QuestionType = Literal["answerable", "not_in_label", "not_in_corpus", "out_of_scope"]


class EvalQuestion(BaseModel):
    id: str
    question: str
    type: QuestionType = "answerable"
    drugs: list[str] = Field(default_factory=list)
    sections: list[str] = Field(default_factory=list)
    style: str = "technical"  # technical | lay | brand | typo | multi_drug

    @property
    def should_abstain(self) -> bool:
        return self.type != "answerable"

    def is_relevant(self, chunk: Chunk) -> bool:
        if self.type != "answerable":
            return False
        drugs = {normalize(d) for d in self.drugs}
        return normalize(chunk.drug_key) in drugs and section_matches(chunk.section, self.sections)


def load_questions(path: Path) -> list[EvalQuestion]:
    with path.open(encoding="utf-8") as fh:
        return [EvalQuestion.model_validate_json(line) for line in fh if line.strip()]
