"""Core data models shared across ingestion, retrieval, generation and the API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """A retrievable passage of a drug label, always tied to one section."""

    id: str
    nregistro: str
    drug_name: str
    drug_key: str = Field(description="Normalised main active ingredient, e.g. 'ibuprofeno'")
    active_ingredients: list[str] = Field(default_factory=list)
    doc_type: str = "ficha_tecnica"
    section: str
    section_title: str
    text: str
    url: str = ""

    @property
    def header(self) -> str:
        return f"{self.drug_key.capitalize()} — {self.section} {self.section_title}"

    @property
    def embed_text(self) -> str:
        """Text used for indexing: a contextual header plus the passage."""
        return f"{self.header}\n{self.text}"


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float
    rank: int
    scores: dict[str, float] = Field(default_factory=dict)


class RetrievalResult(BaseModel):
    query: str
    results: list[RetrievedChunk]
    detected_drugs: list[str] = Field(default_factory=list)
    # How each drug was written when it differs from the active ingredient ("orfidal" -> lorazepam)
    drug_aliases: dict[str, str] = Field(default_factory=dict)
    predicted_sections: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    confidence_source: str = "lexical"  # "reranker" (probability) or "lexical" (coverage)


class Citation(BaseModel):
    index: int
    chunk_id: str
    drug_name: str
    section: str
    section_title: str
    url: str
    snippet: str


class Answer(BaseModel):
    question: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    abstained: bool = False
    abstain_reason: str | None = None
    grounding: float | None = Field(
        default=None, description="Share of answer sentences supported by the cited passages"
    )
    unsupported_sentences: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    generator: str = ""
    detected_drugs: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    timings_ms: dict[str, float] = Field(default_factory=dict)
