from __future__ import annotations

import json
from pathlib import Path

import pytest

from farmarag.config import Settings
from farmarag.ingest.chunking import chunk_sections
from farmarag.ingest.pipeline import sections_from_cima
from farmarag.models import Chunk
from farmarag.pipeline import FarmaRAG
from farmarag.retrieval.embeddings import HashingEmbedder
from farmarag.retrieval.index import Index

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def labels() -> dict:
    return json.loads((FIXTURES / "fictional_labels.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def chunks(labels) -> list[Chunk]:
    out: list[Chunk] = []
    for p in labels["products"]:
        out += chunk_sections(
            sections_from_cima(p["sections"]),
            nregistro=p["nregistro"],
            drug_name=p["nombre"],
            drug_key=p["drug_key"],
            active_ingredients=[a["nombre"].lower() for a in p["principiosActivos"]],
            url_template="https://example.org/{nregistro}/{section}",
            max_chars=300,
            overlap_chars=60,
        )
    return out


@pytest.fixture(scope="session")
def embedder() -> HashingEmbedder:
    return HashingEmbedder(dim=1024)


@pytest.fixture(scope="session")
def index(chunks, embedder) -> Index:
    return Index.build(chunks, embedder)


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        embedder="hashing:1024",
        reranker="none",
        llm_provider="extractive",
        index_dir=tmp_path / "index",
        min_confidence=0.2,
    )


@pytest.fixture
def rag(index, embedder, settings) -> FarmaRAG:
    return FarmaRAG(index, embedder=embedder, reranker=None, llm=None, settings=settings)
