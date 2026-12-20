"""On-disk index: chunks + dense embeddings (+ BM25, rebuilt on load in milliseconds).

A plain NumPy matrix is deliberate: the corpus is a few thousand passages, so exact cosine
search is ~1 ms and avoids running a vector database. The interface would allow swapping in
FAISS/Qdrant for larger corpora.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from farmarag.ingest.pipeline import read_corpus, write_corpus
from farmarag.models import Chunk
from farmarag.retrieval.embeddings import Embedder
from farmarag.text import normalize, tokenize


class IndexMismatchError(RuntimeError):
    pass


@dataclass
class Index:
    chunks: list[Chunk]
    embeddings: np.ndarray | None = None
    embedder_name: str | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._tokens = [tokenize(c.embed_text) for c in self.chunks]
        self.bm25 = BM25Okapi(self._tokens, k1=1.2, b=0.75) if self.chunks else None
        self.drug_keys = sorted({c.drug_key for c in self.chunks})
        self._drug_of = np.array([normalize(c.drug_key) for c in self.chunks])

    def __len__(self) -> int:
        return len(self.chunks)

    # ------------------------------------------------------------------ build / persist
    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder | None, batch_size: int = 64) -> Index:
        start = time.perf_counter()
        embeddings = None
        if embedder is not None and chunks:
            parts = [
                embedder.embed_documents([c.embed_text for c in chunks[i : i + batch_size]])
                for i in range(0, len(chunks), batch_size)
            ]
            embeddings = np.vstack(parts).astype(np.float32)
        meta = {
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "n_chunks": len(chunks),
            "n_drugs": len({c.drug_key for c in chunks}),
            "embedder": embedder.name if embedder else None,
            "build_seconds": round(time.perf_counter() - start, 2),
        }
        return cls(chunks, embeddings, embedder.name if embedder else None, meta)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        write_corpus(self.chunks, directory / "chunks.jsonl")
        if self.embeddings is not None:
            np.save(directory / "embeddings.npy", self.embeddings)
        (directory / "meta.json").write_text(json.dumps(self.meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path, expected_embedder: str | None = None) -> Index:
        if not (directory / "chunks.jsonl").exists():
            raise FileNotFoundError(
                f"No index found in {directory}. Run `farmarag ingest` and `farmarag index` first."
            )
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        emb_path = directory / "embeddings.npy"
        embeddings = np.load(emb_path) if emb_path.exists() else None
        if expected_embedder and meta.get("embedder") and meta["embedder"] != expected_embedder:
            raise IndexMismatchError(
                f"Index was built with {meta['embedder']!r} but {expected_embedder!r} is "
                "configured. Rebuild it with `farmarag index`."
            )
        return cls(read_corpus(directory / "chunks.jsonl"), embeddings, meta.get("embedder"), meta)

    # ------------------------------------------------------------------ search primitives
    def drug_mask(self, drugs: list[str]) -> np.ndarray:
        if not drugs:
            return np.ones(len(self.chunks), dtype=bool)
        wanted = {normalize(d) for d in drugs}
        return np.isin(self._drug_of, list(wanted))

    def bm25_scores(self, query: str) -> np.ndarray:
        tokens = tokenize(query)
        if not tokens or self.bm25 is None:
            return np.zeros(len(self.chunks), dtype=np.float32)
        return np.asarray(self.bm25.get_scores(tokens), dtype=np.float32)

    def dense_scores(self, query_vec: np.ndarray) -> np.ndarray:
        if self.embeddings is None:
            raise RuntimeError("This index has no dense embeddings")
        return self.embeddings @ query_vec.astype(np.float32)

    def token_set(self, i: int) -> set[str]:
        return set(self._tokens[i])
