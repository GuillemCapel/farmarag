"""Dense text embedders.

* ``HashingEmbedder``: deterministic character n-gram feature hashing. Zero downloads, used in
  CI and as a baseline in the ablation study.
* ``FastEmbedEmbedder``: ONNX sentence-embedding models through ``fastembed`` (no PyTorch),
  fast enough on a laptop CPU.
"""

from __future__ import annotations

import math
import zlib
from collections import Counter
from collections.abc import Sequence
from typing import Protocol

import numpy as np

from farmarag.text import normalize, tokenize


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class HashingEmbedder:
    """Signed feature hashing of character n-grams (within words) + stemmed word unigrams."""

    def __init__(self, dim: int = 2048, ngram_range: tuple[int, int] = (3, 5)) -> None:
        self.dim = dim
        self.ngram_range = ngram_range
        self.name = f"hashing-{dim}"

    def _features(self, text: str) -> Counter[str]:
        feats: Counter[str] = Counter()
        lo, hi = self.ngram_range
        for word in normalize(text).split():
            padded = f" {word} "
            for n in range(lo, hi + 1):
                for i in range(max(len(padded) - n + 1, 0)):
                    feats[padded[i : i + n]] += 1
        for tok in tokenize(text):
            feats[f"w:{tok}"] += 2
        return feats

    def _embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for feat, count in self._features(text).items():
            h = zlib.crc32(feat.encode("utf-8"))
            sign = 1.0 if (h >> 31) & 1 else -1.0
            vec[h % self.dim] += sign * (1.0 + math.log(count))
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm else vec

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._embed(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed(text)


class FastEmbedEmbedder:
    def __init__(self, model_name: str, *, batch_size: int = 32, cache_dir: str | None = None):
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "fastembed is not installed. Run `pip install farmarag[models]` "
                "or set FARMARAG_EMBEDDER=hashing."
            ) from exc
        self.model_name = model_name
        self.name = f"fastembed:{model_name}"
        self.batch_size = batch_size
        self._model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)
        self._e5 = "e5" in model_name.lower()

    def _run(self, texts: Sequence[str]) -> np.ndarray:
        vectors = list(self._model.embed(list(texts), batch_size=self.batch_size))
        return _l2_normalize(np.asarray(vectors, dtype=np.float32))

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        prefix = "passage: " if self._e5 else ""
        return self._run([prefix + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        prefix = "query: " if self._e5 else ""
        return self._run([prefix + text])[0]


def build_embedder(spec: str | None) -> Embedder | None:
    """``hashing``, ``hashing:<dim>``, ``fastembed:<model>`` or ``none``."""
    if not spec or spec.lower() == "none":
        return None
    kind, _, arg = spec.partition(":")
    kind = kind.lower()
    if kind == "hashing":
        return HashingEmbedder(dim=int(arg) if arg else 2048)
    if kind == "fastembed":
        if not arg:
            raise ValueError("Use fastembed:<model_name>")
        return FastEmbedEmbedder(arg)
    raise ValueError(f"Unknown embedder spec: {spec!r}")
