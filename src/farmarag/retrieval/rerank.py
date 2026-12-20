"""Cross-encoder reranking (optional, ONNX through fastembed)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np


class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: Sequence[str]) -> np.ndarray:
        """Return one relevance logit per text."""
        ...


class FastEmbedReranker:
    def __init__(self, model_name: str, *, batch_size: int = 16, cache_dir: str | None = None):
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "fastembed is not installed. Run `pip install farmarag[models]` "
                "or set FARMARAG_RERANKER=none."
            ) from exc
        self.name = f"fastembed:{model_name}"
        self.batch_size = batch_size
        self._model = TextCrossEncoder(model_name=model_name, cache_dir=cache_dir)

    def score(self, query: str, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros(0, dtype=np.float32)
        return np.asarray(
            list(self._model.rerank(query, list(texts), batch_size=self.batch_size)),
            dtype=np.float32,
        )


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def build_reranker(spec: str | None) -> Reranker | None:
    if not spec or spec.lower() == "none":
        return None
    kind, _, arg = spec.partition(":")
    if kind.lower() == "fastembed" and arg:
        return FastEmbedReranker(arg)
    raise ValueError(f"Unknown reranker spec: {spec!r}")
