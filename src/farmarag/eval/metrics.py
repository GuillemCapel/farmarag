"""Information-retrieval metrics with binary relevance."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def hit_at_k(relevant: Sequence[bool], k: int) -> float:
    return float(any(relevant[:k]))


def reciprocal_rank(relevant: Sequence[bool], k: int = 10) -> float:
    for i, rel in enumerate(relevant[:k], start=1):
        if rel:
            return 1.0 / i
    return 0.0


def ndcg_at_k(relevant: Sequence[bool], k: int, n_relevant: int | None = None) -> float:
    gains = [1.0 / math.log2(i + 1) for i, rel in enumerate(relevant[:k], start=1) if rel]
    dcg = sum(gains)
    ideal_n = min(k, n_relevant if n_relevant is not None else sum(relevant))
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_n + 1))
    return dcg / idcg if idcg else 0.0


def percentile(values: Sequence[float], q: float) -> float:
    return float(np.percentile(values, q)) if len(values) else 0.0


def mean(values: Sequence[float]) -> float:
    return float(np.mean(values)) if len(values) else 0.0
