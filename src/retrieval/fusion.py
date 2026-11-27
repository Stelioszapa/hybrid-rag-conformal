"""Rank / score fusion for hybrid retrieval.

Reciprocal Rank Fusion (Cormack et al., 2009):

    RRF(d) = sum_i  w_i / (k + rank_i(d)),   rank_i(d) in {1, 2, ...}

Weighted linear fusion:

    S(d) = sum_i  w_i * norm(score_i(d)),     norm = min-max (default) or z-score,
    documents absent from a list contribute 0 for that list.
"""
from __future__ import annotations

from typing import Dict, Hashable, List, Optional, Sequence, Tuple

import numpy as np


def rrf_scores(rankings: Sequence[Sequence[Hashable]], k: int = 60,
               weights: Optional[Sequence[float]] = None) -> Dict[Hashable, float]:
    weights = list(weights) if weights is not None else [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("weights and rankings must have the same length")
    scores: Dict[Hashable, float] = {}
    for w, ranking in zip(weights, rankings):
        seen = set()
        for rank, item in enumerate(ranking, start=1):
            if item in seen:  # a list contributes at most once per item
                continue
            seen.add(item)
            scores[item] = scores.get(item, 0.0) + w / (k + rank)
    return scores


def rrf(rankings: Sequence[Sequence[Hashable]], k: int = 60, weights: Optional[Sequence[float]] = None,
        top: Optional[int] = None) -> List[Tuple[Hashable, float]]:
    s = rrf_scores(rankings, k, weights)
    out = sorted(s.items(), key=lambda kv: (-kv[1], str(kv[0])))
    return out[:top] if top else out


def normalise(scores: Sequence[float], method: str = "minmax") -> np.ndarray:
    x = np.asarray(scores, dtype=float)
    if x.size == 0:
        return x
    if method == "minmax":
        lo, hi = x.min(), x.max()
        return np.zeros_like(x) if hi - lo < 1e-12 else (x - lo) / (hi - lo)
    if method == "zscore":
        sd = x.std()
        return np.zeros_like(x) if sd < 1e-12 else (x - x.mean()) / sd
    raise ValueError(method)


def linear_fusion(score_lists: Sequence[Dict[Hashable, float]], weights: Sequence[float],
                  norm: str = "minmax", top: Optional[int] = None) -> List[Tuple[Hashable, float]]:
    fused: Dict[Hashable, float] = {}
    for w, sl in zip(weights, score_lists):
        if not sl:
            continue
        keys = list(sl)
        vals = normalise([sl[k] for k in keys], norm)
        for key, v in zip(keys, vals):
            fused[key] = fused.get(key, 0.0) + w * float(v)
    out = sorted(fused.items(), key=lambda kv: (-kv[1], str(kv[0])))
    return out[:top] if top else out
