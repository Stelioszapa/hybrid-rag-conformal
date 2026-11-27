"""Composite non-conformity (uncertainty) score.

For a query x with reranked context passages c_1..c_5, generated answer a and NLI verifier:

    f_rel  = 1 - sigmoid(r_1)                  r_1 = top-1 cross-encoder logit
    f_marg = 1 - sigmoid(r_1 - r_2)            reranker margin between best and 2nd passage
    f_ent  = 1 - exp(-H_bar)                   H_bar = mean token entropy of the generator (nats)
    f_nli  = 1 - max_j P_entail(c_j => a)      NLI verifier
    f_sc   = 1 - SC                            self-consistency (optional)

    s(x) = sum_i w_i f_i ,   w_i >= 0 ,  sum_i w_i = 1   =>   s(x) in [0, 1]

Large s means *less* trustworthy. Weights are fit on the VALIDATION split only (non-negative
logistic regression predicting "ungrounded answer"); they are never touched by calibration/test.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.optimize import minimize

from ..utils import sigmoid

FEATURE_NAMES = ["rerank_relevance", "rerank_margin", "token_entropy", "nli_non_entailment", "self_inconsistency"]


def feature_vector(r1: float, r2: Optional[float], entropy: float, p_entail: float,
                   consistency: Optional[float] = None) -> List[float]:
    """Map raw uncertainty signals to [0, 1]^5 (larger = more uncertain)."""
    r2 = r1 if r2 is None else r2
    return [
        float(1.0 - sigmoid(r1)),
        float(1.0 - sigmoid(r1 - r2)),
        float(1.0 - np.exp(-max(entropy, 0.0))),
        float(1.0 - np.clip(p_entail, 0.0, 1.0)),
        float(1.0 - np.clip(consistency, 0.0, 1.0)) if consistency is not None else 0.0,
    ]


@dataclass
class CompositeScorer:
    weights: np.ndarray
    names: Sequence[str] = tuple(FEATURE_NAMES)

    def __post_init__(self) -> None:
        w = np.asarray(self.weights, dtype=float)
        if (w < -1e-12).any():
            raise ValueError("weights must be non-negative")
        s = w.sum()
        self.weights = w / s if s > 0 else np.full_like(w, 1.0 / len(w))

    def __call__(self, F: np.ndarray) -> np.ndarray:
        return np.asarray(F, dtype=float) @ self.weights

    @classmethod
    def equal(cls, active: Sequence[bool] | None = None) -> "CompositeScorer":
        a = np.asarray(active if active is not None else [True] * len(FEATURE_NAMES), dtype=float)
        return cls(a)

    def to_dict(self) -> Dict[str, float]:
        return {n: float(w) for n, w in zip(self.names, self.weights)}

    @classmethod
    def from_dict(cls, d: Dict[str, float]) -> "CompositeScorer":
        return cls(np.array([d[n] for n in FEATURE_NAMES]), tuple(FEATURE_NAMES))


def fit_weights(F: np.ndarray, bad: np.ndarray, l2: float = 1e-2,
                active: Sequence[bool] | None = None) -> CompositeScorer:
    """Class-balanced, non-negative, L2-regularised logistic regression; returns the normalised
    weights as a :class:`CompositeScorer`. Falls back to equal weights if a class is empty."""
    F, bad = np.asarray(F, float), np.asarray(bad, bool)
    d = F.shape[1]
    act = np.asarray(active if active is not None else [True] * d, bool)
    if bad.all() or (~bad).all() or len(bad) < 10:
        return CompositeScorer.equal(act)
    n1, n0 = bad.sum(), (~bad).sum()
    sw = np.where(bad, 0.5 / n1, 0.5 / n0)
    X = F * act

    def loss(theta):
        w, b = theta[:d], theta[d]
        z = X @ w + b
        ll = np.logaddexp(0, z) - bad * z  # logistic NLL
        p = sigmoid(z)
        g = (p - bad) * sw
        grad = np.concatenate([X.T @ g + 2 * l2 * w, [g.sum()]])
        return float((sw * ll).sum() + l2 * (w @ w)), grad

    theta0 = np.concatenate([np.ones(d) * 0.1, [0.0]])
    bounds = [(0, None)] * d + [(None, None)]
    res = minimize(loss, theta0, jac=True, method="L-BFGS-B", bounds=bounds)
    w = np.where(act, res.x[:d], 0.0)
    return CompositeScorer(w if w.sum() > 1e-9 else act.astype(float))


@dataclass
class PlattCalibrator:
    """P(good | s) = sigmoid(a * (1 - s) + b), fitted on the validation split (used for ECE)."""

    a: float = 1.0
    b: float = 0.0

    def fit(self, s: np.ndarray, good: np.ndarray) -> "PlattCalibrator":
        x, y = 1.0 - np.asarray(s, float), np.asarray(good, float)
        if y.min() == y.max():
            self.a, self.b = 0.0, float(np.log((y.mean() + 1e-3) / (1 - y.mean() + 1e-3)))
            return self

        def nll(t):
            z = t[0] * x + t[1]
            return float((np.logaddexp(0, z) - y * z).sum() + 1e-3 * (t @ t))

        r = minimize(nll, np.array([1.0, 0.0]), method="L-BFGS-B")
        self.a, self.b = float(r.x[0]), float(r.x[1])
        return self

    def predict(self, s: np.ndarray) -> np.ndarray:
        return sigmoid(self.a * (1.0 - np.asarray(s, float)) + self.b)
