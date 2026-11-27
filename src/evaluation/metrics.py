"""Retrieval, abstention and calibration metrics + non-parametric bootstrap."""
from __future__ import annotations

import math
from typing import Callable, Dict, Sequence, Tuple

import numpy as np


# --------------------------------------------------------------------------- #
# Retrieval (document level)
# --------------------------------------------------------------------------- #
def recall_at_k(ranking: Sequence[str], rel: Dict[str, int], k: int) -> float:
    pos = {d for d, r in rel.items() if r > 0}
    return len(pos & set(ranking[:k])) / len(pos) if pos else float("nan")


def mrr_at_k(ranking: Sequence[str], rel: Dict[str, int], k: int = 10) -> float:
    for i, d in enumerate(ranking[:k], start=1):
        if rel.get(d, 0) > 0:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranking: Sequence[str], rel: Dict[str, int], k: int = 10) -> float:
    """nDCG with linear gains (trec_eval / BEIR convention): DCG = sum rel_i / log2(i+1)."""
    dcg = sum(rel.get(d, 0) / math.log2(i + 1) for i, d in enumerate(ranking[:k], start=1))
    ideal = sorted((r for r in rel.values() if r > 0), reverse=True)[:k]
    idcg = sum(r / math.log2(i + 1) for i, r in enumerate(ideal, start=1))
    return dcg / idcg if idcg > 0 else float("nan")


# --------------------------------------------------------------------------- #
# Selective prediction / calibration
# --------------------------------------------------------------------------- #
def auroc(scores: Sequence[float], labels: Sequence[bool]) -> float:
    """AUROC of ``scores`` for detecting ``labels == True`` (higher score => more likely positive).
    Mann-Whitney U with mid-ranks (ties handled)."""
    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ss = s[order]
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def risk_coverage_curve(scores: Sequence[float], bad: Sequence[bool]) -> Tuple[np.ndarray, np.ndarray]:
    """Answer queries in order of increasing score. Returns (coverage, selective_risk) arrays where
    coverage_i = i/n and risk_i = fraction of ungrounded answers among the first i answered."""
    s, b = np.asarray(scores, float), np.asarray(bad, float)
    order = np.argsort(s, kind="stable")
    cum_bad = np.cumsum(b[order])
    n = np.arange(1, len(s) + 1)
    return n / len(s), cum_bad / n


def aurc(scores: Sequence[float], bad: Sequence[bool]) -> float:
    """Area under the risk-coverage curve (lower is better)."""
    cov, risk = risk_coverage_curve(scores, bad)
    return float(np.trapz(risk, cov)) if hasattr(np, "trapz") else float(np.trapezoid(risk, cov))


def ece(prob_good: Sequence[float], good: Sequence[bool], n_bins: int = 10) -> float:
    """Expected Calibration Error with equal-width bins on predicted P(good)."""
    p, y = np.asarray(prob_good, float), np.asarray(good, float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def selective_stats(accept: Sequence[bool], good: Sequence[bool]) -> Dict[str, float]:
    a, g = np.asarray(accept, bool), np.asarray(good, bool)
    n_acc = int(a.sum())
    return {
        "answer_rate": float(a.mean()),
        "coverage_good": float(a[g].mean()) if g.any() else float("nan"),  # P(answer | good)
        "far_bad": float(a[~g].mean()) if (~g).any() else float("nan"),  # P(answer | bad)
        "selective_risk": float((~g[a]).mean()) if n_acc else float("nan"),  # P(bad | answered)
        "joint_false_answer": float((a & ~g).mean()),  # P(answer & bad)
    }


# --------------------------------------------------------------------------- #
# Bootstrap
# --------------------------------------------------------------------------- #
def bootstrap(fn: Callable[[np.ndarray], float], n_items: int, n_boot: int = 1000, ci: float = 0.95,
              seed: int = 0) -> Dict[str, float]:
    """Percentile bootstrap over query indices. ``fn`` maps an index array to a scalar."""
    rng = np.random.default_rng(seed)
    point = fn(np.arange(n_items))
    vals = np.array([fn(rng.integers(0, n_items, n_items)) for _ in range(n_boot)], float)
    vals = vals[~np.isnan(vals)]
    lo, hi = ((1 - ci) / 2 * 100, (1 + ci) / 2 * 100)
    if vals.size == 0:
        return {"mean": float(point), "lo": float("nan"), "hi": float("nan")}
    return {"mean": float(point), "lo": float(np.percentile(vals, lo)), "hi": float(np.percentile(vals, hi))}


def bootstrap_mean(values: Sequence[float], n_boot: int = 1000, ci: float = 0.95, seed: int = 0) -> Dict[str, float]:
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    return bootstrap(lambda idx: float(v[idx].mean()), len(v), n_boot, ci, seed) if len(v) else \
        {"mean": float("nan"), "lo": float("nan"), "hi": float("nan")}


def paired_relative_gain(a: Sequence[float], b: Sequence[float], n_boot: int = 1000, ci: float = 0.95,
                         seed: int = 0) -> Dict[str, float]:
    """Relative improvement (mean(a)-mean(b))/mean(b) in %, paired bootstrap over queries."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    return bootstrap(lambda i: 100.0 * (a[i].mean() - b[i].mean()) / max(b[i].mean(), 1e-12), len(a), n_boot, ci, seed)


def fmt_ci(d: Dict[str, float], digits: int = 3, pct: bool = False) -> str:
    f = (lambda x: f"{100 * x:.{max(digits - 1, 1)}f}") if pct else (lambda x: f"{x:.{digits}f}")
    return f"{f(d['mean'])} [{f(d['lo'])}, {f(d['hi'])}]"
