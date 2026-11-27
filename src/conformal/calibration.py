"""Split conformal abstention.

Notation. For each calibration query we have a non-conformity score s_i (large = untrustworthy)
and a binary label: *good* (answerable AND gold evidence in the retrieved context) or *bad*
(unanswerable, or evidence missing => any answer is ungrounded). The system answers iff
``accept(s)``; otherwise it abstains.

Three calibrators, all distribution-free under exchangeability of calibration and test queries:

1. ``far``  (conformal rejection of ungrounded answers) - **False Answer Rate control**
       Let b_(1) <= ... <= b_(n) be the sorted scores of BAD calibration queries, k = floor(alpha (n+1)).
       Answer iff s < b_(k).  Then   P( answer | bad ) <= k/(n+1) <= alpha.
   Equivalent conformal p-value: p(s) = (1 + #{b_i <= s}) / (n+1); answer iff p(s) <= alpha.

2. ``coverage`` (standard split conformal on GOOD queries)
       q_hat = the ceil((n+1)(1-alpha))-th smallest GOOD score.  Answer iff s <= q_hat.
       Then   P( answer | good ) >= 1 - alpha   (marginal coverage of grounded answers).

3. ``risk`` (Learn-then-Test, Bates et al. 2021) - selective risk  P(bad | answered) <= alpha
   with probability >= 1 - delta over the calibration draw. Fixed-sequence testing over a data-
   independent grid, binomial-tail p-values.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, Sequence

import numpy as np
from scipy.stats import binom

from ..data.splits import require_split


def _ceil(x: float) -> int:
    return int(math.ceil(round(x, 9)))


def _floor(x: float) -> int:
    return int(math.floor(round(x, 9)))


def conformal_quantile(scores: Sequence[float], alpha: float) -> float:
    """Split-conformal quantile: the ceil((n+1)(1-alpha))-th smallest score (+inf if > n)."""
    s = np.sort(np.asarray(scores, float))
    n = s.size
    m = _ceil((n + 1) * (1 - alpha))
    return float("inf") if m > n or n == 0 else float(s[m - 1])


def far_threshold(bad_scores: Sequence[float], alpha: float) -> float:
    """Threshold t such that answering iff ``s < t`` has P(answer | bad) <= alpha.
    Returns -inf (always abstain) when n_bad is too small for the requested alpha."""
    b = np.sort(np.asarray(bad_scores, float))
    k = _floor((b.size + 1) * alpha)
    return float("-inf") if k < 1 else float(b[k - 1])


def conformal_pvalue_bad(s: float, bad_scores: Sequence[float]) -> float:
    """Conformal p-value for H0: 'this answer is ungrounded'. Small p => evidence of grounding."""
    b = np.asarray(bad_scores, float)
    return float((1 + (b <= s).sum()) / (b.size + 1))


def ltt_threshold(scores: Sequence[float], bad: Sequence[bool], alpha: float, delta: float = 0.1,
                  grid: Sequence[float] | None = None) -> float:
    """Largest threshold t on a fixed grid (answer iff s <= t) that passes fixed-sequence testing
    of H_t: R(t) = P(bad | s <= t) > alpha, scanning from the strictest threshold upward."""
    s, bad = np.asarray(scores, float), np.asarray(bad, bool)
    grid = np.linspace(0.0, 1.0, 501) if grid is None else np.asarray(grid, float)
    best = float("-inf")
    for t in np.sort(grid):
        acc = s <= t
        n_acc = int(acc.sum())
        if n_acc == 0:
            continue  # nothing answered yet -> trivially safe, keep scanning
        p = float(binom.cdf(int(bad[acc].sum()), n_acc, alpha))  # P(Bin(n, alpha) <= observed bad)
        if p <= delta:
            best = float(t)
        else:
            break
    return best


@dataclass
class Abstainer:
    mode: str  # far | coverage | risk
    alpha: float
    threshold: float
    strict: bool  # True: answer iff s < threshold ; False: s <= threshold
    n_cal: int = 0
    n_ref: int = 0  # size of the reference calibration class (bad for far, good for coverage, all for risk)

    def accept(self, scores) -> np.ndarray:
        s = np.asarray(scores, float)
        return s < self.threshold if self.strict else s <= self.threshold

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in ("mode", "alpha", "threshold", "strict", "n_cal", "n_ref")}


def fit_abstainer(mode: str, scores, good, alpha: float, delta: float = 0.1) -> Abstainer:
    s, good = np.asarray(scores, float), np.asarray(good, bool)
    if mode == "far":
        return Abstainer(mode, alpha, far_threshold(s[~good], alpha), True, s.size, int((~good).sum()))
    if mode == "coverage":
        return Abstainer(mode, alpha, conformal_quantile(s[good], alpha), False, s.size, int(good.sum()))
    if mode == "risk":
        return Abstainer(mode, alpha, ltt_threshold(s, ~good, alpha, delta), False, s.size, s.size)
    raise ValueError(f"unknown mode {mode!r}")


def calibrate_all(cal_records: Iterable[dict], scorer, alphas: Sequence[float], modes=("far", "coverage", "risk"),
                  delta: float = 0.1) -> Dict[str, Dict[str, Abstainer]]:
    """Fit thresholds on the CALIBRATION split only. ``cal_records`` must all carry split == 'cal'."""
    recs = list(cal_records)
    require_split(recs, "cal", "calibrate_all")
    F = np.array([r["features"] for r in recs], float)
    s = scorer(F)
    good = np.array([r["good"] for r in recs], bool)
    return {m: {f"{a:.2f}": fit_abstainer(m, s, good, a, delta) for a in alphas} for m in modes}
