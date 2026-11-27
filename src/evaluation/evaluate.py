"""Evaluation harness: retrieval, abstention / calibration and generation faithfulness.

All functions take *records* produced by :mod:`src.pipeline` and are pure NumPy.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from ..conformal.calibration import Abstainer, fit_abstainer
from ..conformal.scores import FEATURE_NAMES, CompositeScorer, PlattCalibrator
from ..data.splits import require_split
from ..pipeline import SYSTEMS
from . import metrics as M


def _qrels(rec: dict) -> Dict[str, int]:
    return {d: 1 for d in rec["gold_docs"]}


# --------------------------------------------------------------------------- retrieval
def retrieval_eval(records: Sequence[dict], ks: Sequence[int] = (1, 5, 10, 20, 50, 100), n_boot: int = 1000,
                   ci: float = 0.95, seed: int = 0, systems: Sequence[str] = tuple(SYSTEMS)) -> Dict:
    """Recall@k / MRR@10 / nDCG@10 with bootstrap CIs, answerable queries only, plus paired
    relative nDCG@10 gains of every system over every other first-stage baseline."""
    recs = [r for r in records if r["answerable"]]
    per_q: Dict[str, Dict[str, np.ndarray]] = {}
    for sys_ in systems:
        d = {f"recall@{k}": np.array([M.recall_at_k(r["rankings"][sys_], _qrels(r), k) for r in recs]) for k in ks}
        d["mrr@10"] = np.array([M.mrr_at_k(r["rankings"][sys_], _qrels(r), 10) for r in recs])
        d["ndcg@10"] = np.array([M.ndcg_at_k(r["rankings"][sys_], _qrels(r), 10) for r in recs])
        per_q[sys_] = d
    table = {s: {m: M.bootstrap_mean(v, n_boot, ci, seed) for m, v in d.items()} for s, d in per_q.items()}
    gains = {}
    for a in systems:
        for b in systems:
            if a != b:
                gains[f"{a}_vs_{b}"] = M.paired_relative_gain(per_q[a]["ndcg@10"], per_q[b]["ndcg@10"], n_boot, ci, seed)
    return {"n_queries": len(recs), "table": table, "ndcg10_relative_gain_pct": gains}


# ------------------------------------------------------------------------ abstention
def _arrays(records: Sequence[dict], scorer: CompositeScorer):
    F = np.array([r["features"] for r in records], float)
    s = scorer(F)
    good = np.array([r["good"] for r in records], bool)
    unans = np.array([not r["answerable"] for r in records], bool)
    return F, s, good, unans


def abstention_eval(records: Sequence[dict], scorer: CompositeScorer, platt: PlattCalibrator,
                    abstainers: Dict[str, Dict[str, Abstainer]], n_boot: int = 1000, ci: float = 0.95,
                    seed: int = 0) -> Dict:
    """Held-out evaluation of detection quality, calibration and the conformal guarantees."""
    recs = list(records)
    require_split(recs, "test", "abstention_eval")
    F, s, good, unans = _arrays(recs, scorer)
    out: Dict = {"n": len(recs), "n_unanswerable": int(unans.sum()), "n_good": int(good.sum()),
                 "n_bad": int((~good).sum())}
    out["auroc_unanswerable"] = M.bootstrap(lambda i: M.auroc(s[i], unans[i]), len(s), n_boot, ci, seed)
    out["auroc_ungrounded"] = M.bootstrap(lambda i: M.auroc(s[i], ~good[i]), len(s), n_boot, ci, seed)
    out["auroc_by_feature"] = {n: M.auroc(F[:, j], ~good) for j, n in enumerate(FEATURE_NAMES) if F[:, j].std() > 0}
    out["aurc"] = M.bootstrap(lambda i: M.aurc(s[i], ~good[i]), len(s), n_boot, ci, seed)
    p_raw, p_platt = 1.0 - s, platt.predict(s)
    out["ece_raw"] = M.bootstrap(lambda i: M.ece(p_raw[i], good[i]), len(s), n_boot, ci, seed)
    out["ece_platt"] = M.bootstrap(lambda i: M.ece(p_platt[i], good[i]), len(s), n_boot, ci, seed)
    out["conformal"] = {}
    for mode, per_alpha in abstainers.items():
        out["conformal"][mode] = {}
        for a_key, ab in per_alpha.items():
            acc = ab.accept(s)
            st = M.selective_stats(acc, good)
            ci_ = {k: M.bootstrap(lambda i, k=k: M.selective_stats(acc[i], good[i])[k], len(s), n_boot, ci, seed)
                   for k in ("answer_rate", "coverage_good", "far_bad", "selective_risk")}
            target_ok = {"far": st["far_bad"] <= ab.alpha, "coverage": st["coverage_good"] >= 1 - ab.alpha,
                         "risk": (st["selective_risk"] <= ab.alpha) if st["selective_risk"] == st["selective_risk"] else True}[mode]
            # a single finite test split can miss the (marginal) target by sampling noise: also report
            # whether the bootstrap CI is still consistent with the target
            consistent = {"far": ci_["far_bad"]["lo"] <= ab.alpha, "coverage": ci_["coverage_good"]["hi"] >= 1 - ab.alpha,
                          "risk": (ci_["selective_risk"]["lo"] <= ab.alpha) if ci_["selective_risk"]["lo"] == ci_["selective_risk"]["lo"] else True}[mode]
            out["conformal"][mode][a_key] = {**ab.to_dict(), **st, "ci": ci_, "target_met": bool(target_ok),
                                             "target_consistent_with_ci": bool(consistent)}
    return out


def resplit_experiment(pool: Sequence[dict], scorer: CompositeScorer, n_cal: int, alphas: Sequence[float],
                       delta: float = 0.1, n_trials: int = 200, seed: int = 0) -> Dict:
    """Empirically verify the *marginal* guarantees: repeatedly split the (cal U test) pool at random,
    calibrate on ``n_cal`` queries, evaluate on the rest and average. Nothing is tuned on this pool.
    Mean P(answer|good) should be >= 1-alpha; mean P(answer|bad) <= alpha (coverage / far modes)."""
    _, s, good, _ = _arrays(pool, scorer)
    rng = np.random.default_rng(seed)
    res: Dict = {}
    for mode in ("far", "coverage", "risk"):
        for a in alphas:
            covs, fars, risks = [], [], []
            for _ in range(n_trials):
                perm = rng.permutation(len(s))
                cal, te = perm[:n_cal], perm[n_cal:]
                ab = fit_abstainer(mode, s[cal], good[cal], a, delta)
                st = M.selective_stats(ab.accept(s[te]), good[te])
                covs.append(st["coverage_good"]); fars.append(st["far_bad"]); risks.append(st["selective_risk"])
            res[f"{mode}@{a:.2f}"] = {
                "mean_coverage_good": float(np.nanmean(covs)), "mean_far_bad": float(np.nanmean(fars)),
                "mean_selective_risk": float(np.nanmean(risks)),
                "frac_trials_risk_le_alpha": float(np.nanmean(np.array(risks) <= a)),
                "std_far_bad": float(np.nanstd(fars)), "std_coverage_good": float(np.nanstd(covs))}
    return {"n_trials": n_trials, "n_cal": n_cal, "n_pool": len(s), "results": res}


# ------------------------------------------------------------------------- generation
def generation_eval(records: Sequence[dict], scorer: CompositeScorer, abstainers: Dict[str, Dict[str, Abstainer]],
                    n_boot: int = 1000, ci: float = 0.95, seed: int = 0, alpha_key: str = "0.10") -> Dict:
    """Citation precision/recall and NLI faithfulness on answerable queries; additionally the
    faithfulness of the answers that survive abstention at ``alpha_key``."""
    recs = [r for r in records if r["answerable"]]
    s = scorer(np.array([r["features"] for r in recs], float))
    out = {"n": len(recs)}
    for key in ("citation_precision", "citation_recall", "nli_faithfulness", "p_entail"):
        out[key] = M.bootstrap_mean([r[key] for r in recs], n_boot, ci, seed)
    out["by_mode_at_alpha"] = {}
    for mode, per in abstainers.items():
        ab = per.get(alpha_key)
        if ab is None:
            continue
        acc = ab.accept(s)
        sel = [r for r, a in zip(recs, acc) if a]
        out["by_mode_at_alpha"][mode] = {
            "answered": int(acc.sum()),
            "nli_faithfulness_answered": M.bootstrap_mean([r["nli_faithfulness"] for r in sel], n_boot, ci, seed),
            "citation_precision_answered": M.bootstrap_mean([r["citation_precision"] for r in sel], n_boot, ci, seed)}
    return out


# ----------------------------------------------------------------------- error analysis
def error_analysis(records: Sequence[dict], scorer: CompositeScorer, ab: Abstainer, n_examples: int = 5) -> Dict:
    recs = list(records)
    s = scorer(np.array([r["features"] for r in recs], float))
    acc = ab.accept(s)
    cats: Dict[str, List[dict]] = {k: [] for k in (
        "retrieval_miss", "rerank_loss", "unanswerable_answered", "evidence_missing_answered",
        "over_abstention", "correct_abstention", "grounded_answered")}
    for r, sc, a in zip(recs, s, acc):
        ex = {"qid": r["qid"], "question": r["question"], "score": float(sc), "answer": r["answer"][:160],
              "top_doc": r["context"][0]["doc_id"] if r["context"] else None, "gold": r["gold_docs"][:3]}
        if r["answerable"] and not r["gold_in_candidates"]:
            cats["retrieval_miss"].append(ex)
        elif r["answerable"] and r["gold_in_candidates"] and not r["evidence_hit"]:
            cats["rerank_loss"].append(ex)
        if a and not r["good"]:
            cats["unanswerable_answered" if not r["answerable"] else "evidence_missing_answered"].append(ex)
        if (not a) and r["good"]:
            cats["over_abstention"].append(ex)
        if (not a) and not r["good"]:
            cats["correct_abstention"].append(ex)
        if a and r["good"]:
            cats["grounded_answered"].append(ex)
    shown = ("retrieval_miss", "rerank_loss", "unanswerable_answered", "evidence_missing_answered", "over_abstention")
    # lowest score first = most confident mistakes / closest-to-threshold over-abstentions
    examples = {k: sorted(cats[k], key=lambda e: e["score"])[:n_examples] for k in shown}
    return {"abstainer": ab.to_dict(), "counts": {k: len(v) for k, v in cats.items()}, "examples": examples}
