import math

import numpy as np
import pytest

from src.evaluation import metrics as M


def test_recall_mrr_known_values():
    rank, rel = ["a", "b", "c", "d"], {"a": 1, "c": 1}
    assert M.recall_at_k(rank, rel, 2) == 0.5
    assert M.recall_at_k(rank, rel, 3) == 1.0
    assert M.mrr_at_k(["x", "a"], {"a": 1}, 10) == 0.5
    assert M.mrr_at_k(["x", "y"], {"a": 1}, 10) == 0.0
    assert M.mrr_at_k(["x", "y", "a"], {"a": 1}, 2) == 0.0  # outside cutoff


def test_ndcg_known_values():
    rank, rel = ["a", "b", "c", "d"], {"a": 1, "c": 1}
    dcg = 1 / math.log2(2) + 1 / math.log2(4)
    idcg = 1 / math.log2(2) + 1 / math.log2(3)
    assert M.ndcg_at_k(rank, rel, 4) == pytest.approx(dcg / idcg)
    assert M.ndcg_at_k(["a", "c", "z"], rel, 10) == pytest.approx(1.0)
    graded = M.ndcg_at_k(["b", "a"], {"a": 2, "b": 1}, 2)
    assert graded < 1.0


def test_auroc_known_and_ties():
    assert M.auroc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == pytest.approx(0.75)
    assert M.auroc([1, 1, 1, 1], [0, 1, 0, 1]) == pytest.approx(0.5)
    assert M.auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert math.isnan(M.auroc([1, 2], [1, 1]))


def test_auroc_matches_bruteforce_pairs():
    rng = np.random.default_rng(0)
    s, y = rng.normal(size=60), rng.random(60) < 0.4
    pos, neg = s[y], s[~y]
    brute = np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])
    assert M.auroc(s, y) == pytest.approx(brute)


def test_ece_calibrated_vs_overconfident():
    rng = np.random.default_rng(0)
    p = rng.random(200_000)
    y = rng.random(200_000) < p
    assert M.ece(p, y) < 0.01
    assert M.ece(np.full(1000, 0.95), np.arange(1000) % 2 == 0) == pytest.approx(0.45, abs=0.01)


def test_risk_coverage_oracle_and_monotone_coverage():
    bad = np.array([0, 0, 0, 0, 1, 1], bool)
    cov, risk = M.risk_coverage_curve(bad.astype(float), bad)  # oracle score
    assert np.all(np.diff(cov) > 0) and cov[-1] == 1.0
    assert risk[3] == 0.0 and risk[-1] == pytest.approx(2 / 6)
    assert M.aurc(bad.astype(float), bad) < M.aurc(1 - bad.astype(float), bad)


def test_selective_stats():
    acc = np.array([1, 1, 0, 0, 1], bool)
    good = np.array([1, 0, 1, 0, 1], bool)
    st = M.selective_stats(acc, good)
    assert st["answer_rate"] == 0.6 and st["coverage_good"] == pytest.approx(2 / 3)
    assert st["far_bad"] == 0.5 and st["selective_risk"] == pytest.approx(1 / 3)
    assert st["joint_false_answer"] == pytest.approx(0.2)


def test_bootstrap_ci_contains_mean_and_shrinks_with_n():
    rng = np.random.default_rng(0)
    small, big = rng.normal(0.5, 1, 50), rng.normal(0.5, 1, 5000)
    a, b = M.bootstrap_mean(small, 500), M.bootstrap_mean(big, 500)
    assert a["lo"] <= a["mean"] <= a["hi"] and b["lo"] <= b["mean"] <= b["hi"]
    assert (b["hi"] - b["lo"]) < (a["hi"] - a["lo"])
    assert b["lo"] < 0.5 < b["hi"]


def test_paired_relative_gain():
    rng = np.random.default_rng(0)
    base = rng.uniform(0.3, 0.9, 400)
    g = M.paired_relative_gain(base * 1.1, base, 300)
    assert g["mean"] == pytest.approx(10.0, abs=1e-6) and g["lo"] > 9.9


def test_bootstrap_ignores_nan_queries():
    out = M.bootstrap_mean([1.0, float("nan"), 3.0, 2.0], 100)
    assert out["mean"] == pytest.approx(2.0)
