import numpy as np
import pytest
from src.data.splits import LeakageError

from src.conformal.calibration import (
    calibrate_all,
    conformal_pvalue_bad,
    conformal_quantile,
    far_threshold,
    fit_abstainer,
    ltt_threshold,
)
from src.conformal.scores import FEATURE_NAMES, CompositeScorer, PlattCalibrator, feature_vector, fit_weights


def test_conformal_quantile_index():
    s = np.arange(1, 10)  # n = 9
    assert conformal_quantile(s, 0.2) == 8.0  # ceil(10 * 0.8) = 8th smallest
    assert conformal_quantile(s, 0.05) == float("inf")  # ceil(10 * 0.95) = 10 > n
    assert conformal_quantile(s, 0.5) == 5.0


def test_split_conformal_coverage_property_on_synthetic_data():
    rng = np.random.default_rng(0)
    alpha, n = 0.1, 200
    cov = []
    for _ in range(300):
        q = conformal_quantile(rng.normal(size=n), alpha)
        cov.append((rng.normal(size=2000) <= q).mean())
    # exact expectation is ceil((n+1)(1-alpha))/(n+1)
    assert np.mean(cov) >= 1 - alpha - 0.005
    assert np.mean(cov) <= 1 - alpha + 1 / (n + 1) + 0.005


@pytest.mark.parametrize("alpha", [0.05, 0.10, 0.15])
def test_far_bound_holds_for_new_bad_scores(alpha):
    rng = np.random.default_rng(1)
    n, fars = 300, []
    for _ in range(300):
        t = far_threshold(rng.normal(size=n), alpha)
        fars.append((rng.normal(size=3000) < t).mean())
    assert np.mean(fars) <= alpha + 0.004
    assert np.mean(fars) >= alpha - 0.01  # and it is not vacuous


def test_far_bound_survives_heavy_ties():
    rng = np.random.default_rng(2)
    alpha, n, fars = 0.1, 100, []
    for _ in range(300):
        t = far_threshold(rng.integers(0, 5, size=n), alpha)
        fars.append((rng.integers(0, 5, size=3000) < t).mean())
    assert np.mean(fars) <= alpha + 0.005


def test_far_threshold_needs_enough_bad_calibration_points():
    assert far_threshold(np.arange(10.0), 0.05) == float("-inf")  # k = floor(11*0.05) = 0
    assert far_threshold(np.arange(100.0), 0.05) == 4.0  # k = floor(101*0.05) = 5 -> 5th smallest


def test_far_rule_equals_conformal_pvalue_rule():
    rng = np.random.default_rng(3)
    bad = rng.normal(size=150)
    for alpha in (0.05, 0.1, 0.15):
        t = far_threshold(bad, alpha)
        for s in rng.normal(size=200):
            assert (s < t) == (conformal_pvalue_bad(s, bad) <= alpha)


def test_ltt_selective_risk_control():
    rng = np.random.default_rng(4)
    alpha, delta, ok, trials = 0.2, 0.1, 0, 150
    grid = np.linspace(0, 1, 101)
    for _ in range(trials):
        s = rng.random(1500)
        bad = rng.random(1500) < s  # P(bad | s) = s  =>  R(t) = P(bad | s <= t) = t / 2
        t = ltt_threshold(s, bad, alpha, delta, grid)
        ok += (max(t, 0.0) / 2) <= alpha
    assert ok / trials >= 1 - delta - 0.05
    assert ltt_threshold(rng.random(300), np.ones(300, bool), alpha, delta, grid) == float("-inf")  # all bad -> never answer


def test_fit_abstainer_modes_and_accept_semantics():
    rng = np.random.default_rng(5)
    good = rng.random(400) < 0.7
    s = np.where(good, rng.beta(2, 6, 400), rng.beta(6, 2, 400))
    far = fit_abstainer("far", s, good, 0.1)
    cov = fit_abstainer("coverage", s, good, 0.1)
    assert far.strict and not cov.strict
    assert far.accept(s)[~good].mean() <= 0.15
    assert cov.accept(s)[good].mean() >= 0.88
    with pytest.raises(ValueError):
        fit_abstainer("nope", s, good, 0.1)


def test_calibrate_all_rejects_non_calibration_records():
    recs = [{"split": "val", "features": [0.1] * 5, "good": True}] * 5
    with pytest.raises(LeakageError):
        calibrate_all(recs, CompositeScorer.equal(), [0.1])


def test_scorer_weights_are_nonneg_normalised_and_scores_in_unit_interval():
    sc = CompositeScorer(np.array([2.0, 1.0, 1.0, 0.0, 0.0]))
    assert sc.weights.sum() == pytest.approx(1.0) and (sc.weights >= 0).all()
    F = np.random.default_rng(0).random((50, 5))
    assert ((sc(F) >= 0) & (sc(F) <= 1)).all()
    with pytest.raises(ValueError):
        CompositeScorer(np.array([-1.0, 1, 1, 1, 1]))


def test_fit_weights_prefers_informative_feature():
    rng = np.random.default_rng(0)
    bad = rng.random(600) < 0.4
    F = rng.random((600, 5)) * 0.3
    F[:, 2] = np.where(bad, rng.beta(6, 2, 600), rng.beta(2, 6, 600))  # only feature 2 is informative
    w = fit_weights(F, bad).weights
    assert w.argmax() == 2 and w[2] > 0.5 and (w >= 0).all()


def test_feature_vector_range_and_monotonicity():
    lo = feature_vector(5.0, 1.0, 0.1, 0.95, 0.9)
    hi = feature_vector(-5.0, -4.9, 3.0, 0.05, 0.1)
    assert len(lo) == len(FEATURE_NAMES) and all(0 <= x <= 1 for x in lo + hi)
    assert all(h >= l for h, l in zip(hi, lo))
    assert feature_vector(1.0, None, 0.0, 1.0)[4] == 0.0  # no self-consistency -> neutral


def test_platt_calibrator_is_monotone_decreasing_in_score():
    rng = np.random.default_rng(0)
    s = rng.random(2000)
    good = rng.random(2000) < (1 - s)
    p = PlattCalibrator().fit(s, good).predict(np.array([0.1, 0.5, 0.9]))
    assert p[0] > p[1] > p[2]
