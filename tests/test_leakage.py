import copy

import pytest
from src.data.loaders import Dataset, make_synthetic
from src.data.splits import SPLITS, LeakageError, apply_splits, assert_no_leakage, make_splits, require_split

from src.conformal.calibration import calibrate_all
from src.conformal.scores import CompositeScorer
from src.evaluation.evaluate import abstention_eval
from src.evaluation.tuning import tune_retrieval

FR = {"val": 0.2, "cal": 0.4, "test": 0.4}


def test_splits_are_disjoint_and_exhaustive(prepared):
    _, ds, info = prepared
    sets = {s: set(info.qids(s)) for s in SPLITS}
    assert not (sets["val"] & sets["cal"]) and not (sets["val"] & sets["test"]) and not (sets["cal"] & sets["test"])
    assert set().union(*sets.values()) == set(ds.queries)


def test_split_fractions_and_unanswerable_rate(prepared):
    _, ds, info = prepared
    n = len(ds.queries)
    assert abs(len(info.qids("val")) / n - 0.2) < 0.03 and abs(len(info.qids("test")) / n - 0.4) < 0.03
    for s in SPLITS:
        qs = info.qids(s)
        frac = sum(q in info.unanswerable for q in qs) / len(qs)
        assert abs(frac - 0.20) < 0.04, (s, frac)


def test_unanswerable_evidence_is_removed_from_corpus():
    full = make_synthetic(200, 150, seed=3)
    info = make_splits(full, FR, 0.2, 3)
    applied = apply_splits(full, info)
    assert_no_leakage(full, info, applied)
    for q in info.unanswerable:
        assert not (full.positives(q) & set(applied.corpus))
        assert applied.qrels[q] == {}
    for q in set(applied.queries) - info.unanswerable:
        assert applied.positives(q) <= set(applied.corpus)


def test_shared_evidence_queries_never_become_unanswerable():
    base = make_synthetic(60, 60, seed=1)
    shared = Dataset(dict(base.corpus), dict(base.queries), copy.deepcopy(base.qrels))
    shared.qrels["q1"] = dict(shared.qrels["q0"])  # q0 and q1 share a relevant doc
    info = make_splits(shared, FR, 0.5, 1)
    assert "q0" not in info.unanswerable and "q1" not in info.unanswerable


def test_identical_query_texts_stay_in_one_split():
    ds = make_synthetic(80, 60, seed=2)
    for i in range(10):  # duplicate texts under new ids
        ds.queries[f"dup{i}"] = ds.queries[f"q{i}"]
        ds.qrels[f"dup{i}"] = {"d79": 1}
    info = make_splits(ds, FR, 0.2, 2)
    for i in range(10):
        assert info.assignment[f"dup{i}"] == info.assignment[f"q{i}"]
    assert_no_leakage(ds, info)


def test_leakage_detector_catches_injected_overlap():
    ds = make_synthetic(80, 60, seed=2)
    info = make_splits(ds, FR, 0.2, 2)
    a, b = info.qids("val")[0], info.qids("test")[0]
    ds.queries[b] = ds.queries[a]  # same text in two different splits
    with pytest.raises(LeakageError):
        assert_no_leakage(ds, info)


def test_splits_are_deterministic_given_seed_and_vary_with_seed():
    ds = make_synthetic(100, 80, seed=0)
    a, b, c = make_splits(ds, FR, 0.2, 5), make_splits(ds, FR, 0.2, 5), make_splits(ds, FR, 0.2, 6)
    assert a.assignment == b.assignment and a.unanswerable == b.unanswerable
    assert a.assignment != c.assignment


def test_guards_reject_wrong_split(prepared):
    cfg, ds, info = prepared
    with pytest.raises(LeakageError):
        require_split("test", "val", "x")
    with pytest.raises(LeakageError):
        tune_retrieval(cfg, ds, info, split="cal", sizes=(64,), rrf_ks=(60,), alphas=(0.5,))
    with pytest.raises(LeakageError):
        calibrate_all([{"split": "test", "features": [0.0] * 5, "good": True}], CompositeScorer.equal(), [0.1])
    with pytest.raises(LeakageError):
        abstention_eval([{"split": "cal"}], CompositeScorer.equal(), None, {})


def test_pipeline_records_carry_the_right_split_tag(cfg_run):
    from src.workflow import load_records

    for s in SPLITS:
        assert {r["split"] for r in load_records(cfg_run, s)} == {s}


def test_tuning_reads_only_validation_queries(prepared):
    cfg, ds, info = prepared
    res = tune_retrieval(cfg, ds, info, "val", sizes=(64, 128), rrf_ks=(60,), alphas=(0.5,))
    val_answerable = [q for q in info.qids("val") if q not in info.unanswerable]
    assert res["n_val_queries"] == len(val_answerable)
    assert {r["chunk_size"] for r in res["grid"]} == {64, 128}
