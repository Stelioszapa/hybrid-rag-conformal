import numpy as np
import pytest

from src.retrieval.fusion import linear_fusion, normalise, rrf, rrf_scores


def test_rrf_exact_formula():
    s = rrf_scores([["a", "b", "c"], ["b", "a", "d"]], k=60)
    assert s["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert s["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert s["c"] == pytest.approx(1 / 63)
    assert s["d"] == pytest.approx(1 / 63)


def test_rrf_documents_in_both_lists_beat_singletons():
    out = [d for d, _ in rrf([["x", "a", "b"], ["y", "a", "c"]], k=60)]
    assert out[0] == "a"  # rank 2 in both lists beats rank 1 in only one list


def test_rrf_weights_scale_contribution():
    s = rrf_scores([["a"], ["a"]], k=10, weights=[2.0, 0.5])
    assert s["a"] == pytest.approx(2.0 / 11 + 0.5 / 11)


def test_rrf_length_mismatch_raises():
    with pytest.raises(ValueError):
        rrf_scores([["a"], ["b"]], weights=[1.0])


def test_rrf_duplicates_counted_once_per_list():
    assert rrf_scores([["a", "a", "a"]], k=60)["a"] == pytest.approx(1 / 61)


def test_rrf_single_list_preserves_order():
    out = [d for d, _ in rrf([list("abcdef")])]
    assert out == list("abcdef")


def test_rrf_large_k_flattens_scores():
    s = rrf_scores([list("abc")], k=10 ** 6)
    assert max(s.values()) - min(s.values()) < 1e-5


def test_rrf_top_truncates():
    assert len(rrf([list("abcdef")], top=3)) == 3


def test_normalise_minmax_and_constant():
    assert normalise([1, 2, 3]).tolist() == [0.0, 0.5, 1.0]
    assert normalise([5, 5, 5]).tolist() == [0.0, 0.0, 0.0]
    z = normalise([1, 2, 3], "zscore")
    assert z.mean() == pytest.approx(0) and z.std() == pytest.approx(1)


def test_linear_fusion_extreme_weights_follow_one_list():
    a = {"x": 3.0, "y": 2.0, "z": 1.0}
    b = {"z": 9.0, "y": 5.0, "x": 1.0}
    assert [d for d, _ in linear_fusion([a, b], [1.0, 0.0])] == ["x", "y", "z"]
    assert [d for d, _ in linear_fusion([a, b], [0.0, 1.0])] == ["z", "y", "x"]


def test_linear_fusion_missing_doc_contributes_zero():
    out = dict(linear_fusion([{"a": 1.0, "b": 0.0}, {"c": 1.0, "b": 0.0}], [0.5, 0.5]))
    assert out["a"] == pytest.approx(0.5) and out["c"] == pytest.approx(0.5) and out["b"] == pytest.approx(0.0)
    assert np.isfinite(list(out.values())).all()
