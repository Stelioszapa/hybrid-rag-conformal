import math

import numpy as np
import pytest

from src.indexing.bm25 import BM25Index
from src.indexing.dense import HAS_FAISS, DenseIndex
from src.indexing.embedders import HashingEmbedder

TEXTS = ["apple banana", "apple cherry cherry", "banana"]


def test_bm25_matches_reference_formula():
    bm = BM25Index(1.2, 0.75, stop_words=None).build(TEXTS)
    n, df, tf, dl, avgdl = 3, 1, 2, 3, 2.0
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    expected = idf * tf * 2.2 / (tf + 1.2 * (1 - 0.75 + 0.75 * dl / avgdl))
    assert bm.scores("cherry")[1] == pytest.approx(expected, rel=1e-5)
    assert bm.scores("cherry")[0] == 0.0


def test_bm25_rare_terms_weigh_more_than_common_terms():
    bm = BM25Index(stop_words=None).build(["common rare", "common x", "common y", "common z"])
    assert bm.scores("rare")[0] > bm.scores("common")[0]


def test_bm25_ranking_and_oov_query():
    bm = BM25Index(stop_words=None).build(TEXTS)
    ids, sc = bm.search("cherry apple", k=3)
    assert ids[0] == 1 and (np.diff(sc) <= 0).all()
    ids, sc = bm.search("zzzunknown", k=3)
    assert len(ids) == 0


def test_bm25_save_load_roundtrip(tmp_path):
    bm = BM25Index().build(["red green blue", "green yellow", "purple orange red"])
    bm.save(tmp_path / "bm25.pkl")
    bm2 = BM25Index.load(tmp_path / "bm25.pkl")
    assert np.allclose(bm.scores("red green"), bm2.scores("red green")) and bm.nbytes == bm2.nbytes > 0


def test_hashing_embedder_is_deterministic_and_normalised():
    e = HashingEmbedder(256)
    a, b = e.encode_passages(["hello world", "hello world"])
    assert np.allclose(a, b) and np.linalg.norm(a) == pytest.approx(1.0, abs=1e-5)
    assert np.allclose(HashingEmbedder(256).encode_queries(["hello world"])[0], a)


def test_hashing_embedder_similar_texts_are_closer():
    e = HashingEmbedder(512)
    q, near, far = e.encode_passages(["thermal conductivity of copper", "copper thermal conductivity data",
                                      "football league results"])
    assert q @ near > q @ far


def test_flat_index_matches_bruteforce():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 32)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Q = X[:5] + 0.01
    idx = DenseIndex(32, "flat").build(X)
    ids, sc = idx.search(Q, 10)
    ref = np.argsort(-(Q @ X.T), axis=1)[:, :10]
    assert (ids == ref).all() and idx.nbytes == X.nbytes


@pytest.mark.skipif(not HAS_FAISS, reason="faiss not installed")
def test_hnsw_recall_against_exact():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(3000, 48)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Q = X[rng.choice(3000, 50, replace=False)] + 0.05 * rng.normal(size=(50, 48)).astype(np.float32)
    h = DenseIndex(48, "hnsw", M=16, ef_construction=100, ef_search=64).build(X)
    ids, _ = h.search(Q, 10)
    ref = np.argsort(-(Q @ X.T), axis=1)[:, :10]
    recall = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(ids, ref)])
    assert recall >= 0.9


@pytest.mark.parametrize("backend", ["flat", "hnsw"])
def test_dense_save_load_roundtrip(tmp_path, backend):
    if backend == "hnsw" and not HAS_FAISS:
        pytest.skip("faiss missing")
    X = np.random.default_rng(2).normal(size=(200, 16)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    idx = DenseIndex(16, backend, M=8, ef_construction=50, ef_search=50).build(X)
    idx.save(tmp_path / "d.faiss")
    idx2 = DenseIndex.load(tmp_path / "d.faiss", 16, backend, M=8, ef_construction=50, ef_search=50)
    a, _ = idx.search(X[:3], 5)
    b, _ = idx2.search(X[:3], 5)
    assert (a == b).all()
