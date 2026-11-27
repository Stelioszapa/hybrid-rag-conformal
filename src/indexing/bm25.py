"""Sparse BM25 index backed by a pre-weighted SciPy CSR matrix (fast, no per-query Python loops)."""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer


class BM25Index:
    """Okapi BM25 (Robertson/Lucene idf variant: ``log(1 + (N-df+0.5)/(df+0.5))``)."""

    def __init__(self, k1: float = 1.2, b: float = 0.75, stop_words: str | None = "english"):
        self.k1, self.b, self.stop_words = k1, b, stop_words
        self.vectorizer: CountVectorizer | None = None
        self.Wt: sp.csr_matrix | None = None  # (V x N) BM25 weights, one posting row per term
        self.n_docs = 0

    # ------------------------------------------------------------------ build
    def build(self, texts: Sequence[str]) -> "BM25Index":
        self.vectorizer = CountVectorizer(lowercase=True, stop_words=self.stop_words,
                                          token_pattern=r"(?u)\b\w\w+\b", dtype=np.float32)
        tf = self.vectorizer.fit_transform(texts).tocsr()  # (N x V)
        n = tf.shape[0]
        self.n_docs = n
        dl = np.asarray(tf.sum(axis=1)).ravel()
        avgdl = max(dl.mean(), 1e-9)
        df = np.asarray((tf > 0).sum(axis=0)).ravel()
        idf = np.log1p((n - df + 0.5) / (df + 0.5)).astype(np.float32)
        rows = np.repeat(np.arange(n), np.diff(tf.indptr))
        denom = tf.data + self.k1 * (1 - self.b + self.b * dl[rows] / avgdl)
        w = tf.copy()
        w.data = (tf.data * (self.k1 + 1) / denom * idf[tf.indices]).astype(np.float32)
        self.Wt = w.T.tocsr()
        return self

    # ----------------------------------------------------------------- search
    def scores(self, query: str) -> np.ndarray:
        assert self.vectorizer is not None and self.Wt is not None, "index not built"
        analyzer = self.vectorizer.build_analyzer()
        vocab = self.vectorizer.vocabulary_
        term_ids = sorted({vocab[t] for t in analyzer(query) if t in vocab})
        if not term_ids:
            return np.zeros(self.n_docs, dtype=np.float32)
        return np.asarray(self.Wt[term_ids].sum(axis=0)).ravel()

    def search(self, query: str, k: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        s = self.scores(query)
        k = min(k, s.size)
        idx = np.argpartition(-s, k - 1)[:k]
        idx = idx[np.argsort(-s[idx], kind="stable")]
        keep = s[idx] > 0
        return idx[keep], s[idx][keep]

    def batch_search(self, queries: Sequence[str], k: int = 100) -> List[Tuple[np.ndarray, np.ndarray]]:
        return [self.search(q, k) for q in queries]

    # ------------------------------------------------------------------- misc
    @property
    def nbytes(self) -> int:
        w = self.Wt
        voc = sum(len(t) + 8 for t in self.vectorizer.vocabulary_) if self.vectorizer else 0
        return int(w.data.nbytes + w.indices.nbytes + w.indptr.nbytes + voc)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump({"k1": self.k1, "b": self.b, "sw": self.stop_words, "vec": self.vectorizer,
                         "Wt": self.Wt, "n": self.n_docs}, fh, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: str | Path) -> "BM25Index":
        with open(path, "rb") as fh:  # noqa: S301 (index file produced locally by this project)
            d = pickle.load(fh)
        obj = cls(d["k1"], d["b"], d["sw"])
        obj.vectorizer, obj.Wt, obj.n_docs = d["vec"], d["Wt"], d["n"]
        return obj
