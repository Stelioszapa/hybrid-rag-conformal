"""Bi-encoder embedders.

* :class:`SentenceTransformerEmbedder` - pretrained BGE / E5 / GTE ... (real runs)
* :class:`HashingEmbedder` - deterministic, dependency-free hashed word + char n-gram vectors
  (offline smoke tests and CI; *not* a semantic model).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer


def _l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(n, 1e-9)).astype(np.float32)


class HashingEmbedder:
    def __init__(self, dim: int = 512, **_):
        self.dim = dim
        self._word = HashingVectorizer(n_features=dim, analyzer="word", alternate_sign=True,
                                       norm=None, ngram_range=(1, 1))
        self._char = HashingVectorizer(n_features=dim, analyzer="char_wb", ngram_range=(3, 5),
                                       alternate_sign=True, norm=None)

    def _enc(self, texts: Sequence[str]) -> np.ndarray:
        m = self._word.transform(texts) + 0.5 * self._char.transform(texts)
        return _l2(np.asarray(m.todense(), dtype=np.float32))

    def encode_queries(self, texts: Sequence[str], batch_size: int = 256) -> np.ndarray:
        return self._enc(list(texts))

    def encode_passages(self, texts: Sequence[str], batch_size: int = 256) -> np.ndarray:
        out = [self._enc(list(texts[i:i + batch_size])) for i in range(0, len(texts), batch_size)]
        return np.vstack(out) if out else np.zeros((0, self.dim), dtype=np.float32)


class SentenceTransformerEmbedder:
    """Wraps ``sentence_transformers``; applies model-specific query/passage prefixes."""

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5", device: str | None = None,
                 query_prefix: str | None = None, passage_prefix: str | None = None,
                 max_seq_length: int = 512, **_):
        from sentence_transformers import SentenceTransformer  # lazy import

        self.model = SentenceTransformer(model, device=device)
        self.model.max_seq_length = max_seq_length
        self.dim = self.model.get_sentence_embedding_dimension()
        name = model.lower()
        if query_prefix is None:
            if "bge" in name and "m3" not in name:
                query_prefix = "Represent this sentence for searching relevant passages: "
            elif "e5" in name:
                query_prefix = "query: "
            else:
                query_prefix = ""
        if passage_prefix is None:
            passage_prefix = "passage: " if "e5" in name else ""
        self.qp, self.pp = query_prefix, passage_prefix

    def _enc(self, texts: Sequence[str], prefix: str, batch_size: int) -> np.ndarray:
        arr = self.model.encode([prefix + t for t in texts], batch_size=batch_size, convert_to_numpy=True,
                                normalize_embeddings=True, show_progress_bar=len(texts) > 2000)
        return arr.astype(np.float32)

    def encode_queries(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        return self._enc(list(texts), self.qp, batch_size)

    def encode_passages(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        return self._enc(list(texts), self.pp, batch_size)


def make_embedder(cfg_dense) -> "HashingEmbedder | SentenceTransformerEmbedder":
    kind = cfg_dense.get("embedder", "hashing")
    if kind == "hashing":
        return HashingEmbedder(dim=cfg_dense.get("dim", 512))
    if kind == "sentence-transformers":
        return SentenceTransformerEmbedder(
            model=cfg_dense.get("model", "BAAI/bge-small-en-v1.5"), device=cfg_dense.get("device"),
            query_prefix=cfg_dense.get("query_prefix"), passage_prefix=cfg_dense.get("passage_prefix"),
            max_seq_length=cfg_dense.get("max_seq_length", 512))
    raise ValueError(f"unknown embedder {kind!r}")
