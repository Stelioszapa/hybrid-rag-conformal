"""Dense vector index: FAISS HNSW (inner product on L2-normalised vectors) with an exact NumPy
fallback (``backend: flat``) used for recall checks and when FAISS is unavailable."""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np

try:
    import faiss  # type: ignore

    HAS_FAISS = True
except Exception:  # pragma: no cover
    faiss = None
    HAS_FAISS = False


class DenseIndex:
    def __init__(self, dim: int, backend: str = "hnsw", M: int = 32, ef_construction: int = 200,
                 ef_search: int = 128):
        if backend == "hnsw" and not HAS_FAISS:
            backend = "flat"  # graceful degradation
        self.dim, self.backend = dim, backend
        self.M, self.ef_construction, self.ef_search = M, ef_construction, ef_search
        self.index = None
        self.vectors: np.ndarray | None = None  # only for backend == "flat"

    def build(self, embs: np.ndarray) -> "DenseIndex":
        embs = np.ascontiguousarray(embs, dtype=np.float32)
        if self.backend == "hnsw":
            idx = faiss.IndexHNSWFlat(self.dim, self.M, faiss.METRIC_INNER_PRODUCT)
            idx.hnsw.efConstruction = self.ef_construction
            idx.add(embs)
            idx.hnsw.efSearch = self.ef_search
            self.index = idx
        else:
            self.vectors = embs
        return self

    def search(self, q: np.ndarray, k: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        """``q``: (B x dim). Returns (ids, scores), each (B x k'), -1 ids removed per row by caller."""
        q = np.ascontiguousarray(q, dtype=np.float32)
        if self.backend == "hnsw":
            self.index.hnsw.efSearch = max(self.ef_search, k)
            scores, ids = self.index.search(q, k)
            return ids, scores
        sims = q @ self.vectors.T
        k = min(k, sims.shape[1])
        ids = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        part = np.take_along_axis(sims, ids, axis=1)
        order = np.argsort(-part, axis=1)
        return np.take_along_axis(ids, order, axis=1), np.take_along_axis(part, order, axis=1)

    @property
    def nbytes(self) -> int:
        if self.backend == "hnsw":
            return int(faiss.serialize_index(self.index).nbytes)
        return int(self.vectors.nbytes)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.backend == "hnsw":
            faiss.write_index(self.index, str(path))
        else:
            np.save(str(path) + ".npy", self.vectors)

    @classmethod
    def load(cls, path: str | Path, dim: int, backend: str = "hnsw", **kw) -> "DenseIndex":
        obj = cls(dim, backend, **kw)
        if obj.backend == "hnsw":
            obj.index = faiss.read_index(str(path))
            obj.index.hnsw.efSearch = obj.ef_search
        else:
            obj.vectors = np.load(str(path) + ".npy")
        return obj
