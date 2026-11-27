"""Hybrid retrieval: BM25 + dense HNSW fused with RRF and/or weighted linear combination,
followed by optional cross-encoder reranking (k=50 -> k'=5)."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..indexing.build import IndexBundle
from ..utils import StageTimer
from .fusion import linear_fusion, rrf

Hits = List[Tuple[int, float]]  # (chunk_idx, score)


def doc_ranking(hits: Sequence[Tuple[int, float]], bundle: IndexBundle) -> List[str]:
    """Collapse a chunk ranking to a document ranking (max-pooling = first occurrence)."""
    seen, out = set(), []
    for ci, _ in hits:
        d = bundle.chunks[ci].doc_id
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


class HybridRetriever:
    def __init__(self, bundle: IndexBundle, cfg_ret):
        self.b = bundle
        self.k_sparse = cfg_ret.get("k_sparse", 100)
        self.k_dense = cfg_ret.get("k_dense", 100)
        self.fusion = cfg_ret.get("fusion", "rrf")
        self.rrf_k = cfg_ret.get("rrf_k", 60)
        self.rrf_weights = cfg_ret.get("rrf_weights", [1.0, 1.0])
        self.alpha = cfg_ret.get("linear_alpha", 0.5)  # weight of the DENSE list in linear fusion
        self.norm = cfg_ret.get("linear_norm", "minmax")
        self.k_candidates = cfg_ret.get("k", 50)

    def sparse(self, query: str) -> Hits:
        ids, sc = self.b.bm25.search(query, self.k_sparse)
        return [(int(i), float(s)) for i, s in zip(ids, sc)]

    def dense(self, query: str, timer: Optional[StageTimer] = None) -> Hits:
        t = timer or StageTimer()
        with t.stage("dense_encode"):
            q = self.b.embedder.encode_queries([query])
        with t.stage("dense_search"):
            ids, sc = self.b.dense.search(q, self.k_dense)
        return [(int(i), float(s)) for i, s in zip(ids[0], sc[0]) if i >= 0]

    def fuse_rrf(self, sparse: Hits, dense: Hits, top: Optional[int] = None) -> Hits:
        return rrf([[i for i, _ in sparse], [i for i, _ in dense]], self.rrf_k, self.rrf_weights, top)

    def fuse_linear(self, sparse: Hits, dense: Hits, top: Optional[int] = None) -> Hits:
        return linear_fusion([dict(sparse), dict(dense)], [1 - self.alpha, self.alpha], self.norm, top)

    def retrieve(self, query: str, timer: Optional[StageTimer] = None) -> Dict[str, Hits]:
        t = timer or StageTimer()
        with t.stage("bm25"):
            sparse = self.sparse(query)
        dense = self.dense(query, t)
        with t.stage("fusion"):
            f_rrf = self.fuse_rrf(sparse, dense)
            f_lin = self.fuse_linear(sparse, dense)
        return {"bm25": sparse, "dense": dense, "hybrid_rrf": f_rrf, "hybrid_linear": f_lin}

    def candidates(self, fused: Dict[str, Hits]) -> Hits:
        key = "hybrid_rrf" if self.fusion == "rrf" else "hybrid_linear"
        return fused[key][: self.k_candidates]


def rerank(query: str, cands: Hits, bundle: IndexBundle, reranker, k_final: int = 5,
           timer: Optional[StageTimer] = None) -> Tuple[Hits, Hits]:
    """Return (all candidates re-scored & sorted, top-k_final). Scores are cross-encoder logits."""
    t = timer or StageTimer()
    with t.stage("rerank"):
        texts = [bundle.chunks[ci].index_text for ci, _ in cands]
        ce = reranker.score(query, texts)
    order = np.argsort(-ce, kind="stable")
    full = [(cands[i][0], float(ce[i])) for i in order]
    return full, full[:k_final]
