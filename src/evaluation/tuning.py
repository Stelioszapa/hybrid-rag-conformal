"""Validation-only tuning of chunk size and fusion hyper-parameters.

ONLY queries of the ``val`` split are used. The function signature takes the split info and
re-asserts it, so calibration / test queries can never influence these choices.
"""
from __future__ import annotations

import copy
from typing import Dict, List, Sequence

import numpy as np

from ..data.loaders import Dataset
from ..data.splits import SplitInfo, require_split
from ..indexing.build import build_index
from ..retrieval.hybrid import HybridRetriever, doc_ranking
from ..utils import Cfg, get_logger
from . import metrics as M

log = get_logger(__name__)


def tune_retrieval(cfg, ds: Dataset, info: SplitInfo, split: str = "val", sizes: Sequence[int] = (256, 512),
                   rrf_ks: Sequence[int] = (20, 60, 100), alphas: Sequence[float] = (0.3, 0.5, 0.7)) -> Dict:
    require_split(split, "val", "tune_retrieval")
    qids = [q for q in info.qids("val") if q not in info.unanswerable]
    rows: List[Dict] = []
    for size in sizes:
        c = Cfg(copy.deepcopy(dict(cfg)))
        c["chunking"]["size"] = int(size)
        c["chunking"]["overlap"] = max(int(size) // 8, 1)
        bundle = build_index(c, ds.corpus)
        ret = HybridRetriever(bundle, c.retrieval)
        cache = {q: (ret.sparse(ds.queries[q]), ret.dense(ds.queries[q])) for q in qids}
        n_chunks = len(bundle.chunks)
        mb = (bundle.stats["bm25_bytes"] + bundle.stats["dense_bytes"]) / 2 ** 20

        def score(rank_fn):
            nd, rc = [], []
            for q in qids:
                sp, de = cache[q]
                rk = doc_ranking(rank_fn(sp, de), bundle)
                rel = {d: 1 for d in ds.positives(q)}
                nd.append(M.ndcg_at_k(rk, rel, 10))
                rc.append(M.recall_at_k(rk, rel, 50))
            return float(np.nanmean(nd)), float(np.nanmean(rc))

        for k in rrf_ks:
            ret.rrf_k = k
            nd, rc = score(lambda s, d: ret.fuse_rrf(s, d))
            rows.append({"chunk_size": size, "fusion": "rrf", "rrf_k": k, "linear_alpha": None,
                         "val_ndcg@10": nd, "val_recall@50": rc, "n_chunks": n_chunks, "index_mb": mb})
        for a in alphas:
            ret.alpha = a
            nd, rc = score(lambda s, d: ret.fuse_linear(s, d))
            rows.append({"chunk_size": size, "fusion": "linear", "rrf_k": None, "linear_alpha": a,
                         "val_ndcg@10": nd, "val_recall@50": rc, "n_chunks": n_chunks, "index_mb": mb})
    best = max(rows, key=lambda r: (round(r["val_ndcg@10"], 6), -r["index_mb"]))
    log.info("tuning (val only) picked %s", best)
    return {"n_val_queries": len(qids), "grid": rows, "best": best}


def apply_tuned(cfg, tuned: Dict) -> None:
    b = tuned["best"]
    cfg.chunking["size"] = int(b["chunk_size"])
    cfg.chunking["overlap"] = max(int(b["chunk_size"]) // 8, 1)
    cfg.retrieval["fusion"] = b["fusion"]
    if b["rrf_k"] is not None:
        cfg.retrieval["rrf_k"] = int(b["rrf_k"])
    if b["linear_alpha"] is not None:
        cfg.retrieval["linear_alpha"] = float(b["linear_alpha"])
