"""Systems benchmarking: per-stage latency percentiles and memory / index footprint."""
from __future__ import annotations

from typing import Dict, Sequence

from ..pipeline import STAGES
from ..utils import latency_stats

MB = 2 ** 20


def model_footprint_mb(obj) -> float | None:
    """Parameter memory (MiB) of a Hugging Face / sentence-transformers wrapper, else None."""
    for attr in ("model", None):
        m = getattr(obj, attr, obj) if attr else obj
        for inner in (m, getattr(m, "model", None), getattr(m, "_first_module", None)):
            if inner is not None and hasattr(inner, "parameters"):
                try:
                    return float(sum(p.numel() * p.element_size() for p in inner.parameters()) / MB)
                except Exception:
                    continue
    return None


def latency_table(records: Sequence[dict], warmup: int = 5) -> Dict[str, Dict[str, float]]:
    """p50/p95/p99 (ms) per stage and for the cumulative stages. ``warmup`` first queries are dropped."""
    recs = list(records)[warmup:] if len(records) > warmup + 10 else list(records)
    table = {s: latency_stats([r["timings_ms"].get(s, 0.0) for r in recs]) for s in STAGES}
    table["retrieval (bm25+dense+fusion)"] = latency_stats(
        [sum(r["timings_ms"].get(s, 0.0) for s in ("bm25", "dense_encode", "dense_search", "fusion")) for r in recs])
    table["end_to_end"] = latency_stats([sum(r["timings_ms"].values()) for r in recs])
    return table


def footprint_table(index_stats: Dict[str, float], pipe=None) -> Dict[str, float]:
    out = {
        "n_docs": index_stats.get("n_docs"), "n_chunks": index_stats.get("n_chunks"),
        "bm25_index_mb": index_stats.get("bm25_bytes", 0) / MB,
        "dense_index_mb": index_stats.get("dense_bytes", 0) / MB,
        "raw_embeddings_mb": index_stats.get("embeddings_bytes", 0) / MB,
        "index_disk_mb": index_stats.get("disk_bytes", 0) / MB,
        "index_build_rss_delta_mb": index_stats.get("rss_delta_mb"),
        "dense_backend": index_stats.get("dense_backend"),
        "build_s": {k: index_stats.get(k) for k in ("chunking_s", "bm25_build_s", "embed_s", "hnsw_build_s")},
    }
    if pipe is not None:
        out["model_mb"] = {"reranker": model_footprint_mb(pipe.reranker), "generator": model_footprint_mb(pipe.generator),
                           "nli": model_footprint_mb(pipe.nli),
                           "embedder": model_footprint_mb(pipe.bundle.embedder)}
    return out
