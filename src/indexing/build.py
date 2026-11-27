"""Build / persist / load the dual index (BM25 + dense HNSW) over chunked documents."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

from ..utils import get_logger, read_json, read_jsonl, rss_mb, write_json, write_jsonl
from .bm25 import BM25Index
from .chunking import Chunk, RecursiveChunker, SemanticChunker, chunk_corpus, make_token_counter
from .dense import DenseIndex
from .embedders import make_embedder

log = get_logger(__name__)


@dataclass
class IndexBundle:
    chunks: List[Chunk]
    bm25: BM25Index
    dense: DenseIndex
    embedder: object
    stats: Dict[str, float]

    @property
    def doc_of_chunk(self) -> np.ndarray:
        return np.array([c.doc_id for c in self.chunks], dtype=object)


def make_chunker(cfg, embedder=None):
    ch = cfg.chunking
    count = make_token_counter(ch.get("tokenizer"))
    if ch.get("strategy", "recursive") == "semantic":
        return SemanticChunker(embedder, ch.get("size", 256), ch.get("overlap", 32),
                               ch.get("semantic_threshold", 0.35), count)
    return RecursiveChunker(ch.get("size", 256), ch.get("overlap", 32), count)


def build_index(cfg, corpus: Dict[str, Dict[str, str]], index_dir: str | Path | None = None) -> IndexBundle:
    """Chunk -> BM25 + embeddings -> HNSW. Records build time and memory/disk footprint."""
    stats: Dict[str, float] = {}
    rss0 = rss_mb()
    embedder = make_embedder(cfg.indexing.dense)
    t0 = time.perf_counter()
    chunks = chunk_corpus(corpus, make_chunker(cfg, embedder))
    stats["chunking_s"] = time.perf_counter() - t0
    stats["n_docs"], stats["n_chunks"] = len(corpus), len(chunks)
    texts = [c.index_text for c in chunks]
    log.info("%d docs -> %d chunks (size=%s overlap=%s)", len(corpus), len(chunks), cfg.chunking.size, cfg.chunking.overlap)

    t0 = time.perf_counter()
    bm = cfg.indexing.bm25
    bm25 = BM25Index(bm.get("k1", 1.2), bm.get("b", 0.75)).build(texts)
    stats["bm25_build_s"] = time.perf_counter() - t0
    stats["bm25_bytes"] = bm25.nbytes

    t0 = time.perf_counter()
    embs = embedder.encode_passages(texts, batch_size=cfg.indexing.dense.get("batch_size", 64))
    stats["embed_s"] = time.perf_counter() - t0
    stats["embeddings_bytes"] = int(embs.nbytes)
    hn = cfg.indexing.dense.get("hnsw", {})
    t0 = time.perf_counter()
    dense = DenseIndex(embs.shape[1], cfg.indexing.dense.get("backend", "hnsw"), hn.get("M", 32),
                       hn.get("ef_construction", 200), hn.get("ef_search", 128)).build(embs)
    stats["hnsw_build_s"] = time.perf_counter() - t0
    stats["dense_bytes"] = dense.nbytes
    stats["dense_backend"] = dense.backend
    stats["dim"] = int(embs.shape[1])
    stats["rss_delta_mb"] = rss_mb() - rss0
    bundle = IndexBundle(chunks, bm25, dense, embedder, stats)
    if index_dir:
        save_index(bundle, index_dir)
    return bundle


def save_index(b: IndexBundle, index_dir: str | Path) -> None:
    d = Path(index_dir)
    d.mkdir(parents=True, exist_ok=True)
    write_jsonl(d / "chunks.jsonl", (c.to_dict() for c in b.chunks))
    b.bm25.save(d / "bm25.pkl")
    b.dense.save(d / "dense.faiss")
    write_json(d / "meta.json", {**b.stats, "dim": b.dense.dim, "backend": b.dense.backend,
                                 "M": b.dense.M, "ef_construction": b.dense.ef_construction,
                                 "ef_search": b.dense.ef_search})
    b.stats["disk_bytes"] = sum(p.stat().st_size for p in d.glob("*") if p.is_file())
    write_json(d / "meta.json", {**b.stats, "dim": b.dense.dim, "backend": b.dense.backend,
                                 "M": b.dense.M, "ef_construction": b.dense.ef_construction,
                                 "ef_search": b.dense.ef_search})


def load_index(cfg, index_dir: str | Path) -> IndexBundle:
    d = Path(index_dir)
    meta = read_json(d / "meta.json")
    chunks = [Chunk(**r) for r in read_jsonl(d / "chunks.jsonl")]
    bm25 = BM25Index.load(d / "bm25.pkl")
    dense = DenseIndex.load(d / "dense.faiss", meta["dim"], meta["backend"], M=meta["M"],
                            ef_construction=meta["ef_construction"], ef_search=meta["ef_search"])
    return IndexBundle(chunks, bm25, dense, make_embedder(cfg.indexing.dense), meta)
