"""End-to-end RAG pipeline: hybrid retrieval -> rerank -> generate -> verify -> uncertainty features.

``RAGPipeline.run_query`` returns one self-contained *record* (a JSON-serialisable dict) holding
the rankings of every retrieval system, the context, the answer, all uncertainty signals, the
grounding label and per-stage latencies. Calibration and evaluation consume records only, which
keeps the expensive model stage separate from the cheap statistics stage and makes the split
discipline auditable.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from .conformal.scores import feature_vector
from .data.loaders import Dataset
from .data.splits import SplitInfo
from .generation.citations import attribute_by_nli, citation_precision_recall
from .generation.generator import make_generator
from .generation.nli import make_nli
from .indexing.build import IndexBundle
from .retrieval.hybrid import HybridRetriever, doc_ranking, rerank
from .retrieval.reranker import make_reranker
from .utils import StageTimer, get_logger

log = get_logger(__name__)

SYSTEMS = ["bm25", "dense", "hybrid_rrf", "hybrid_linear", "hybrid_rerank"]
STAGES = ["bm25", "dense_encode", "dense_search", "fusion", "rerank", "generation", "nli"]


class RAGPipeline:
    def __init__(self, cfg, bundle: IndexBundle, reranker=None, generator=None, nli=None):
        self.cfg, self.bundle = cfg, bundle
        self.retriever = HybridRetriever(bundle, cfg.retrieval)
        self.reranker = reranker or make_reranker(cfg.get("reranker", {}))
        self.generator = generator or make_generator(cfg.get("generator", {}))
        self.nli = nli or make_nli(cfg.get("nli", {}))
        self.k_final = cfg.retrieval.get("k_final", 5)
        self.k_rank_store = cfg.retrieval.get("store_ranking_depth", 100)
        self.hyp_mode = cfg.get("nli", {}).get("hypothesis", "answer")
        self.cite_cfg = cfg.get("citations", {})

    # ------------------------------------------------------------------ query
    def run_query(self, qid: str, question: str, split: str, gold_docs: Optional[Sequence[str]] = None,
                  answerable: bool = True) -> Dict:
        gold = set(gold_docs or [])
        t = StageTimer()
        b = self.bundle
        fused = self.retriever.retrieve(question, t)
        rankings = {k: doc_ranking(v, b)[: self.k_rank_store] for k, v in fused.items()}
        cands = self.retriever.candidates(fused)
        full, top = rerank(question, cands, b, self.reranker, self.k_final, t)
        rankings["hybrid_rerank"] = doc_ranking(full, b)[: self.k_rank_store]

        ctx = [b.chunks[ci] for ci, _ in top]
        ctx_texts = [c.index_text for c in ctx]
        with t.stage("generation"):
            gen = self.generator.generate(question, ctx_texts)
        hyp = gen.text if self.hyp_mode == "answer" else f"{question} {gen.text}"
        with t.stage("nli"):
            probs = self.nli.entail_probs(ctx_texts, hyp) if ctx_texts else np.zeros(0)
        p_entail = float(probs.max()) if len(probs) else 0.0

        if self.cite_cfg.get("source", "nli") == "generator" and gen.cited:
            cited_idx = list(gen.cited)
        else:
            cited_idx = attribute_by_nli(probs, self.cite_cfg.get("tau", 0.5))
        r1 = top[0][1] if top else -10.0
        r2 = top[1][1] if len(top) > 1 else None
        feats = feature_vector(r1, r2, gen.mean_token_entropy, p_entail, gen.consistency)

        ctx_docs = [c.doc_id for c in ctx]
        cand_docs = {b.chunks[ci].doc_id for ci, _ in cands}
        evidence_hit = bool(gold & set(ctx_docs))
        cites = citation_precision_recall([ctx_docs[i] for i in cited_idx], ctx_docs, gold)
        faith = float(max((probs[i] for i in cited_idx), default=0.0)) if len(probs) else 0.0
        return {
            "qid": qid, "split": split, "question": question, "answerable": bool(answerable),
            "gold_docs": sorted(gold), "rankings": rankings,
            "context": [{"chunk_id": c.chunk_id, "doc_id": c.doc_id, "title": c.title, "ce_score": float(s),
                         "text": c.text[:400]} for c, (_, s) in zip(ctx, top)],
            "answer": gen.text, "mean_token_entropy": gen.mean_token_entropy, "consistency": gen.consistency,
            "nli_probs": [float(p) for p in probs], "p_entail": p_entail, "cited_idx": cited_idx,
            "citation_precision": cites["precision"], "citation_recall": cites["recall"],
            "nli_faithfulness": faith,
            "r1": float(r1), "r2": None if r2 is None else float(r2), "features": feats,
            "gold_in_candidates": bool(gold & cand_docs), "evidence_hit": evidence_hit,
            "good": bool(answerable and evidence_hit),
            "timings_ms": t.as_dict(),
        }


def run_split(pipe: RAGPipeline, ds: Dataset, info: SplitInfo, split: str, limit: Optional[int] = None,
              progress: bool = True) -> List[Dict]:
    qids = info.qids(split)[: limit or None]
    it = qids
    if progress:
        try:
            from tqdm import tqdm

            it = tqdm(qids, desc=f"run[{split}]")
        except Exception:  # pragma: no cover
            pass
    out = []
    for q in it:
        ans = q not in info.unanswerable
        out.append(pipe.run_query(q, ds.queries[q], split, sorted(ds.positives(q)) if ans else [], ans))
    return out
