"""Second-stage rerankers (query, passage) -> relevance logit."""
from __future__ import annotations

import re
from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_TOK = re.compile(r"\w\w+")


def _content_tokens(text: str):
    return [t for t in _TOK.findall(text.lower()) if t not in ENGLISH_STOP_WORDS]


class CrossEncoderReranker:
    """Hugging Face sequence-pair cross-encoder (e.g. BAAI/bge-reranker-base,
    cross-encoder/ms-marco-MiniLM-L-6-v2). Returns RAW LOGITS (no sigmoid) so that the
    conformal features can apply their own, fixed squashing."""

    def __init__(self, model: str = "BAAI/bge-reranker-base", batch_size: int = 32,
                 max_length: int = 512, device: str | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForSequenceClassification.from_pretrained(model).to(self.device).eval()
        self.batch_size, self.max_length = batch_size, max_length

    def score(self, query: str, passages: Sequence[str]) -> np.ndarray:
        if not passages:
            return np.zeros(0, dtype=np.float32)
        out = []
        for i in range(0, len(passages), self.batch_size):
            chunk = list(passages[i:i + self.batch_size])
            enc = self.tok([query] * len(chunk), chunk, return_tensors="pt", truncation="only_second",
                           padding=True, max_length=self.max_length).to(self.device)
            with self.torch.no_grad():
                logits = self.model(**enc).logits.float()
            out.extend((logits[:, 0] if logits.shape[1] == 1 else logits[:, -1]).cpu().numpy().tolist())
        return np.asarray(out, dtype=np.float32)


class LexicalReranker:
    """Offline stand-in: IDF-free exact-match coverage of query content words, plus a bonus for
    adjacent query bigrams. Returns pseudo-logits in roughly [-4, 4]."""

    def score(self, query: str, passages: Sequence[str]) -> np.ndarray:
        q = _content_tokens(query)
        if not q:
            return np.full(len(passages), -4.0, dtype=np.float32)
        qset, qbi = set(q), set(zip(q, q[1:]))
        out = []
        for p in passages:
            toks = _content_tokens(p)
            tset = set(toks)
            cov = len(qset & tset) / len(qset)
            bi = len(qbi & set(zip(toks, toks[1:]))) / max(len(qbi), 1)
            out.append(8.0 * (0.8 * cov + 0.2 * bi) - 4.0)
        return np.asarray(out, dtype=np.float32)


def make_reranker(cfg_rr):
    kind = cfg_rr.get("backend", "lexical")
    if kind == "lexical":
        return LexicalReranker()
    if kind == "cross-encoder":
        return CrossEncoderReranker(cfg_rr.get("model", "BAAI/bge-reranker-base"), cfg_rr.get("batch_size", 32),
                                    cfg_rr.get("max_length", 512), cfg_rr.get("device"))
    raise ValueError(f"unknown reranker backend {kind!r}")
