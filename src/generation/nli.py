"""NLI verifier: P(entailment | premise = retrieved passage, hypothesis = generated answer)."""
from __future__ import annotations

import re
from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_TOK = re.compile(r"\w+")


class OverlapNLI:
    """Offline stand-in: fraction of hypothesis content words contained in the premise, squashed
    so that full containment ~ 1 and partial containment is penalised."""

    def entail_probs(self, premises: Sequence[str], hypothesis: str) -> np.ndarray:
        h = {t for t in _TOK.findall(hypothesis.lower()) if t not in ENGLISH_STOP_WORDS}
        if not h:
            return np.zeros(len(premises), dtype=np.float32)
        out = []
        for p in premises:
            c = len(h & set(_TOK.findall(p.lower()))) / len(h)
            out.append(c ** 2)
        return np.asarray(out, dtype=np.float32)


class HFNLI:
    """Sequence-pair NLI classifier from Hugging Face (e.g. ``cross-encoder/nli-deberta-v3-base``
    or ``MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli``). The entailment index is read from
    ``config.id2label``."""

    def __init__(self, model: str = "cross-encoder/nli-deberta-v3-base", batch_size: int = 16,
                 max_length: int = 512, device: str | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForSequenceClassification.from_pretrained(model).to(self.device).eval()
        labels = {int(i): str(l).lower() for i, l in self.model.config.id2label.items()}
        ent = [i for i, l in labels.items() if l.startswith("entail")]
        if len(ent) != 1:
            raise ValueError(f"cannot locate entailment label in {labels}")
        self.ent_idx, self.bs, self.max_len = ent[0], batch_size, max_length

    def entail_probs(self, premises: Sequence[str], hypothesis: str) -> np.ndarray:
        torch, out = self.torch, []
        for i in range(0, len(premises), self.bs):
            enc = self.tok(list(premises[i:i + self.bs]), [hypothesis] * len(premises[i:i + self.bs]),
                           return_tensors="pt", truncation="only_first", padding=True,
                           max_length=self.max_len).to(self.device)
            with torch.no_grad():
                p = torch.softmax(self.model(**enc).logits.float(), dim=-1)[:, self.ent_idx]
            out.extend(p.cpu().numpy().tolist())
        return np.asarray(out, dtype=np.float32)


def make_nli(cfg_nli):
    kind = cfg_nli.get("backend", "overlap")
    if kind == "overlap":
        return OverlapNLI()
    if kind == "hf":
        return HFNLI(cfg_nli.get("model", "cross-encoder/nli-deberta-v3-base"), cfg_nli.get("batch_size", 16),
                     cfg_nli.get("max_length", 512), cfg_nli.get("device"))
    raise ValueError(f"unknown NLI backend {kind!r}")
