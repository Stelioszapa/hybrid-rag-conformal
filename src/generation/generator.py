"""Answer generators.

Every generator returns a :class:`GenerationResult` carrying uncertainty signals used by the
conformal non-conformity score:

* ``mean_token_entropy`` - mean Shannon entropy (nats) of the next-token distribution over the
  generated tokens (``Seq2SeqGenerator``), or the entropy of the sentence-selection
  distribution (``ExtractiveGenerator``, offline stand-in);
* ``consistency`` - mean token-F1 between the greedy answer and ``n`` sampled answers
  (self-consistency), if enabled.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_TOK = re.compile(r"\w+")
_SENT = re.compile(r"(?<=[.!?])\s+")

PROMPT = ("Read the numbered passages and respond to the question or statement below using only "
          "information from the passages. Write one complete sentence. "
          "If the passages do not contain the answer, reply exactly: unanswerable.\n\n"
          "{passages}\n\nQuestion or statement: {question}\nOne-sentence answer:")


def build_prompt(question: str, passages: Sequence[str], max_words_per_passage: int = 220) -> str:
    ctx = "\n".join(f"[{i + 1}] " + " ".join(p.split()[:max_words_per_passage]) for i, p in enumerate(passages))
    return PROMPT.format(passages=ctx, question=question)


def token_f1(a: str, b: str) -> float:
    ta, tb = _TOK.findall(a.lower()), _TOK.findall(b.lower())
    if not ta or not tb:
        return float(ta == tb)
    common = {}
    for t in ta:
        common[t] = common.get(t, 0) + 1
    overlap = 0
    for t in tb:
        if common.get(t, 0) > 0:
            overlap += 1
            common[t] -= 1
    if overlap == 0:
        return 0.0
    p, r = overlap / len(tb), overlap / len(ta)
    return 2 * p * r / (p + r)


@dataclass
class GenerationResult:
    text: str
    mean_token_entropy: float
    max_token_entropy: float = 0.0
    n_tokens: int = 0
    consistency: Optional[float] = None
    samples: List[str] = field(default_factory=list)
    cited: List[int] = field(default_factory=list)  # 0-based passage indices cited by the generator


_CITE = re.compile(r"\[\d+\]")


def strip_citations(text: str) -> str:
    """Remove ``[n]`` markers so that NLI / entropy / metrics see the answer text only."""
    return re.sub(r"\s+", " ", _CITE.sub(" ", text)).strip()


def parse_citations(text: str, n_passages: int) -> List[int]:
    ids = {int(m) - 1 for m in re.findall(r"\[(\d+)\]", text)}
    return sorted(i for i in ids if 0 <= i < n_passages)


class ExtractiveGenerator:
    """Offline stand-in: returns the context sentence that best overlaps the question."""

    def __init__(self, temperature: float = 0.1, **_):
        self.T = temperature

    def generate(self, question: str, passages: Sequence[str]) -> GenerationResult:
        q = {t for t in _TOK.findall(question.lower()) if t not in ENGLISH_STOP_WORDS}
        sents, owner = [], []
        for pi, p in enumerate(passages):
            for s in _SENT.split(p.replace("\n", " ")):
                if s.strip():
                    sents.append(s.strip())
                    owner.append(pi)
        if not sents or not q:
            return GenerationResult("unanswerable", 1.0, 1.0, 1)
        scores = np.array([len(q & set(_TOK.findall(s.lower()))) / len(q) for s in sents])
        p = np.exp((scores - scores.max()) / self.T)
        p /= p.sum()
        ent = float(-(p * np.log(p + 1e-12)).sum())
        j = int(scores.argmax())
        return GenerationResult(sents[j], ent, ent, len(sents[j].split()), None, [], [owner[j]])


class Seq2SeqGenerator:
    """Hugging Face encoder-decoder (default ``google/flan-t5-base``) with token-entropy and
    optional self-consistency sampling."""

    def __init__(self, model: str = "google/flan-t5-base", max_new_tokens: int = 64,
                 max_input_tokens: int = 1024, device: str | None = None,
                 self_consistency: Optional[dict] = None, **_):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model).to(self.device).eval()
        self.max_new, self.max_in = max_new_tokens, max_input_tokens
        sc = self_consistency or {}
        self.sc_n = int(sc.get("n", 0)) if sc.get("enabled") else 0
        self.sc_temp = float(sc.get("temperature", 0.8))

    def generate(self, question: str, passages: Sequence[str]) -> GenerationResult:
        torch = self.torch
        enc = self.tok(build_prompt(question, passages), return_tensors="pt", truncation=True,
                       max_length=self.max_in).to(self.device)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=self.max_new, do_sample=False, num_beams=1,
                                      return_dict_in_generate=True, output_scores=True)
            ent = []
            for step in out.scores:  # tuple of (1, V) logits
                lp = torch.log_softmax(step[0].float(), dim=-1)
                ent.append(float(-(lp.exp() * lp).sum()))
        raw = self.tok.decode(out.sequences[0], skip_special_tokens=True).strip()
        text = strip_citations(raw) or "unanswerable"  # a bare "[3]" is not an answer
        res = GenerationResult(text, float(np.mean(ent)) if ent else 0.0, float(np.max(ent)) if ent else 0.0,
                               len(ent), None, [], parse_citations(raw, len(passages)))
        if self.sc_n > 0:
            with torch.no_grad():
                samp = self.model.generate(**enc, max_new_tokens=self.max_new, do_sample=True,
                                           temperature=self.sc_temp, num_return_sequences=self.sc_n)
            res.samples = [self.tok.decode(s, skip_special_tokens=True).strip() for s in samp]
            res.consistency = float(np.mean([token_f1(text, s) for s in res.samples]))
        return res


def make_generator(cfg_gen):
    kind = cfg_gen.get("backend", "extractive")
    if kind == "extractive":
        return ExtractiveGenerator()
    if kind == "seq2seq":
        return Seq2SeqGenerator(cfg_gen.get("model", "google/flan-t5-base"), cfg_gen.get("max_new_tokens", 64),
                                cfg_gen.get("max_input_tokens", 1024), cfg_gen.get("device"),
                                cfg_gen.get("self_consistency"))
    raise ValueError(f"unknown generator backend {kind!r}")
