"""Document chunking with metadata preservation.

Two strategies:

* ``recursive`` - split into sentences (falling back to lines, then words for oversized
  sentences) so that every unit fits, then greedily merge units up to ``size`` tokens. Overlap is realised at unit
  (sentence) granularity: trailing units of the previous chunk whose total length is
  <= ``overlap`` tokens are re-used at the start of the next chunk.
* ``semantic`` - sentence-level segmentation; a new chunk starts when the embedding of the next
  sentence drifts away from the running chunk centroid (cosine < ``threshold``) or the size
  limit is hit.

"Tokens" are whitespace tokens by default (fast, dependency-free) or sub-word tokens of a
Hugging Face tokenizer when ``chunking.tokenizer`` is set.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Callable, Dict, Iterable, List, Optional

import numpy as np

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Chunk:
    chunk_id: int
    doc_id: str
    chunk_index: int  # position of the chunk within its document
    title: str
    text: str
    char_start: int
    char_end: int
    n_tokens: int

    @property
    def index_text(self) -> str:
        """Text that is indexed / embedded / reranked (title prepended as context)."""
        return f"{self.title}\n{self.text}" if self.title else self.text

    def to_dict(self) -> dict:
        return asdict(self)


def make_token_counter(tokenizer_name: Optional[str] = None) -> Callable[[str], int]:
    if not tokenizer_name:
        return lambda s: len(s.split())
    from transformers import AutoTokenizer  # lazy import

    tok = AutoTokenizer.from_pretrained(tokenizer_name)
    return lambda s: len(tok(s, add_special_tokens=False)["input_ids"])


def _split_units(text: str, size: int, seps: List[str], count: Callable[[str], int]) -> List[str]:
    """Recursively split ``text`` into units of <= ``size`` tokens (separators re-attached)."""
    if not text:
        return []
    if count(text) <= size:
        return [text]
    if not seps:  # hard split on whitespace tokens
        words = re.findall(r"\S+\s*", text)
        out, cur, n = [], [], 0
        for w in words:
            wn = max(count(w), 1)
            if cur and n + wn > size:
                out.append("".join(cur))
                cur, n = [], 0
            cur.append(w)
            n += wn
        if cur:
            out.append("".join(cur))
        return out
    sep, rest = seps[0], seps[1:]
    raw = text.split(sep)
    units = [u + sep for u in raw[:-1]] + [raw[-1]]
    out: List[str] = []
    for u in units:
        if not u:
            continue
        if count(u) > size:
            out.extend(_split_units(u, size, rest, count))
        else:
            out.append(u)
    return out


def _sent_pieces(text: str) -> List[str]:
    """Sentence units; trailing whitespace (incl. paragraph breaks) stays attached to its sentence."""
    units, pos = [], 0
    for m in _SENT_SPLIT.finditer(text):
        units.append(text[pos:m.end()])
        pos = m.end()
    units.append(text[pos:])
    return [u for u in units if u]


def _units(text: str, size: int, count: Callable[[str], int]) -> List[str]:
    """Smallest natural units: sentences; oversized sentences fall back to line, then word splits."""
    out: List[str] = []
    for sent in _sent_pieces(text):
        out.extend([sent] if count(sent) <= size else _split_units(sent, size, ["\n"], count))
    return out


class RecursiveChunker:
    def __init__(self, size: int = 256, overlap: int = 32, count: Callable[[str], int] | None = None):
        if overlap >= size:
            raise ValueError("overlap must be < size")
        self.size, self.overlap = size, overlap
        self.count = count or (lambda s: len(s.split()))

    def split_text(self, text: str) -> List[str]:
        units = _units(text, self.size, self.count)
        return [f[s:e] for f, s, e in self._merge_with_offsets(units)]

    def chunk_document(self, doc_id: str, title: str, text: str, start_id: int = 0) -> List[Chunk]:
        units = _units(text, self.size, self.count)
        return _units_to_chunks(self._merge_with_offsets(units), doc_id, title, start_id, self.count)

    def _merge_with_offsets(self, units: List[str]) -> List[tuple]:
        """Same as _merge but tracks char offsets of each chunk in the original text."""
        offsets, pos = [], 0
        for u in units:
            offsets.append((pos, pos + len(u)))
            pos += len(u)
        chunks, cur_idx, cur_n = [], [], 0
        for i, u in enumerate(units):
            n = self.count(u)
            if cur_idx and cur_n + n > self.size:
                chunks.append((offsets[cur_idx[0]][0], offsets[cur_idx[-1]][1]))
                keep, kn = [], 0
                for j in reversed(cur_idx):
                    pn = self.count(units[j])
                    if kn + pn > self.overlap or kn + pn + n > self.size:
                        break
                    keep.insert(0, j)
                    kn += pn
                cur_idx, cur_n = keep, kn
            cur_idx.append(i)
            cur_n += n
        if cur_idx:
            chunks.append((offsets[cur_idx[0]][0], offsets[cur_idx[-1]][1]))
        full = "".join(units)
        return [(full, s, e) for s, e in chunks]


def _units_to_chunks(spans: List[tuple], doc_id: str, title: str, start_id: int,
                     count: Callable[[str], int]) -> List[Chunk]:
    out = []
    for k, (full, s, e) in enumerate(spans):
        t = full[s:e]
        if not t.strip():
            continue
        out.append(Chunk(start_id + len(out), doc_id, k, title, t, s, e, count(t)))
    return out


class SemanticChunker:
    """Sentence-level semantic chunker using any embedder with ``encode_passages``."""

    def __init__(self, embedder, size: int = 256, overlap: int = 32, threshold: float = 0.35,
                 count: Callable[[str], int] | None = None):
        self.embedder, self.size, self.overlap, self.threshold = embedder, size, overlap, threshold
        self.count = count or (lambda s: len(s.split()))

    def chunk_document(self, doc_id: str, title: str, text: str, start_id: int = 0) -> List[Chunk]:
        # sentence spans with original whitespace
        spans, pos = [], 0
        for m in _SENT_SPLIT.finditer(text):
            spans.append((pos, m.end()))
            pos = m.end()
        spans.append((pos, len(text)))
        spans = [(s, e) for s, e in spans if text[s:e].strip()]
        if not spans:
            return []
        sents = [text[s:e] for s, e in spans]
        embs = self.embedder.encode_passages(sents)
        groups: List[List[int]] = []
        cur: List[int] = []
        cur_n, centroid = 0, None
        for i, s in enumerate(sents):
            n = self.count(s)
            drift = centroid is not None and float(embs[i] @ (centroid / (np.linalg.norm(centroid) + 1e-9))) < self.threshold
            if cur and (cur_n + n > self.size or drift):
                groups.append(cur)
                keep, kn = [], 0
                for j in reversed(cur):
                    pn = self.count(sents[j])
                    if kn + pn > self.overlap or kn + pn + n > self.size:
                        break
                    keep.insert(0, j)
                    kn += pn
                cur, cur_n = keep, kn
                centroid = embs[cur].sum(0) if cur else None
            cur.append(i)
            cur_n += n
            centroid = embs[i].copy() if centroid is None else centroid + embs[i]
        if cur:
            groups.append(cur)
        spans_out = [(text, spans[g[0]][0], spans[g[-1]][1]) for g in groups]
        return _units_to_chunks(spans_out, doc_id, title, start_id, self.count)


def chunk_corpus(corpus: Dict[str, Dict[str, str]], chunker, doc_ids: Iterable[str] | None = None) -> List[Chunk]:
    chunks: List[Chunk] = []
    for did in (doc_ids if doc_ids is not None else sorted(corpus)):
        d = corpus[did]
        chunks.extend(chunker.chunk_document(did, d.get("title", ""), d.get("text", ""), start_id=len(chunks)))
    return chunks
