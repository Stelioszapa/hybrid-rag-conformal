"""Citation attribution and citation-quality metrics."""
from __future__ import annotations

from typing import Dict, List, Sequence, Set

import numpy as np


def attribute_by_nli(entail_probs: Sequence[float], tau: float = 0.5) -> List[int]:
    """Post-hoc attribution: cite every context passage that entails the answer with p >= tau."""
    p = np.asarray(entail_probs, dtype=float)
    return [int(i) for i in np.flatnonzero(p >= tau)]


def citation_precision_recall(cited_docs: Sequence[str], context_docs: Sequence[str],
                              gold_docs: Set[str]) -> Dict[str, float]:
    """Document-level citation quality.

    * precision = |cited ∩ gold| / |cited|           (NaN if nothing is cited)
    * recall    = |cited ∩ gold| / |gold ∩ context|  (NaN if no gold document is in the context)

    Recall is measured against the gold evidence that was actually *available* to the generator
    so that retrieval misses are not double-counted as citation failures.
    """
    cited, ctx = set(cited_docs), set(context_docs)
    hit = len(cited & gold_docs)
    avail = len(gold_docs & ctx)
    return {
        "precision": hit / len(cited) if cited else float("nan"),
        "recall": hit / avail if avail else float("nan"),
    }
