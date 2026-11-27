"""Deterministic query-level data splits and unanswerable stress-test injection."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict

import numpy as np

from .loaders import Dataset

SPLITS = ("val", "cal", "test")


class LeakageError(ValueError):
    """Raised when an operation uses a forbidden split or data crosses split boundaries."""


@dataclass
class SplitInfo:
    assignment: Dict[str, str]
    unanswerable: set[str] = field(default_factory=set)
    removed_docs: set[str] = field(default_factory=set)

    def qids(self, split: str) -> list[str]:
        if split not in SPLITS:
            raise ValueError(f"Unknown split {split!r}; expected one of {SPLITS}")
        return [qid for qid, assigned in self.assignment.items() if assigned == split]

    def to_json(self) -> dict:
        result = asdict(self)
        result["unanswerable"] = sorted(self.unanswerable)
        result["removed_docs"] = sorted(self.removed_docs)
        return result


def require_split(actual_records, expected: str, operation: str = "operation") -> None:
    """Require a split name or records carrying exactly the expected split tag."""
    if expected not in SPLITS:
        raise ValueError(f"Unknown expected split {expected!r}; expected one of {SPLITS}")
    if isinstance(actual_records, str):
        actual = actual_records
        valid = actual == expected
    else:
        records = list(actual_records)
        actual = {record.get("split") for record in records}
        valid = actual == {expected}
    if not valid:
        raise LeakageError(f"{operation} requires only the {expected!r} split; received {actual!r}")


def _normalise_query(query: str) -> str:
    return " ".join(query.casefold().split())


def _query_groups(ds: Dataset) -> list[list[str]]:
    by_text: dict[str, list[str]] = {}
    for qid, query in ds.queries.items():
        by_text.setdefault(_normalise_query(query), []).append(qid)
    return list(by_text.values())


def _group_docs(ds: Dataset, qids: list[str]) -> set[str]:
    return set().union(*(ds.positives(qid) for qid in qids))


def make_splits(
    ds: Dataset,
    fractions: Dict[str, float] | None = None,
    unanswerable_frac: float = 0.2,
    seed: int = 13,
) -> SplitInfo:
    fractions = fractions or {"val": 0.2, "cal": 0.4, "test": 0.4}
    if set(fractions) != set(SPLITS):
        raise ValueError(f"fractions must define exactly {SPLITS}")
    weights = np.asarray([float(fractions[split]) for split in SPLITS])
    if not np.all(np.isfinite(weights)) or np.any(weights < 0) or not np.isclose(weights.sum(), 1.0):
        raise ValueError("split fractions must be finite, non-negative, and sum to 1")
    if not 0.0 <= unanswerable_frac <= 1.0:
        raise ValueError("unanswerable_frac must be between 0 and 1")
    if not ds.queries:
        raise ValueError("cannot split a dataset with no queries")

    groups = _query_groups(ds)
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    target_counts = weights * len(ds.queries)
    current_counts = np.zeros(len(SPLITS), dtype=float)
    group_split: dict[str, str] = {}
    for group in groups:
        idx = int(np.argmax(target_counts - current_counts))
        split = SPLITS[idx]
        for qid in group:
            group_split[qid] = split
        current_counts[idx] += len(group)

    assignment = {qid: group_split[qid] for qid in ds.queries}
    groups_by_split = {
        split: [group for group in groups if group_split[group[0]] == split]
        for split in SPLITS
    }

    # A query group is eligible only when deleting all of its evidence cannot affect another
    # distinct query group. This preserves ground truth for every answerable query.
    docs_by_group = {id(group): _group_docs(ds, group) for group in groups}
    doc_group_count: dict[str, int] = {}
    for docs in docs_by_group.values():
        for doc_id in docs:
            doc_group_count[doc_id] = doc_group_count.get(doc_id, 0) + 1

    unanswerable: set[str] = set()
    injection_rng = np.random.default_rng(seed ^ 0x5EED)
    for split in SPLITS:
        candidates = [
            group for group in groups_by_split[split]
            if docs_by_group[id(group)] and all(doc_group_count[d] == 1 for d in docs_by_group[id(group)])
        ]
        injection_rng.shuffle(candidates)
        target = int(round(sum(assignment[qid] == split for qid in assignment) * unanswerable_frac))
        selected = 0
        for group in candidates:
            if selected >= target:
                break
            unanswerable.update(group)
            selected += len(group)

    removed_docs = set().union(*(_group_docs(ds, [qid]) for qid in unanswerable)) if unanswerable else set()
    return SplitInfo(assignment, unanswerable, removed_docs)


def apply_splits(ds: Dataset, info: SplitInfo) -> Dataset:
    missing = set(ds.queries) - set(info.assignment)
    extra = set(info.assignment) - set(ds.queries)
    if missing or extra:
        raise LeakageError(f"split assignment does not match queries (missing={sorted(missing)[:5]}, extra={sorted(extra)[:5]})")
    if not info.unanswerable <= set(ds.queries):
        raise LeakageError("unanswerable set contains unknown query ids")
    removed = set().union(*(ds.positives(qid) for qid in info.unanswerable)) if info.unanswerable else set()
    corpus = {doc_id: doc for doc_id, doc in ds.corpus.items() if doc_id not in removed}
    qrels = {
        qid: {} if qid in info.unanswerable else dict(ds.qrels.get(qid, {}))
        for qid in ds.queries
    }
    applied = Dataset(corpus, dict(ds.queries), qrels)
    info.removed_docs = removed
    assert_no_leakage(ds, info, applied)
    return applied


def assert_no_leakage(ds: Dataset, info: SplitInfo, applied: Dataset | None = None) -> None:
    if set(info.assignment) != set(ds.queries):
        raise LeakageError("every query must have exactly one split assignment")
    if not info.unanswerable <= set(ds.queries):
        raise LeakageError("unanswerable set contains unknown query ids")

    seen: dict[str, str] = {}
    for qid, query in ds.queries.items():
        key = _normalise_query(query)
        split = info.assignment[qid]
        if split not in SPLITS:
            raise LeakageError(f"query {qid!r} has invalid split {split!r}")
        previous = seen.setdefault(key, split)
        if previous != split:
            raise LeakageError("identical query text appears in more than one split")

    if applied is None:
        return
    removed = set().union(*(ds.positives(qid) for qid in info.unanswerable)) if info.unanswerable else set()
    if removed & set(applied.corpus):
        raise LeakageError("evidence for unanswerable queries remains in the applied corpus")
    for qid in ds.queries:
        if qid in info.unanswerable:
            if applied.qrels.get(qid):
                raise LeakageError(f"unanswerable query {qid!r} still has positive qrels")
        elif not ds.positives(qid) <= set(applied.corpus):
            raise LeakageError(f"answerable query {qid!r} lost relevant evidence")
