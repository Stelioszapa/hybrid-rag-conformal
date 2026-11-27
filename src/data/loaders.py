"""Synthetic and BEIR dataset loading."""
from __future__ import annotations

import csv
import json
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import numpy as np


@dataclass
class Dataset:
    corpus: Dict[str, Dict[str, str]]
    queries: Dict[str, str]
    qrels: Dict[str, Dict[str, int]]

    def positives(self, qid: str) -> set[str]:
        return {doc_id for doc_id, relevance in self.qrels.get(qid, {}).items() if relevance > 0}


def make_synthetic(
    n_entities: int = 600,
    n_queries: int = 400,
    seed: int = 13,
    typo_frac: float = 0.0,
) -> Dataset:
    """Create a small, reproducible retrieval corpus with one known fact per query."""
    if n_entities < 1 or n_queries < 1:
        raise ValueError("n_entities and n_queries must be positive")
    if not 0.0 <= typo_frac <= 1.0:
        raise ValueError("typo_frac must be between 0 and 1")

    rng = np.random.default_rng(seed)
    topics = ("density", "temperature", "velocity", "pressure", "capacity", "duration", "frequency", "distance")
    categories = ("mineral", "plant", "alloy", "compound", "organism", "instrument")
    corpus: Dict[str, Dict[str, str]] = {}
    facts: list[tuple[str, str]] = []
    for i in range(n_entities):
        entity = f"entity{i:05d}"
        topic = topics[i % len(topics)]
        value = f"{rng.integers(10, 999)} {('units', 'grams', 'meters', 'degrees')[i % 4]}"
        category = categories[i % len(categories)]
        title = f"Record for {entity}"
        text = f"The {topic} of {entity} is {value}. This {category} is catalogued in the synthetic reference."
        corpus[f"d{i}"] = {"title": title, "text": text}
        facts.append((entity, topic))

    queries: Dict[str, str] = {}
    qrels: Dict[str, Dict[str, int]] = {}
    for i in range(n_queries):
        entity, topic = facts[i % n_entities]
        qid = f"q{i}"
        query = f"What is the {topic} of {entity}?"
        if rng.random() < typo_frac:
            query = query.replace(topic, f"{topic[:-1]}x")
        queries[qid] = query
        qrels[qid] = {f"d{i % n_entities}": 1}
    return Dataset(corpus, queries, qrels)


def _read_beir_corpus(path: Path) -> Dict[str, Dict[str, str]]:
    corpus: Dict[str, Dict[str, str]] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            corpus[str(row["_id"])] = {
                "title": str(row.get("title") or ""),
                "text": str(row.get("text") or ""),
            }
    return corpus


def _read_beir_queries(path: Path) -> Dict[str, str]:
    queries: Dict[str, str] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            queries[str(row["_id"])] = str(row.get("text") or "")
    return queries


def _read_beir_qrels(directory: Path, splits: list[str]) -> Dict[str, Dict[str, int]]:
    qrels: Dict[str, Dict[str, int]] = {}
    for split in splits:
        path = directory / f"{split}.tsv"
        if not path.is_file():
            raise FileNotFoundError(f"BEIR qrels split not found: {path}")
        with path.open(newline="", encoding="utf-8") as fh:
            rows = csv.DictReader(fh, delimiter="\t")
            for row in rows:
                qid = row.get("query-id") or row.get("query_id")
                doc_id = row.get("corpus-id") or row.get("corpus_id")
                score = row.get("score")
                if qid is None or doc_id is None or score is None:
                    raise ValueError(f"Invalid BEIR qrels row in {path}: {row}")
                qrels.setdefault(str(qid), {})[str(doc_id)] = int(float(score))
    return qrels


def download_beir(name: str, data_dir: str | Path = "data") -> Path:
    """Download and safely extract one official BEIR dataset archive."""
    if not name or Path(name).name != name:
        raise ValueError(f"Invalid BEIR dataset name: {name!r}")
    root = Path(data_dir)
    target = root / name
    if (target / "corpus.jsonl").is_file():
        return target

    root.mkdir(parents=True, exist_ok=True)
    archive = root / f"{name}.zip"
    url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
    request = urllib.request.Request(url, headers={"User-Agent": "hybrid-rag-conformal/0.1"})
    with urllib.request.urlopen(request, timeout=60) as response, archive.open("wb") as output:
        while chunk := response.read(1024 * 1024):
            output.write(chunk)

    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            member_path = Path(member.filename)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError(f"Unsafe path in BEIR archive: {member.filename}")
        bundle.extractall(root)
    archive.unlink()
    if not (target / "corpus.jsonl").is_file():
        raise FileNotFoundError(f"BEIR archive did not contain {target / 'corpus.jsonl'}")
    return target


def _find_dataset_dir(root: Path, name: str) -> Path:
    for candidate in (root / name, root):
        if (candidate / "corpus.jsonl").is_file():
            return candidate
    raise FileNotFoundError(
        f"BEIR corpus not found for {name!r} under {root}; run `python scripts/download_data.py {name}` first"
    )


def _load_beir(cfg) -> Dataset:
    data_cfg = cfg.data
    root = Path(data_cfg.get("data_dir", "data"))
    name = data_cfg.get("name")
    if not name:
        raise ValueError("data.name is required when data.source is 'beir'")
    dataset_dir = _find_dataset_dir(root, name)
    corpus = _read_beir_corpus(dataset_dir / "corpus.jsonl")
    queries = _read_beir_queries(dataset_dir / "queries.jsonl")
    qrels = _read_beir_qrels(dataset_dir / "qrels", list(data_cfg.get("qrel_splits", ["test"])))

    for distractor in data_cfg.get("distractors", []):
        distractor_name = distractor["name"]
        distractor_dir = _find_dataset_dir(root, distractor_name)
        distractor_corpus = _read_beir_corpus(distractor_dir / "corpus.jsonl")
        count = int(distractor.get("n_docs", len(distractor_corpus)))
        if count < 0:
            raise ValueError("distractor n_docs cannot be negative")
        doc_ids = sorted(distractor_corpus)
        if count < len(doc_ids):
            selected = np.random.default_rng(cfg.seed).choice(doc_ids, size=count, replace=False)
            doc_ids = sorted(str(doc_id) for doc_id in selected)
        for doc_id in doc_ids:
            corpus[f"{distractor_name}:{doc_id}"] = distractor_corpus[doc_id]

    available = {qid: text for qid, text in queries.items() if qid in qrels}
    qrels = {qid: qrels[qid] for qid in available}
    max_queries = data_cfg.get("max_queries")
    if max_queries is not None:
        if int(max_queries) < 1:
            raise ValueError("data.max_queries must be positive")
        selected_qids = sorted(available)[: int(max_queries)]
        available = {qid: available[qid] for qid in selected_qids}
        qrels = {qid: qrels[qid] for qid in selected_qids}
    return Dataset(corpus, available, qrels)


def load_dataset(cfg) -> Dataset:
    source = cfg.data.get("source", "synthetic")
    if source == "synthetic":
        synthetic = cfg.data.get("synthetic", {})
        return make_synthetic(
            n_entities=int(synthetic.get("n_entities", 600)),
            n_queries=int(synthetic.get("n_queries", 400)),
            seed=int(cfg.get("seed", 13)),
            typo_frac=float(synthetic.get("typo_frac", 0.0)),
        )
    if source == "beir":
        return _load_beir(cfg)
    raise ValueError(f"Unknown data source {source!r}; expected 'synthetic' or 'beir'")
