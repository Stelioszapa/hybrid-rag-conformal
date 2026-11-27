"""Stage orchestration: prepare -> (tune) -> index -> run -> calibrate -> evaluate -> report.

Artifacts live under ``cfg.output_dir``:

    splits.json            query splits, unanswerable set, removed docs
    tuned.json             validation-only tuning result (optional)
    index/                 chunks.jsonl, bm25.pkl, dense.faiss, meta.json
    records_{split}.jsonl  per-query pipeline records (rankings, answer, signals, timings)
    calibration.json       score weights (fit on val), Platt map (val), thresholds (cal)
    metrics.json, REPORT.md, risk_coverage.png
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from .conformal.calibration import Abstainer, calibrate_all
from .conformal.scores import CompositeScorer, PlattCalibrator, fit_weights
from .data.loaders import Dataset, load_dataset
from .data.splits import SPLITS, SplitInfo, apply_splits, assert_no_leakage, make_splits, require_split
from .evaluation import benchmark as B
from .evaluation import evaluate as E
from .evaluation.report import render_report, risk_coverage_plot
from .evaluation.tuning import apply_tuned, tune_retrieval
from .indexing.build import build_index, load_index
from .pipeline import RAGPipeline, run_split
from .utils import get_logger, read_json, read_jsonl, set_seed, write_json, write_jsonl

log = get_logger(__name__)


def out_dir(cfg) -> Path:
    p = Path(cfg.output_dir)
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------------------- prepare
def prepare(cfg) -> Tuple[Dataset, SplitInfo]:
    set_seed(cfg.seed)
    ds = load_dataset(cfg)
    sp = cfg.split
    info = make_splits(ds, {s: sp[s] for s in SPLITS}, sp.get("unanswerable_frac", 0.2), cfg.seed)
    applied = apply_splits(ds, info)
    assert_no_leakage(ds, info, applied)
    write_json(out_dir(cfg) / "splits.json", {**info.to_json(), "n_docs": len(applied.corpus),
                                              "n_queries": len(applied.queries)})
    log.info("prepared: %d docs, %d queries (%s)", len(applied.corpus), len(applied.queries),
             {s: len(info.qids(s)) for s in SPLITS})
    return applied, info


# ------------------------------------------------------------------------------ tune
def tune(cfg, ds: Dataset, info: SplitInfo) -> Dict:
    t = cfg.get("tuning", {})
    res = tune_retrieval(cfg, ds, info, "val", t.get("chunk_sizes", [256, 512]), t.get("rrf_k", [20, 60, 100]),
                         t.get("linear_alpha", [0.3, 0.5, 0.7]))
    write_json(out_dir(cfg) / "tuned.json", res)
    return res


def maybe_apply_tuned(cfg) -> None:
    f = out_dir(cfg) / "tuned.json"
    if f.exists() and cfg.get("tuning", {}).get("apply", True):
        apply_tuned(cfg, read_json(f))


# ----------------------------------------------------------------------------- index
def index(cfg, ds: Dataset, force: bool = False):
    d = out_dir(cfg) / "index"
    if (d / "meta.json").exists() and not force:
        return load_index(cfg, d)
    return build_index(cfg, ds.corpus, d)


# -------------------------------------------------------------------------------- run
def run(cfg, ds: Dataset, info: SplitInfo, bundle, limit: int | None = None) -> RAGPipeline:
    pipe = RAGPipeline(cfg, bundle)
    o = out_dir(cfg)
    for split in SPLITS:
        recs = run_split(pipe, ds, info, split, limit, progress=cfg.get("progress", True))
        write_jsonl(o / f"records_{split}.jsonl", recs)
    write_json(o / "footprint.json", B.footprint_table(bundle.stats, pipe))
    return pipe


def load_records(cfg, split: str) -> List[dict]:
    return read_jsonl(out_dir(cfg) / f"records_{split}.jsonl")


# ------------------------------------------------------------------------- calibrate
def calibrate(cfg) -> Dict:
    """Weights + Platt on VAL; conformal thresholds on CAL. TEST is never read."""
    val, cal = load_records(cfg, "val"), load_records(cfg, "cal")
    require_split(val, "val", "score-weight fitting")
    c = cfg.conformal
    active = [True, True, True, True, any(r["consistency"] is not None for r in val)]
    F = np.array([r["features"] for r in val], float)
    good = np.array([r["good"] for r in val], bool)
    scorer = fit_weights(F, ~good, c.get("l2", 1e-2), active) if c.get("weights", "learned") == "learned" \
        else CompositeScorer.equal(active)
    platt = PlattCalibrator().fit(scorer(F), good)
    abst = calibrate_all(cal, scorer, c.alphas, c.get("modes", ["far", "coverage", "risk"]), c.get("delta", 0.1))
    art = {"scorer": scorer.to_dict(), "platt": {"a": platt.a, "b": platt.b},
           "abstainers": {m: {a: ab.to_dict() for a, ab in per.items()} for m, per in abst.items()},
           "n_val": len(val), "n_cal": len(cal)}
    write_json(out_dir(cfg) / "calibration.json", art)
    log.info("calibrated: weights=%s", scorer.to_dict())
    return art


def load_calibration(cfg):
    art = read_json(out_dir(cfg) / "calibration.json")
    scorer = CompositeScorer.from_dict(art["scorer"])
    platt = PlattCalibrator(art["platt"]["a"], art["platt"]["b"])
    abst = {m: {a: Abstainer(**d) for a, d in per.items()} for m, per in art["abstainers"].items()}
    return scorer, platt, abst


# ------------------------------------------------------------------------- evaluate
def evaluate(cfg) -> Dict:
    o = out_dir(cfg)
    test, cal = load_records(cfg, "test"), load_records(cfg, "cal")
    scorer, platt, abst = load_calibration(cfg)
    ev = cfg.evaluation
    nb, ci, seed = ev.get("bootstrap", {}).get("n", 1000), ev.get("bootstrap", {}).get("ci", 0.95), cfg.seed
    require_split(test, "test", "evaluate")
    ref_mode = cfg.conformal.get("report_mode", "far")
    ref = abst[ref_mode].get("0.10") or next(iter(abst[ref_mode].values()))
    metrics = {
        "retrieval": E.retrieval_eval(test, ev.get("ks", [1, 5, 10, 20, 50, 100]), nb, ci, seed),
        "abstention": E.abstention_eval(test, scorer, platt, abst, nb, ci, seed),
        "resplit": E.resplit_experiment(cal + test, scorer, len(cal), cfg.conformal.alphas,
                                        cfg.conformal.get("delta", 0.1), ev.get("resplit_trials", 200), seed),
        "generation": E.generation_eval(test, scorer, abst, nb, ci, seed),
        "errors": E.error_analysis(test, scorer, ref),
        "latency_ms": B.latency_table(test, ev.get("latency_warmup", 5)),
        "footprint": read_json(o / "footprint.json") if (o / "footprint.json").exists() else {},
        "scorer_weights": scorer.to_dict(),
        "splits": {s: len(load_records(cfg, s)) for s in SPLITS},
    }
    write_json(o / "metrics.json", metrics)
    risk_coverage_plot(test, scorer, abst, o / "risk_coverage.png")
    (o / "REPORT.md").write_text(render_report(cfg, metrics), encoding="utf-8")
    log.info("wrote %s", o / "REPORT.md")
    return metrics


def run_all(cfg, limit: int | None = None) -> Dict:
    ds, info = prepare(cfg)
    if cfg.get("tuning", {}).get("enabled", False):
        tune(cfg, ds, info)
    maybe_apply_tuned(cfg)
    bundle = index(cfg, ds, force=True)
    run(cfg, ds, info, bundle, limit)
    calibrate(cfg)
    return evaluate(cfg)
