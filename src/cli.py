"""Command-line entry point.

    python -m src.cli all       --config configs/synthetic.yaml
    python -m src.cli prepare   --config configs/scifact_50k.yaml
    python -m src.cli tune      --config ...           # validation-only chunk-size / fusion tuning
    python -m src.cli index     --config ...
    python -m src.cli run       --config ... [--limit N]
    python -m src.cli calibrate --config ...
    python -m src.cli evaluate  --config ...
    python -m src.cli ask       --config ... --alpha 0.10 --mode far "What is ...?"

Override any key with ``--set a.b=c`` (repeatable).
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from . import workflow as W
from .pipeline import RAGPipeline
from .utils import load_config, set_seed


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="hybridrag", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["prepare", "tune", "index", "run", "calibrate", "evaluate", "all", "ask"])
    p.add_argument("question", nargs="?", help="question text (ask)")
    p.add_argument("--config", "-c", required=True)
    p.add_argument("--set", "-s", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--limit", type=int, default=None, help="max queries per split (debug)")
    p.add_argument("--alpha", type=float, default=0.10)
    p.add_argument("--mode", default="far", choices=["far", "coverage", "risk"])
    return p


def main(argv=None) -> int:
    a = _parser().parse_args(argv)
    cfg = load_config(a.config, a.set)
    set_seed(cfg.seed)
    if a.command == "all":
        W.run_all(cfg, a.limit)
        return 0
    if a.command == "calibrate":
        W.calibrate(cfg)
        return 0
    if a.command == "evaluate":
        W.evaluate(cfg)
        return 0
    ds, info = W.prepare(cfg)
    if a.command == "prepare":
        return 0
    if a.command == "tune":
        W.tune(cfg, ds, info)
        return 0
    W.maybe_apply_tuned(cfg)
    bundle = W.index(cfg, ds, force=a.command == "index")
    if a.command == "index":
        return 0
    if a.command == "run":
        W.run(cfg, ds, info, bundle, a.limit)
        return 0
    if a.command == "ask":
        if not a.question:
            print("ask needs a question", file=sys.stderr)
            return 2
        scorer, _, abst = W.load_calibration(cfg)
        ab = abst[a.mode][f"{a.alpha:.2f}"]
        rec = RAGPipeline(cfg, bundle).run_query("adhoc", a.question, "test", [], True)
        s = float(scorer(np.array([rec["features"]]))[0])
        answered = bool(ab.accept([s])[0])
        print(json.dumps({"question": a.question, "score": s, "threshold": ab.threshold, "decision":
                          "ANSWER" if answered else "ABSTAIN", "answer": rec["answer"] if answered else None,
                          "citations": [rec["context"][i]["doc_id"] for i in rec["cited_idx"]],
                          "timings_ms": rec["timings_ms"]}, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
