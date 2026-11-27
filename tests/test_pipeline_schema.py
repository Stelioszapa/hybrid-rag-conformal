import json
import math

import numpy as np

from src import workflow as W
from src.conformal.scores import FEATURE_NAMES
from src.data.splits import SPLITS
from src.pipeline import STAGES, SYSTEMS

REQUIRED = {"qid": str, "split": str, "question": str, "answerable": bool, "gold_docs": list, "rankings": dict,
            "context": list, "answer": str, "mean_token_entropy": float, "p_entail": float, "features": list,
            "good": bool, "evidence_hit": bool, "gold_in_candidates": bool, "timings_ms": dict, "cited_idx": list,
            "nli_probs": list, "nli_faithfulness": float}


def test_record_schema(cfg_run):
    for split in SPLITS:
        recs = W.load_records(cfg_run, split)
        assert recs
        for r in recs[:50]:
            for key, typ in REQUIRED.items():
                assert key in r and isinstance(r[key], typ), (key, r.get(key))
            assert set(SYSTEMS) <= set(r["rankings"])
            assert len(r["features"]) == len(FEATURE_NAMES) and all(0.0 <= f <= 1.0 for f in r["features"])
            assert set(STAGES) >= set(r["timings_ms"]) and all(v >= 0 for v in r["timings_ms"].values())
            assert len(r["context"]) <= 5
            assert r["good"] == (r["answerable"] and r["evidence_hit"])


def test_unanswerable_queries_have_no_gold_and_are_never_good(cfg_run):
    recs = [r for s in SPLITS for r in W.load_records(cfg_run, s)]
    unans = [r for r in recs if not r["answerable"]]
    assert unans and all(r["gold_docs"] == [] and not r["good"] for r in unans)
    assert 0.15 < len(unans) / len(recs) < 0.25


def test_rerank_stage_keeps_at_most_k_candidates(cfg_run):
    r = W.load_records(cfg_run, "test")[0]
    assert len(r["rankings"]["hybrid_rerank"]) <= 100


def test_metrics_json_schema_and_ranges(run_dir):
    m = json.loads((run_dir / "metrics.json").read_text())
    assert {"retrieval", "abstention", "resplit", "generation", "errors", "latency_ms", "footprint"} <= set(m)
    for sys_, row in m["retrieval"]["table"].items():
        for metric in ("ndcg@10", "mrr@10", "recall@10", "recall@100"):
            ci = row[metric]
            assert 0 <= ci["lo"] <= ci["mean"] <= ci["hi"] <= 1 + 1e-9
    for mode in ("far", "coverage", "risk"):
        for a_key, row in m["abstention"]["conformal"][mode].items():
            assert 0 <= row["answer_rate"] <= 1 and "target_met" in row and "threshold" in row
    for st in STAGES:
        lat = m["latency_ms"][st]
        assert lat["p50"] <= lat["p95"] + 1e-9 <= lat["p99"] + 1e-6
    assert (run_dir / "REPORT.md").read_text().startswith("# Results")
    assert (run_dir / "risk_coverage.png").stat().st_size > 1000


def test_far_guarantee_holds_in_resplit_experiment(run_dir):
    m = json.loads((run_dir / "metrics.json").read_text())
    for key, v in m["resplit"]["results"].items():
        mode, alpha = key.split("@")
        if mode == "far":
            assert v["mean_far_bad"] <= float(alpha) + 0.03  # 15 trials: allow Monte-Carlo slack
        if mode == "coverage":
            assert v["mean_coverage_good"] >= 1 - float(alpha) - 0.03


def test_calibration_artifact_roundtrip(cfg_run):
    scorer, platt, abst = W.load_calibration(cfg_run)
    assert math.isclose(scorer.weights.sum(), 1.0) and set(abst) == {"far", "coverage", "risk"}
    assert set(abst["far"]) == {"0.05", "0.10", "0.15"}
    assert np.isfinite(platt.a)


def test_pipeline_is_deterministic(cfg_run, prepared):
    _, ds, info = prepared
    from src.indexing.build import load_index
    from src.pipeline import RAGPipeline

    pipe = RAGPipeline(cfg_run, load_index(cfg_run, cfg_run.output_dir + "/index"))
    q = info.qids("test")[0]
    a = pipe.run_query(q, ds.queries[q], "test", [], True)
    b = pipe.run_query(q, ds.queries[q], "test", [], True)
    assert a["features"] == b["features"] and a["answer"] == b["answer"] and a["rankings"] == b["rankings"]


def test_strip_citations_and_prompt():
    from src.generation.generator import build_prompt, parse_citations, strip_citations

    assert strip_citations("[3]") == "" and strip_citations("It works [1][2] well.") == "It works well."
    assert parse_citations("x [2] y [9]", 3) == [1]
    p = build_prompt("Is X true?", ["alpha", "beta"])
    assert "[1] alpha" in p and "Is X true?" in p and "Cite passages" not in p
