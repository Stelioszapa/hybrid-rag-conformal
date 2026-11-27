import json

from src.cli import main
from src.utils import load_config
from tests.conftest import ROOT, SMALL


def test_config_inheritance_and_dotted_overrides():
    cfg = load_config(ROOT / "configs" / "synthetic.yaml", ["chunking.size=512", "conformal.alphas=[0.2]"])
    assert cfg.name == "synthetic-smoke" and cfg.chunking.size == 512      # child + override
    assert cfg.retrieval.k == 50 and cfg.indexing.bm25.k1 == 1.2            # inherited from default.yaml
    assert cfg.conformal.alphas == [0.2]
    real = load_config(ROOT / "configs" / "scifact_50k.yaml")
    assert real.reranker.backend == "cross-encoder" and real.data.distractors[0]["n_docs"] == 50000


def test_cli_ask_returns_decision_json(run_dir, capsys):
    argv = ["ask", "What is the density of kavuroka?", "-c", str(ROOT / "configs" / "default.yaml"), "--alpha", "0.10"]
    for s in SMALL + [f"output_dir={run_dir}"]:
        argv += ["--set", s]
    assert main(argv) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["decision"] in {"ANSWER", "ABSTAIN"} and 0.0 <= out["score"] <= 1.0
    assert (out["answer"] is None) == (out["decision"] == "ABSTAIN")
    assert set(out["timings_ms"]) <= {"bm25", "dense_encode", "dense_search", "fusion", "rerank", "generation", "nli"}


def test_cli_ask_requires_question(run_dir, capsys):
    argv = ["ask", "-c", str(ROOT / "configs" / "default.yaml")]
    for s in SMALL + [f"output_dir={run_dir}"]:
        argv += ["--set", s]
    assert main(argv) == 2
