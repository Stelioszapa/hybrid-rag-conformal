import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import workflow as W  # noqa: E402
from src.cli import main  # noqa: E402
from src.utils import load_config  # noqa: E402

SMALL = ["data.synthetic.n_entities=240", "data.synthetic.n_queries=220", "evaluation.bootstrap.n=40",
         "evaluation.resplit_trials=15", "progress=false", "tuning.enabled=false"]


def small_cfg(out: Path, extra=()):
    return load_config(ROOT / "configs" / "default.yaml", SMALL + [f"output_dir={out}"] + list(extra))


@pytest.fixture(scope="session")
def run_dir(tmp_path_factory):
    """Run the whole pipeline once through the real CLI entrypoint."""
    out = tmp_path_factory.mktemp("run")
    argv = ["all", "-c", str(ROOT / "configs" / "default.yaml")]
    for s in SMALL + [f"output_dir={out}"]:
        argv += ["--set", s]
    assert main(argv) == 0
    return out


@pytest.fixture(scope="session")
def cfg_run(run_dir):
    return small_cfg(run_dir)


@pytest.fixture(scope="session")
def prepared(tmp_path_factory):
    cfg = small_cfg(tmp_path_factory.mktemp("prep"))
    ds, info = W.prepare(cfg)
    return cfg, ds, info
