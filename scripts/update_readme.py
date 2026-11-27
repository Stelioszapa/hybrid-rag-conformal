"""Inject a generated results/<run>/REPORT.md into README.md between the RESULTS markers.

    python scripts/update_readme.py results/scifact_50k
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def main(run_dir: str) -> None:
    run = Path(run_dir)
    report = (run / "REPORT.md").read_text(encoding="utf-8")
    report = re.sub(r"^# .*\n", "", report, count=1)  # drop title
    report = report.replace("![risk-coverage](risk_coverage.png)", f"![risk-coverage]({run.as_posix()}/risk_coverage.png)")
    report = re.sub(r"^## ", "#### ", report, flags=re.M).replace("\n### ", "\n##### ")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    block = f"{START}\n_Auto-generated from `{run.as_posix()}/REPORT.md` by `scripts/update_readme.py`._\n{report}\n{END}"
    new = re.sub(re.escape(START) + r".*?" + re.escape(END), lambda _: block, readme, flags=re.S)
    (ROOT / "README.md").write_text(new, encoding="utf-8")
    print("README updated from", run)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/synthetic")
