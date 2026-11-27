"""Pre-download BEIR datasets (SciFact + TREC-COVID distractors by default).

    python scripts/download_data.py scifact trec-covid
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.loaders import download_beir  # noqa: E402

if __name__ == "__main__":
    for name in sys.argv[1:] or ["scifact", "trec-covid"]:
        print(download_beir(name, "data"))
