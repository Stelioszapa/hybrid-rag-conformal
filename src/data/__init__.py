"""Dataset loading and leakage-safe query splitting."""

from .loaders import Dataset, load_dataset, make_synthetic
from .splits import SPLITS, LeakageError, SplitInfo, apply_splits, assert_no_leakage, make_splits, require_split

__all__ = [
    "Dataset",
    "LeakageError",
    "SPLITS",
    "SplitInfo",
    "apply_splits",
    "assert_no_leakage",
    "load_dataset",
    "make_splits",
    "make_synthetic",
    "require_split",
]
