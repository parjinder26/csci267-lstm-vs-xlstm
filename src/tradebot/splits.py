"""Chronological splits and windowing. Nothing here shuffles across time."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Split:
    train: slice
    val: slice
    test: slice


def chronological_split(n: int, train: float, val: float) -> Split:
    a = int(n * train)
    b = int(n * (train + val))
    if not 0 < a < b < n:
        raise ValueError("split fractions leave an empty train/val/test set")
    return Split(slice(0, a), slice(a, b), slice(b, n))


def make_windows(x: np.ndarray, rows: slice, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Windows ending at each row in `rows`: x[i-window+1 : i+1].

    A validation/test window may include feature rows from before its split (that is past
    data, available at decision time); its *target* row is always inside the split.
    Returns (windows [k, window, features], row indices [k]).
    """
    start = max(rows.start, window - 1)
    idx = np.arange(start, rows.stop)
    out = np.stack([x[i - window + 1 : i + 1] for i in idx]) if len(idx) else np.empty((0, window, x.shape[1]))
    return out.astype(np.float32), idx
