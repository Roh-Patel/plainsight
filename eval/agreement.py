"""Inter-rater agreement on 0/1/2 grades (D066): confusion, raw agreement, Cohen's kappa
(unweighted and linearly weighted) and percentile bootstrap CIs (D029 settings)."""
from __future__ import annotations

import math

import numpy as np

K = 3  # grades 0, 1, 2


def confusion(a, b) -> np.ndarray:
    """3x3 counts, rows = a, columns = b."""
    if len(a) != len(b):
        raise ValueError("rating lists differ in length")
    m = np.zeros((K, K), dtype=np.int64)
    for x, y in zip(a, b):
        if x not in (0, 1, 2) or y not in (0, 1, 2):
            raise ValueError(f"grade outside 0..2: {x!r}, {y!r}")
        m[x, y] += 1
    return m


def _weights(kind: str | None) -> np.ndarray:
    i, j = np.indices((K, K))
    if kind is None:
        return (i != j).astype(float)
    if kind == "linear":
        return np.abs(i - j) / (K - 1)
    raise ValueError(f"unknown weights {kind!r}")


def kappa_from_confusion(m: np.ndarray, weights: str | None = None) -> float:
    """Cohen's kappa as 1 - observed/expected weighted disagreement. NaN if expected is 0."""
    n = m.sum()
    if n == 0:
        return math.nan
    w = _weights(weights)
    obs = (w * m).sum() / n
    exp = (w * np.outer(m.sum(1), m.sum(0))).sum() / n ** 2
    return math.nan if exp == 0 else 1.0 - obs / exp


def kappa(a, b, weights: str | None = None) -> float:
    return kappa_from_confusion(confusion(a, b), weights)


def agreement(a, b) -> float:
    m = confusion(a, b)
    return float(np.trace(m) / m.sum()) if m.sum() else math.nan


def bootstrap_ci(a, b, stat, n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05):
    """Percentile CI of stat(a, b) over items resampled with replacement. NaN draws are dropped."""
    a, b = np.asarray(a), np.asarray(b)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(a), len(a))
        v = stat(a[idx].tolist(), b[idx].tolist())
        if not math.isnan(v):
            vals.append(v)
    if not vals:
        return (math.nan, math.nan)
    return (float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2)))
