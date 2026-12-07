"""Statistics for the T21 ablation (D029, D067). Pure functions, no I/O.

Values are per-question arrays aligned on one question order. One bootstrap index
matrix is shared by every system and metric, so paired differences reuse the same
resamples (D029).
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

N_BOOT = 10_000
N_PERM = 10_000
SEED = 0
ALPHA = 0.05


def bootstrap_indices(n: int, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """(n_boot, n) indices drawn uniformly with replacement."""
    if n < 1:
        raise ValueError("need at least one item")
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def cluster_bootstrap_indices(clusters: Sequence[str], n_boot: int = N_BOOT,
                              seed: int = SEED) -> list[np.ndarray]:
    """Resample clusters with replacement. Each draw is the concatenated item
    indices of the drawn clusters (a cluster drawn twice contributes twice)."""
    labels = sorted(set(clusters))
    members = [np.flatnonzero(np.asarray(clusters) == c) for c in labels]
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(labels), size=(n_boot, len(labels)))
    return [np.concatenate([members[c] for c in row]) for row in draws]


def percentile_ci(samples, alpha: float = ALPHA) -> tuple[float, float]:
    s = np.asarray(samples, dtype=float)
    return (float(np.quantile(s, alpha / 2)), float(np.quantile(s, 1 - alpha / 2)))


def mean_ci(values, idx, alpha: float = ALPHA) -> dict:
    """Mean and percentile CI. idx is a bootstrap matrix or a list of index arrays."""
    v = np.asarray(values, dtype=float)
    if isinstance(idx, np.ndarray):
        boots = v[idx].mean(axis=1)
    else:
        boots = np.array([v[i].mean() for i in idx])
    return {"mean": float(v.mean()), "ci95": list(percentile_ci(boots, alpha))}


def paired_randomization(diffs, n_perm: int = N_PERM, seed: int = SEED) -> float:
    """Two-sided sign-flip test of mean(diffs) = 0. p = (b + 1) / (n_perm + 1)."""
    d = np.asarray(diffs, dtype=float)
    obs = abs(d.mean())
    signs = np.random.default_rng(seed).choice(np.array([-1.0, 1.0]), size=(n_perm, len(d)))
    perm = np.abs((signs * d).mean(axis=1))
    b = int(np.sum(perm >= obs - 1e-12))
    return (b + 1) / (n_perm + 1)


def holm(pvals: Mapping[str, float], alpha: float = ALPHA) -> dict[str, dict]:
    """Holm step-down. Returns adjusted p (monotone, capped at 1) and reject flag."""
    order = sorted(pvals, key=lambda k: (pvals[k], k))
    m = len(order)
    out, running, stopped = {}, 0.0, False
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        if pvals[k] > alpha / (m - i):
            stopped = True
        out[k] = {"p": pvals[k], "p_holm": running, "reject": not stopped}
    return out


def two_group_permutation(a, b, n_perm: int = N_PERM, seed: int = SEED) -> float:
    """Two-sided test of mean(a) = mean(b) by shuffling group labels.
    p = (b + 1) / (n_perm + 1)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    pooled, na = np.concatenate([a, b]), len(a)
    obs = abs(a.mean() - b.mean())
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_perm):
        x = rng.permutation(pooled)
        if abs(x[:na].mean() - x[na:].mean()) >= obs - 1e-12:
            hits += 1
    return (hits + 1) / (n_perm + 1)
