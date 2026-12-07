import numpy as np
import pytest

from eval.stats import (bootstrap_indices, cluster_bootstrap_indices, holm, mean_ci,
                        paired_randomization, percentile_ci)


def test_bootstrap_indices_shape_range_and_seed():
    a = bootstrap_indices(5, 100, seed=0)
    assert a.shape == (100, 5) and a.min() >= 0 and a.max() <= 4
    assert np.array_equal(a, bootstrap_indices(5, 100, seed=0))
    assert not np.array_equal(a, bootstrap_indices(5, 100, seed=1))


def test_mean_ci_constant_and_covers_mean():
    idx = bootstrap_indices(4, 1000)
    assert mean_ci([0.5] * 4, idx) == {"mean": 0.5, "ci95": [0.5, 0.5]}
    r = mean_ci([0.0, 1.0, 0.0, 1.0], idx)
    assert r["mean"] == 0.5 and r["ci95"][0] < 0.5 < r["ci95"][1]


def test_paired_bootstrap_shares_indices():
    # identical systems give a zero-width difference CI only if resamples are shared
    idx = bootstrap_indices(6, 500)
    a = np.array([0.1, 0.4, 0.2, 0.9, 0.3, 0.5])
    assert mean_ci(a - a, idx)["ci95"] == [0.0, 0.0]
    shifted = mean_ci((a + 0.1) - a, idx)
    assert shifted["ci95"] == pytest.approx([0.1, 0.1])


def test_percentile_ci_known():
    lo, hi = percentile_ci(np.arange(1001))
    assert lo == pytest.approx(25.0) and hi == pytest.approx(975.0)


def test_randomization_zero_and_strong_effect():
    assert paired_randomization([0.0] * 10, 999) == 1.0
    p = paired_randomization([1.0] * 20, 9999)
    # only the all-positive and all-negative flips reach |mean| = 1: p ~ 2^-19
    assert p < 0.001
    assert p >= 1 / 10000  # never below the (b + 1) / (N + 1) floor


def test_randomization_two_sided_symmetric():
    d = np.array([0.3, -0.1, 0.2, 0.05, -0.2, 0.4])
    assert paired_randomization(d) == paired_randomization(-d)


def test_randomization_small_exact():
    # n = 3, d = (1, 1, 1): exact two-sided p = 2/8; sampled p converges to it
    p = paired_randomization([1.0, 1.0, 1.0], 20000)
    assert p == pytest.approx(0.25, abs=0.01)


def test_holm_hand_computed():
    r = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert r["a"]["p_holm"] == pytest.approx(0.03)
    assert r["c"]["p_holm"] == pytest.approx(0.06)
    assert r["b"]["p_holm"] == pytest.approx(0.06)  # monotone: max(0.06, 0.04)
    assert [r[k]["reject"] for k in "acb"] == [True, False, False]


def test_holm_stops_after_first_failure():
    r = holm({"a": 0.001, "b": 0.03, "c": 0.0251})
    # thresholds 0.05/3, 0.05/2, 0.05/1: c fails at 0.025, so b is not rejected either
    assert r["a"]["reject"] and not r["c"]["reject"] and not r["b"]["reject"]
    assert holm({"a": 0.9, "b": 0.9})["a"]["p_holm"] == 1.0


def test_cluster_bootstrap_keeps_clusters_whole():
    clusters = ["x", "x", "y", "z", "z", "z"]
    draws = cluster_bootstrap_indices(clusters, 200)
    members = {"x": {0, 1}, "y": {2}, "z": {3, 4, 5}}
    for d in draws:
        counts = np.bincount(d, minlength=6)
        for m in members.values():
            assert len({counts[i] for i in m}) == 1  # every member drawn equally often
    r = mean_ci([1.0, 1.0, 0.0, 0.5, 0.5, 0.5], draws)
    assert r["mean"] == pytest.approx(3.5 / 6)


def test_two_group_permutation():
    from eval.stats import two_group_permutation
    assert two_group_permutation([1.0, 2.0], [1.0, 2.0], 999) == 1.0
    # fully separated groups of 6: exact two-sided p = 2 / C(12, 6) = 0.0022
    p = two_group_permutation([1.0] * 6, [0.0] * 6, 20000)
    assert p == pytest.approx(2 / 924, abs=0.002)
    # deterministic for a seed; swapping groups only changes the random stream
    a, b = [0.1, 0.5, 0.3, 0.7], [0.2, 0.9, 0.4]
    assert two_group_permutation(a, b) == two_group_permutation(a, b)
    assert two_group_permutation(a, b) == pytest.approx(two_group_permutation(b, a), abs=0.03)
