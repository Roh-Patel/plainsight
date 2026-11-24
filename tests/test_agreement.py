import math

import pytest

from eval.agreement import agreement, bootstrap_ci, confusion, kappa


def test_perfect_agreement():
    a = [0, 1, 2, 2, 0, 1]
    assert kappa(a, a) == pytest.approx(1.0)
    assert kappa(a, a, "linear") == pytest.approx(1.0)
    assert agreement(a, a) == 1.0


def test_hand_computed_unweighted():
    # confusion [[2,1,0],[0,1,1],[0,0,1]]: po = 4/6; row marg (3,2,1), col marg (2,2,2)
    # pe = (3*2 + 2*2 + 1*2) / 36 = 12/36; kappa = (4/6 - 1/3) / (1 - 1/3) = 0.5
    a = [0, 0, 0, 1, 1, 2]
    b = [0, 0, 1, 1, 2, 2]
    assert confusion(a, b).tolist() == [[2, 1, 0], [0, 1, 1], [0, 0, 1]]
    assert kappa(a, b) == pytest.approx(0.5)


def test_hand_computed_linear():
    # same data: observed weighted disagreement = (1 + 1) * 0.5 / 6 = 1/6
    # expected = sum_ij |i-j|/2 * r_i c_j / 36 = (3*2*(.5+1) + 2*2*(.5+.5) + 1*2*(1+.5)) / 36 = 16/36
    a = [0, 0, 0, 1, 1, 2]
    b = [0, 0, 1, 1, 2, 2]
    assert kappa(a, b, "linear") == pytest.approx(1 - (1 / 6) / (16 / 36))


def test_constant_ratings_give_nan():
    assert math.isnan(kappa([2, 2, 2], [2, 2, 2]))


def test_bad_grade_raises():
    with pytest.raises(ValueError):
        confusion([0, 3], [0, 1])


def test_bootstrap_brackets_point_and_is_reproducible():
    a = [0, 0, 0, 1, 1, 2] * 10
    b = [0, 0, 1, 1, 2, 2] * 10
    lo, hi = bootstrap_ci(a, b, kappa, n_boot=500)
    assert lo <= kappa(a, b) <= hi
    assert (lo, hi) == bootstrap_ci(a, b, kappa, n_boot=500)
