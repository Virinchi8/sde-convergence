"""Exact solution, same-path coarsening and single-step scheme checks."""

import numpy as np
import pytest

from sdeconv.gbm import (
    GBMParams,
    brownian_increments,
    coarsen,
    coarsen_to,
    exact_terminal,
)
from sdeconv.schemes import euler_maruyama_step, milstein_step, terminal_value

P = GBMParams()


def test_exact_solution_on_a_hand_picked_path():
    increments = np.array([0.1, -0.3, 0.25, 0.05])  # W_T = 0.1
    expected = 100.0 * np.exp((0.05 - 0.5 * 0.2**2) * 1.0 + 0.2 * 0.1)
    assert exact_terminal(P, increments) == pytest.approx(expected, rel=1e-14)


def test_exact_solution_has_the_right_mean():
    rng = np.random.default_rng(101)
    s = exact_terminal(P, brownian_increments(rng, 200_000, 4, P.T))
    stderr = s.std(ddof=1) / np.sqrt(s.size)
    assert abs(s.mean() - P.s0 * np.exp(P.mu * P.T)) < 4 * stderr


def test_brownian_increments_have_variance_h():
    rng = np.random.default_rng(102)
    dw = brownian_increments(rng, 50_000, 16, T=2.0)
    assert dw.var() == pytest.approx(2.0 / 16, rel=0.01)
    assert dw.sum(axis=1).var() == pytest.approx(2.0, rel=0.03)


def test_coarsen_sums_neighbouring_pairs():
    fine = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, -5.0, 0.5, 0.25]])
    np.testing.assert_array_equal(coarsen(fine), [[3.0, 7.0], [0.0, 0.75]])


def test_every_level_follows_the_same_brownian_path():
    rng = np.random.default_rng(103)
    fine = brownian_increments(rng, 50, 512, P.T)
    w_fine = np.cumsum(fine, axis=1)
    for k in range(2, 10):
        coarse = coarsen_to(fine, 2**k)
        stride = 512 // 2**k
        np.testing.assert_allclose(
            np.cumsum(coarse, axis=1), w_fine[:, stride - 1 :: stride], atol=1e-12
        )
        np.testing.assert_allclose(
            exact_terminal(P, coarse), exact_terminal(P, fine), rtol=1e-12
        )


@pytest.mark.parametrize("bad_shape, target", [((3, 5), 1), ((3, 8), 3)])
def test_coarsening_rejects_impossible_grids(bad_shape, target):
    with pytest.raises(ValueError):
        coarsen_to(np.zeros(bad_shape), target)


def test_single_steps_match_hand_calculation():
    s, dw, h = np.array([100.0]), np.array([0.3]), 0.25
    em = 100.0 + 0.05 * 100.0 * 0.25 + 0.2 * 100.0 * 0.3
    assert euler_maruyama_step(s, dw, h, P)[0] == pytest.approx(em)
    correction = 0.5 * 0.2**2 * 100.0 * (0.3**2 - 0.25)
    assert milstein_step(s, dw, h, P)[0] == pytest.approx(em + correction)


def test_terminal_value_is_the_product_of_em_factors():
    rng = np.random.default_rng(104)
    dw = brownian_increments(rng, 10, 8, P.T)
    expected = P.s0 * np.prod(1.0 + P.mu / 8 + P.sigma * dw, axis=1)
    np.testing.assert_allclose(
        terminal_value(euler_maruyama_step, P, dw), expected, rtol=1e-13
    )
