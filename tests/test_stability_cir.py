"""Mean-square stability formula and the CIR demonstration."""

import numpy as np
import pytest

from sdeconv.cir import CIRParams, cir_exact_mean, cir_full_truncation, cir_naive_em
from sdeconv.gbm import GBMParams, brownian_increments
from sdeconv.schemes import euler_maruyama_step
from sdeconv.stability import em_ms_factor, em_ms_stable, exact_ms_stable, max_stable_step


@pytest.mark.parametrize(
    "mu, sigma, h", [(0.05, 0.2, 1.0), (-3.0, 1.5, 0.5), (-10.0, 2.0, 0.3)]
)
def test_stability_factor_matches_the_second_moment_of_one_step(mu, sigma, h):
    # Gauss-Hermite quadrature is exact here: S_{n+1}^2 is quadratic in Z.
    nodes, weights = np.polynomial.hermite_e.hermegauss(5)
    weights = weights / weights.sum()
    s = 7.0
    params = GBMParams(s0=s, mu=mu, sigma=sigma)
    s_next = euler_maruyama_step(
        np.full(nodes.shape, s), np.sqrt(h) * nodes, h, params
    )
    expected = s**2 * em_ms_factor(mu * h, sigma**2 * h)
    assert np.sum(weights * s_next**2) == pytest.approx(expected, rel=1e-12)


def test_stability_region_points():
    assert em_ms_stable(-1.0, 0.5)
    assert not em_ms_stable(-1.0, 1.0)  # boundary: factor exactly 1
    assert not em_ms_stable(-2.5, 0.0)  # step too large for a stable ODE
    assert exact_ms_stable(-2.5, 0.0)
    assert not em_ms_stable(0.05, 0.04)  # the base parameters grow


def test_em_stable_region_lies_inside_the_exact_region():
    x, y = np.meshgrid(np.linspace(-3, 1, 201), np.linspace(0, 3, 151))
    assert np.all(exact_ms_stable(x, y)[em_ms_stable(x, y)])


def test_max_stable_step_is_the_boundary():
    mu, sigma = -3.0, 1.5
    h_max = max_stable_step(mu, sigma)
    assert h_max == pytest.approx((6.0 - 2.25) / 9.0)
    assert em_ms_stable(mu * 0.999 * h_max, sigma**2 * 0.999 * h_max)
    assert not em_ms_stable(mu * 1.001 * h_max, sigma**2 * 1.001 * h_max)
    assert max_stable_step(0.05, 0.2) == 0.0
    assert max_stable_step(0.0, 0.0) == 0.0


def test_naive_em_fails_on_cir_and_full_truncation_does_not():
    params = CIRParams()
    assert not params.feller_satisfied
    dw = brownian_increments(np.random.default_rng(301), 20_000, 64, params.T)
    naive = cir_naive_em(params, dw)
    fixed = cir_full_truncation(params, dw)

    assert np.isnan(naive[:, -1]).mean() > 0.5
    assert np.all(np.isfinite(fixed))
    assert np.all(fixed >= 0.0)
    assert fixed[:, -1].mean() == pytest.approx(
        cir_exact_mean(params, params.T), rel=0.15
    )


def test_the_schemes_agree_on_paths_that_never_go_negative():
    params = CIRParams()
    dw = brownian_increments(np.random.default_rng(302), 5_000, 32, params.T)
    naive = cir_naive_em(params, dw)
    survivors = np.isfinite(naive[:, -1]) & (naive[:, -1] >= 0)
    assert survivors.any()
    np.testing.assert_allclose(
        cir_full_truncation(params, dw)[survivors], naive[survivors], rtol=1e-13
    )
