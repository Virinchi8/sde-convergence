"""Fitted convergence orders, with the tolerance stated next to each assertion."""

import numpy as np
import pytest

from sdeconv.fit import fit_loglog, jackknife_slope_stderr
from sdeconv.gbm import GBMParams, brownian_increments, coarsen_to, exact_terminal
from sdeconv.schemes import euler_maruyama_step, terminal_value
from sdeconv.strong import strong_errors
from sdeconv.weak import weak_call_errors, weak_error_mean

P = GBMParams()


@pytest.fixture(scope="module")
def strong():
    return strong_errors(P, n_paths=20_000, seed=201)


@pytest.fixture(scope="module")
def call():
    return weak_call_errors(
        P, strike=100.0, n_pairs=200_000, seed=202, levels=range(2, 7)
    )


def test_em_strong_order_is_one_half(strong):
    em = strong["euler_maruyama"]
    assert fit_loglog(em.h, em.error).slope == pytest.approx(0.5, abs=0.05)


def test_milstein_strong_order_is_one(strong):
    mil = strong["milstein"]
    assert fit_loglog(mil.h, mil.error).slope == pytest.approx(1.0, abs=0.05)


def test_strong_error_statistics_match_a_direct_computation():
    result = strong_errors(P, n_paths=4_000, seed=203, levels=[3, 5], n_batches=1)
    dw = brownian_increments(np.random.default_rng(203), 4_000, 32, P.T)
    coarse = coarsen_to(dw, 8)
    diff = np.abs(
        exact_terminal(P, dw) - terminal_value(euler_maruyama_step, P, coarse)
    )
    em = result["euler_maruyama"]
    stderr = diff.std(ddof=1) / np.sqrt(diff.size)
    assert em.error[0] == pytest.approx(diff.mean(), rel=1e-12)
    assert em.stderr[0] == pytest.approx(stderr, rel=1e-9)
    assert em.ci_high[0] - em.ci_low[0] == pytest.approx(2 * 1.959964 * stderr)


def test_closed_form_weak_error_matches_the_mean_recursion():
    for n_steps in (1, 4, 64):
        mean = P.s0
        for _ in range(n_steps):
            mean *= 1.0 + P.mu * P.T / n_steps
        expected = mean - P.s0 * np.exp(P.mu * P.T)
        assert weak_error_mean(P, n_steps) == pytest.approx(expected, abs=1e-11)


def test_closed_form_weak_error_has_the_expected_leading_term():
    h = P.T / 4096
    leading = -0.5 * P.s0 * np.exp(P.mu * P.T) * P.mu**2 * P.T * h
    assert weak_error_mean(P, 4096) == pytest.approx(leading, rel=1e-3)


def test_em_weak_order_for_the_mean_is_one():
    n_steps = 2 ** np.arange(2, 10)
    error = np.abs(weak_error_mean(P, n_steps))
    assert fit_loglog(P.T / n_steps, error).slope == pytest.approx(1.0, abs=0.01)


def test_black_scholes_reference_value():
    from sdeconv.weak import black_scholes_call

    price = black_scholes_call(100.0, 100.0, 0.05, 0.2, 1.0)
    assert price == pytest.approx(10.450583572185565, abs=1e-12)


def test_em_weak_order_for_the_call_is_one(call):
    fit = fit_loglog(call.coupled.h, np.abs(call.coupled.error))
    assert fit.slope == pytest.approx(1.0, abs=0.15)


def test_plain_and_coupled_estimators_agree(call):
    # Their gap is the Monte Carlo price of the exact payoff minus Black-Scholes.
    gap = np.abs(call.plain.error - call.coupled.error)
    assert np.all(gap < 4 * (call.plain.stderr + call.coupled.stderr))


def test_antithetic_pairs_reduce_variance(call):
    assert np.all(call.antithetic_variance_ratio > 1.5)


def test_jackknife_slope_stderr_ignores_noise_that_cannot_move_the_slope():
    h = 2.0 ** -np.arange(2, 8)
    rng = np.random.default_rng(204)
    # Rescaling every level by the same factor changes the intercept only.
    batches = h * rng.uniform(0.9, 1.1, size=(50, 1))
    assert jackknife_slope_stderr(h, batches) == pytest.approx(0.0, abs=1e-12)


def test_jackknife_slope_stderr_matches_independent_repeats():
    # With a linear-in-noise setup, the jackknife should recover the spread of
    # the pooled slope over fresh data.
    h = 2.0 ** -np.arange(2, 8)
    rng = np.random.default_rng(205)
    slopes, estimates = [], []
    for _ in range(200):
        batches = h * (1.0 + 0.2 * rng.standard_normal((50, h.size)))
        slopes.append(fit_loglog(h, batches.mean(axis=0)).slope)
        estimates.append(jackknife_slope_stderr(h, batches))
    assert np.median(estimates) == pytest.approx(np.std(slopes, ddof=1), rel=0.2)
