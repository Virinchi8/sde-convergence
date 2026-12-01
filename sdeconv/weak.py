"""Weak error of Euler-Maruyama for ``f(x) = x`` and for a European call payoff.

For the call, ``mu`` plays the role of the risk-free rate ``r`` and both the
simulated price and the Black-Scholes price are discounted by ``exp(-r*T)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import norm

from sdeconv.gbm import (
    FloatArray,
    GBMParams,
    brownian_increments,
    coarsen,
    exact_terminal,
)
from sdeconv.schemes import Stepper, euler_maruyama_step, terminal_value
from sdeconv.strong import DEFAULT_LEVELS, Z_95


def weak_error_mean(params: GBMParams, n_steps: ArrayLike) -> FloatArray:
    """Closed-form ``E[S_T^h] - E[S_T] = s0*(1 + mu*h)**N - s0*exp(mu*T)``.

    No simulation is needed. Milstein has the same mean, because its extra term
    has expectation zero and is independent of the past.
    """
    n = np.asarray(n_steps, dtype=np.float64)
    h = params.T / n
    return params.s0 * (1.0 + params.mu * h) ** n - params.s0 * np.exp(
        params.mu * params.T
    )


def black_scholes_call(
    s0: float, strike: float, r: float, sigma: float, T: float
) -> float:
    """Black-Scholes price of a European call."""
    d1 = (np.log(s0 / strike) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return float(s0 * norm.cdf(d1) - strike * np.exp(-r * T) * norm.cdf(d2))


@dataclass(frozen=True)
class WeakEstimate:
    """A signed weak-error estimate at each step size, with Monte Carlo error."""

    h: FloatArray
    error: FloatArray
    stderr: FloatArray
    batch_errors: FloatArray  # shape (n_batches, n_levels)

    @property
    def half_width(self) -> FloatArray:
        """Half-width of the 95% confidence interval."""
        return Z_95 * self.stderr


@dataclass(frozen=True)
class WeakCallResult:
    """Two estimators of the call weak error, computed on the same paths.

    ``plain`` is the antithetic Monte Carlo price under the scheme minus the
    Black-Scholes price.

    ``coupled`` is the antithetic mean of ``payoff(S_T^h) - payoff(S_T)`` on a
    shared Brownian path. It has the same expectation, because the expectation
    of the exact discounted payoff *is* the Black-Scholes price, and its
    variance is far smaller.
    """

    black_scholes: float
    plain: WeakEstimate
    coupled: WeakEstimate
    antithetic_variance_ratio: FloatArray
    """Variance with independent paths divided by variance with antithetic pairs,
    at equal path count, for the plain estimator. Above 1 means antithetic helps.
    """


def weak_call_errors(
    params: GBMParams,
    strike: float,
    n_pairs: int,
    seed: int,
    levels: Sequence[int] = DEFAULT_LEVELS,
    n_batches: int = 200,
    step: Stepper = euler_maruyama_step,
) -> WeakCallResult:
    """Simulate the discounted call weak error with ``n_pairs`` antithetic pairs.

    One antithetic pair (paths driven by ``dW`` and ``-dW``) counts as a single
    independent sample when computing standard errors.
    """
    if n_pairs % n_batches:
        raise ValueError("n_pairs must be a multiple of n_batches")
    levels = sorted(levels)
    batch_size = n_pairs // n_batches
    rng = np.random.default_rng(seed)
    discount = np.exp(-params.mu * params.T)
    bs = black_scholes_call(params.s0, strike, params.mu, params.sigma, params.T)

    def payoff(s: FloatArray) -> FloatArray:
        return discount * np.maximum(s - strike, 0.0)

    shape = (n_batches, len(levels))
    plain_sum, plain_sq = np.zeros(shape), np.zeros(shape)
    coup_sum, coup_sq = np.zeros(shape), np.zeros(shape)
    single_sum, single_sq = np.zeros(len(levels)), np.zeros(len(levels))

    for b in range(n_batches):
        increments = brownian_increments(rng, batch_size, 2 ** levels[-1], params.T)
        exact = 0.5 * (
            payoff(exact_terminal(params, increments))
            + payoff(exact_terminal(params, -increments))
        )
        for i in reversed(range(len(levels))):
            while increments.shape[-1] > 2 ** levels[i]:
                increments = coarsen(increments)
            up = payoff(terminal_value(step, params, increments))
            down = payoff(terminal_value(step, params, -increments))
            pair = 0.5 * (up + down)

            plain = pair - bs
            plain_sum[b, i], plain_sq[b, i] = plain.sum(), np.sum(plain**2)
            coupled = pair - exact
            coup_sum[b, i], coup_sq[b, i] = coupled.sum(), np.sum(coupled**2)
            # Single-path moments, used only to measure the antithetic gain.
            single_sum[i] += up.sum() + down.sum()
            single_sq[i] += np.sum(up**2) + np.sum(down**2)

    h = np.array([params.T / 2**k for k in levels])

    def summarise(sums: FloatArray, squares: FloatArray) -> WeakEstimate:
        mean = sums.sum(axis=0) / n_pairs
        var = (squares.sum(axis=0) - n_pairs * mean**2) / (n_pairs - 1)
        return WeakEstimate(h, mean, np.sqrt(var / n_pairs), sums / batch_size)

    plain_est = summarise(plain_sum, plain_sq)
    single_mean = single_sum / (2 * n_pairs)
    single_var = (single_sq - 2 * n_pairs * single_mean**2) / (2 * n_pairs - 1)
    pair_var = plain_est.stderr**2 * n_pairs
    return WeakCallResult(
        black_scholes=bs,
        plain=plain_est,
        coupled=summarise(coup_sum, coup_sq),
        antithetic_variance_ratio=(single_var / 2.0) / pair_var,
    )
