"""Geometric Brownian motion: parameters, Brownian increments and the exact solution.

The model is ``dS = mu*S dt + sigma*S dW`` with exact solution
``S_T = S0 * exp((mu - sigma**2/2)*T + sigma*W_T)``.

Increment arrays have shape ``(..., n_steps)``: time is always the last axis.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class GBMParams:
    """Parameters of the geometric Brownian motion."""

    s0: float = 100.0
    mu: float = 0.05
    sigma: float = 0.2
    T: float = 1.0


def brownian_increments(
    rng: np.random.Generator, n_paths: int, n_steps: int, T: float
) -> FloatArray:
    """Draw independent N(0, T/n_steps) increments, shape ``(n_paths, n_steps)``."""
    h = T / n_steps
    return np.sqrt(h) * rng.standard_normal((n_paths, n_steps))


def coarsen(increments: FloatArray) -> FloatArray:
    """Sum neighbouring pairs of increments, halving the number of time steps.

    The result describes the *same* Brownian path sampled on a grid twice as
    coarse.
    """
    n_steps = increments.shape[-1]
    if n_steps % 2:
        raise ValueError(f"need an even number of steps to coarsen, got {n_steps}")
    return increments[..., 0::2] + increments[..., 1::2]


def coarsen_to(increments: FloatArray, n_steps: int) -> FloatArray:
    """Apply :func:`coarsen` repeatedly until ``n_steps`` time steps remain."""
    while increments.shape[-1] > n_steps:
        increments = coarsen(increments)
    if increments.shape[-1] != n_steps:
        raise ValueError(f"cannot reach {n_steps} steps by pairwise coarsening")
    return increments


def exact_terminal(params: GBMParams, increments: FloatArray) -> FloatArray:
    """Exact ``S_T`` on the Brownian path described by ``increments``."""
    w_T = increments.sum(axis=-1)
    drift = (params.mu - 0.5 * params.sigma**2) * params.T
    return params.s0 * np.exp(drift + params.sigma * w_T)
