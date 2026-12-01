"""Euler-Maruyama and Milstein time stepping for geometric Brownian motion.

Both schemes consume the same increment arrays, so they can be compared path by
path on identical Brownian motion.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from sdeconv.gbm import FloatArray, GBMParams

Stepper = Callable[[FloatArray, FloatArray, float, GBMParams], FloatArray]


def euler_maruyama_step(
    s: FloatArray, dw: FloatArray, h: float, params: GBMParams
) -> FloatArray:
    """One Euler-Maruyama step: ``s + mu*s*h + sigma*s*dw``."""
    return s + params.mu * s * h + params.sigma * s * dw


def milstein_step(
    s: FloatArray, dw: FloatArray, h: float, params: GBMParams
) -> FloatArray:
    """One Milstein step.

    Adds ``0.5 * b(s) * b'(s) * (dw**2 - h)`` to Euler-Maruyama, where
    ``b(s) = sigma*s``, so the extra term is ``0.5*sigma**2*s*(dw**2 - h)``.
    """
    correction = 0.5 * params.sigma**2 * s * (dw**2 - h)
    return euler_maruyama_step(s, dw, h, params) + correction


def terminal_value(
    step: Stepper, params: GBMParams, increments: FloatArray
) -> FloatArray:
    """Run ``step`` over all increments (last axis is time) and return ``S_T^h``."""
    n_steps = increments.shape[-1]
    h = params.T / n_steps
    s = np.full(increments.shape[:-1], params.s0, dtype=np.float64)
    for n in range(n_steps):
        s = step(s, increments[..., n], h, params)
    return s


SCHEMES: dict[str, Stepper] = {
    "euler_maruyama": euler_maruyama_step,
    "milstein": milstein_step,
}
