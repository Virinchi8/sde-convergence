"""How Euler-Maruyama fails on the Cox-Ingersoll-Ross square-root process.

    dv = kappa*(theta - v) dt + xi*sqrt(v) dW

The exact solution never becomes negative. An EM step adds a Gaussian
increment, so it can overshoot below zero, and the next ``sqrt(v)`` is then
undefined.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sdeconv.gbm import FloatArray


@dataclass(frozen=True)
class CIRParams:
    """CIR parameters. The defaults violate the Feller condition."""

    v0: float = 0.04
    kappa: float = 2.0
    theta: float = 0.04
    xi: float = 0.6
    T: float = 1.0

    @property
    def feller_satisfied(self) -> bool:
        """True when ``2*kappa*theta >= xi**2`` (the exact process stays > 0)."""
        return 2.0 * self.kappa * self.theta >= self.xi**2


def cir_exact_mean(params: CIRParams, t: float) -> float:
    """``E[v_t] = theta + (v0 - theta)*exp(-kappa*t)``."""
    return float(
        params.theta + (params.v0 - params.theta) * np.exp(-params.kappa * t)
    )


def cir_naive_em(params: CIRParams, increments: FloatArray) -> FloatArray:
    """Unmodified EM. Returns paths of shape ``(n_paths, n_steps + 1)``.

    Once a value is negative, ``sqrt`` yields NaN and the path stays NaN.
    """
    n_paths, n_steps = increments.shape
    h = params.T / n_steps
    v = np.empty((n_paths, n_steps + 1))
    v[:, 0] = params.v0
    with np.errstate(invalid="ignore"):  # the NaNs are what we want to show
        for n in range(n_steps):
            v[:, n + 1] = (
                v[:, n]
                + params.kappa * (params.theta - v[:, n]) * h
                + params.xi * np.sqrt(v[:, n]) * increments[:, n]
            )
    return v


def cir_full_truncation(params: CIRParams, increments: FloatArray) -> FloatArray:
    """Full-truncation Euler (Lord, Koekkoek and van Dijk, 2010).

    The state ``x`` may go negative, but only ``max(x, 0)`` enters the drift and
    diffusion, and ``max(x, 0)`` is what gets returned.
    """
    n_paths, n_steps = increments.shape
    h = params.T / n_steps
    out = np.empty((n_paths, n_steps + 1))
    x = np.full(n_paths, params.v0)
    out[:, 0] = np.maximum(x, 0.0)
    for n in range(n_steps):
        x_plus = np.maximum(x, 0.0)
        x = (
            x
            + params.kappa * (params.theta - x_plus) * h
            + params.xi * np.sqrt(x_plus) * increments[:, n]
        )
        out[:, n + 1] = np.maximum(x, 0.0)
    return out
