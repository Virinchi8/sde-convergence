"""Mean-square stability of Euler-Maruyama applied to geometric Brownian motion.

Squaring one EM step and taking the conditional expectation gives

    E[S_{n+1}^2 | S_n] = S_n^2 * ((1 + mu*h)^2 + sigma^2*h).

In the variables ``x = mu*h`` and ``y = sigma^2*h`` the second moment decays to
zero exactly when ``(1 + x)^2 + y < 1``. The exact SDE has
``E[S_t^2] = S_0^2 * exp((2*mu + sigma^2)*t)``, which decays when ``2x + y < 0``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from sdeconv.gbm import FloatArray


def em_ms_factor(x: ArrayLike, y: ArrayLike) -> FloatArray:
    """Per-step growth factor ``(1 + x)**2 + y`` of the EM second moment."""
    return (1.0 + np.asarray(x, dtype=np.float64)) ** 2 + np.asarray(y)


def em_ms_stable(x: ArrayLike, y: ArrayLike) -> NDArray[np.bool_]:
    """True where the EM second moment decays."""
    return em_ms_factor(x, y) < 1.0


def exact_ms_stable(x: ArrayLike, y: ArrayLike) -> NDArray[np.bool_]:
    """True where the exact SDE is mean-square stable."""
    return 2.0 * np.asarray(x, dtype=np.float64) + np.asarray(y) < 0.0


def max_stable_step(mu: float, sigma: float) -> float:
    """Supremum of the mean-square stable EM step sizes.

    Solving ``(1 + mu*h)**2 + sigma**2*h < 1`` for ``h > 0`` gives
    ``h < -(2*mu + sigma**2) / mu**2``. Returns 0 if no step size is stable.
    """
    numerator = -(2.0 * mu + sigma**2)
    if numerator <= 0.0:  # this includes every case with mu == 0
        return 0.0
    return numerator / mu**2
