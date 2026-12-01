"""Strong (pathwise) error ``E|S_T - S_T^h|`` estimated by Monte Carlo."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from sdeconv.gbm import (
    FloatArray,
    GBMParams,
    brownian_increments,
    coarsen,
    exact_terminal,
)
from sdeconv.schemes import SCHEMES, terminal_value

Z_95 = 1.959963984540054
DEFAULT_LEVELS = tuple(range(2, 10))


@dataclass(frozen=True)
class StrongResult:
    """Strong error of one scheme; arrays are ordered like ``h``."""

    h: FloatArray
    error: FloatArray
    stderr: FloatArray
    batch_errors: FloatArray  # shape (n_batches, n_levels)

    @property
    def ci_low(self) -> FloatArray:
        """Lower end of the 95% confidence interval."""
        return self.error - Z_95 * self.stderr

    @property
    def ci_high(self) -> FloatArray:
        """Upper end of the 95% confidence interval."""
        return self.error + Z_95 * self.stderr


def strong_errors(
    params: GBMParams,
    n_paths: int,
    seed: int,
    levels: Sequence[int] = DEFAULT_LEVELS,
    n_batches: int = 20,
) -> dict[str, StrongResult]:
    """Estimate the strong error of every scheme at ``h = T/2**k``, k in ``levels``.

    Increments are drawn once on the finest grid and summed pairwise for each
    coarser level, so all step sizes, both schemes and the exact solution share
    the same Brownian paths. Paths are processed in ``n_batches`` equal batches.
    """
    if n_paths % n_batches:
        raise ValueError("n_paths must be a multiple of n_batches")
    levels = sorted(levels)
    batch_size = n_paths // n_batches
    rng = np.random.default_rng(seed)

    shape = (n_batches, len(levels))
    sums = {name: np.zeros(shape) for name in SCHEMES}
    squares = {name: np.zeros(shape) for name in SCHEMES}

    for b in range(n_batches):
        increments = brownian_increments(rng, batch_size, 2 ** levels[-1], params.T)
        exact = exact_terminal(params, increments)
        # Walk from the finest level to the coarsest, coarsening as we go.
        for i in reversed(range(len(levels))):
            while increments.shape[-1] > 2 ** levels[i]:
                increments = coarsen(increments)
            for name, step in SCHEMES.items():
                diff = np.abs(exact - terminal_value(step, params, increments))
                sums[name][b, i] = diff.sum()
                squares[name][b, i] = np.sum(diff**2)

    h = np.array([params.T / 2**k for k in levels])
    results: dict[str, StrongResult] = {}
    for name in SCHEMES:
        mean = sums[name].sum(axis=0) / n_paths
        var = (squares[name].sum(axis=0) - n_paths * mean**2) / (n_paths - 1)
        results[name] = StrongResult(
            h=h,
            error=mean,
            stderr=np.sqrt(var / n_paths),
            batch_errors=sums[name] / batch_size,
        )
    return results
