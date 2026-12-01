"""Least-squares estimation of convergence orders on a log-log scale."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from sdeconv.gbm import FloatArray


@dataclass(frozen=True)
class LogLogFit:
    """Fit of ``log(error) = slope*log(h) + intercept``.

    ``slope_stderr`` is the textbook OLS standard error from the fit residuals.
    It measures how straight the points are. It is not a Monte Carlo error bar,
    because errors computed on shared Brownian paths are correlated.
    """

    slope: float
    intercept: float
    slope_stderr: float
    r_squared: float


def fit_loglog(h: ArrayLike, error: ArrayLike) -> LogLogFit:
    """Ordinary least squares of ``log(error)`` against ``log(h)``."""
    x = np.log(np.asarray(h, dtype=np.float64))
    err = np.asarray(error, dtype=np.float64)
    if x.shape != err.shape or x.size < 3:
        raise ValueError("need matching h and error arrays with at least 3 points")
    if np.any(err <= 0):
        raise ValueError("errors must be strictly positive (pass absolute values)")
    y = np.log(err)
    dx = x - x.mean()
    sxx = np.sum(dx**2)
    slope = np.sum(dx * (y - y.mean())) / sxx
    intercept = y.mean() - slope * x.mean()
    ss_res = np.sum((y - (slope * x + intercept)) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return LogLogFit(
        slope=float(slope),
        intercept=float(intercept),
        slope_stderr=float(np.sqrt(ss_res / (x.size - 2) / sxx)),
        r_squared=float(1.0 - ss_res / ss_tot),
    )


def local_slopes(h: ArrayLike, error: ArrayLike) -> FloatArray:
    """Observed order between each pair of neighbouring step sizes."""
    log_h = np.log(np.asarray(h, dtype=np.float64))
    log_e = np.log(np.asarray(error, dtype=np.float64))
    return np.diff(log_e) / np.diff(log_h)


def jackknife_slope_stderr(h: ArrayLike, batch_errors: FloatArray) -> float:
    """Monte Carlo standard error of a fitted slope, by the delete-one jackknife.

    ``batch_errors`` has shape ``(n_batches, n_levels)``, each row an estimate
    from the same number of independent paths. The slope is refitted with one
    batch left out at a time. Correlation between levels is handled
    automatically.

    Fitting each batch on its own would be wrong here: a single batch of a weak
    error can be mostly noise, and ``log|noise|`` says nothing about the slope.
    Leaving one batch out keeps every refit close to the full estimate. The
    result is still meaningless if the full estimate is itself mostly noise.
    """
    batches = np.asarray(batch_errors, dtype=np.float64)
    n = batches.shape[0]
    if n < 2:
        raise ValueError("need at least 2 batches")
    leave_one_out = (batches.sum(axis=0) - batches) / (n - 1)
    slopes = np.array([fit_loglog(h, np.abs(row)).slope for row in leave_one_out])
    return float(np.sqrt((n - 1) / n * np.sum((slopes - slopes.mean()) ** 2)))
