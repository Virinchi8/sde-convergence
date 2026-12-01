"""Check the jackknife slope error bar against repeats over independent seeds.

Usage: ``python scripts/check_jackknife.py``
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sdeconv.fit import fit_loglog, jackknife_slope_stderr
from sdeconv.gbm import GBMParams
from sdeconv.strong import strong_errors
from sdeconv.weak import weak_call_errors

SEEDS = range(5000, 5040)


def main() -> None:
    """Print the spread of slopes next to the typical jackknife estimate."""
    params = GBMParams()
    cases = {
        "EM strong, 10,000 paths, k=2..9": lambda seed: strong_errors(
            params, 10_000, seed
        )["euler_maruyama"],
        "call coupled, 100,000 pairs, k=2..7": lambda seed: weak_call_errors(
            params, 100.0, 100_000, seed, range(2, 8)
        ).coupled,
    }
    for label, run in cases.items():
        slopes, estimates = [], []
        for seed in SEEDS:
            result = run(seed)
            slopes.append(fit_loglog(result.h, np.abs(result.error)).slope)
            estimates.append(jackknife_slope_stderr(result.h, result.batch_errors))
        print(
            f"{label}: sd over {len(slopes)} seeds = {np.std(slopes, ddof=1):.4f}, "
            f"median jackknife s.e. = {np.median(estimates):.4f}"
        )


if __name__ == "__main__":
    main()
