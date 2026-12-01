"""Break the code on purpose and confirm that the test suite notices.

Each mutant is applied to a temporary copy of the repository, so the working
tree is never modified. A mutant counts as *killed* only when pytest exits with
code 1 (tests ran and some failed). An import or collection error does not
count.

Usage: ``python scripts/mutation_check.py``
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTEST_PASSED, PYTEST_FAILED = 0, 1


@dataclass(frozen=True)
class Mutant:
    """A single textual change that makes the code wrong."""

    name: str
    path: str
    original: str
    replacement: str


MUTANTS = [
    Mutant(
        "wrong sqrt(h): increments scaled by h",
        "sdeconv/gbm.py",
        "return np.sqrt(h) * rng.standard_normal",
        "return h * rng.standard_normal",
    ),
    Mutant(
        "wrong Milstein term: missing -h",
        "sdeconv/schemes.py",
        "s * (dw**2 - h)\n    return",
        "s * (dw**2)\n    return",
    ),
    Mutant(
        "wrong Milstein term: coefficient 1 instead of 1/2",
        "sdeconv/schemes.py",
        "correction = 0.5 * params.sigma**2",
        "correction = 1.0 * params.sigma**2",
    ),
    Mutant(
        "wrong coarsening: right variance, different Brownian path",
        "sdeconv/gbm.py",
        "return increments[..., 0::2] + increments[..., 1::2]",
        "return increments[..., 0::2] * np.sqrt(2.0)",
    ),
    Mutant(
        "wrong closed-form weak error: exp(mu*h) instead of 1 + mu*h",
        "sdeconv/weak.py",
        "(1.0 + params.mu * h) ** n",
        "np.exp(params.mu * h) ** n",
    ),
    Mutant(
        "wrong stability factor: y squared",
        "sdeconv/stability.py",
        "** 2 + np.asarray(y)\n",
        "** 2 + np.asarray(y) ** 2\n",
    ),
]


def run_tests(repo: Path) -> subprocess.CompletedProcess[str]:
    """Run pytest inside ``repo``, importing the package from that directory."""
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
        cwd=repo,
        env={**os.environ, "PYTHONPATH": str(repo), "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
    )


def copy_repo(destination: Path) -> None:
    """Copy just what the tests need."""
    ignore = shutil.ignore_patterns("__pycache__", ".pytest_cache")
    for folder in ("sdeconv", "tests"):
        shutil.copytree(ROOT / folder, destination / folder, ignore=ignore)
    shutil.copy(ROOT / "pyproject.toml", destination / "pyproject.toml")


def apply(mutant: Mutant, repo: Path) -> None:
    """Apply ``mutant``, insisting that its target text occurs exactly once."""
    target = repo / mutant.path
    source = target.read_text(encoding="utf-8")
    count = source.count(mutant.original)
    if count != 1:
        raise SystemExit(
            f"mutant '{mutant.name}' is stale: expected 1 match in "
            f"{mutant.path}, found {count}"
        )
    target.write_text(
        source.replace(mutant.original, mutant.replacement), encoding="utf-8"
    )


def main() -> int:
    """Return 0 only if the clean code passes and every mutant is killed."""
    with tempfile.TemporaryDirectory() as tmp:
        clean = Path(tmp) / "clean"
        copy_repo(clean)
        baseline = run_tests(clean)
        if baseline.returncode != PYTEST_PASSED:
            print(baseline.stdout + baseline.stderr)
            print("ERROR: tests fail on the unmodified code")
            return 1
        print("baseline: tests pass on the unmodified code")

        failures = 0
        for index, mutant in enumerate(MUTANTS):
            repo = Path(tmp) / f"mutant{index}"
            copy_repo(repo)
            apply(mutant, repo)
            result = run_tests(repo)
            lines = result.stdout.strip().splitlines()
            summary = lines[-1] if lines else result.stderr.strip()
            if result.returncode == PYTEST_FAILED:
                verdict = "KILLED  "
            else:
                verdict = "SURVIVED" if result.returncode == PYTEST_PASSED else "ERROR   "
                failures += 1
            print(f"{verdict} {mutant.name}  [{summary}]")

    print(f"{len(MUTANTS) - failures}/{len(MUTANTS)} mutants killed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
