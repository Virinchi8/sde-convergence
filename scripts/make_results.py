"""Regenerate every figure, ``results.json``, the README tables and the site.

Usage::

    python scripts/make_results.py            # full run, a few minutes
    python scripts/make_results.py --quick --out some/dir   # smoke test

``--quick`` uses far fewer paths and requires ``--out``, so that low-accuracy
numbers can never overwrite the published ones.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from sdeconv.cir import CIRParams, cir_exact_mean, cir_full_truncation, cir_naive_em
from sdeconv.fit import fit_loglog, jackknife_slope_stderr, local_slopes
from sdeconv.gbm import GBMParams, brownian_increments, coarsen_to
from sdeconv.stability import em_ms_factor, max_stable_step
from sdeconv.strong import Z_95, StrongResult, strong_errors
from sdeconv.weak import WeakCallResult, WeakEstimate, weak_call_errors, weak_error_mean

PARAMS = GBMParams()
STRIKE = 100.0
LEVELS = tuple(range(2, 10))
SEEDS = {"strong": 2026, "weak_call": 7919, "cir": 31337}

# Chart colours: slots 1 and 2 of a colour-blind-checked categorical palette.
BLUE, ORANGE = "#2a78d6", "#eb6834"
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3de"

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.titlelocation": "left",
        "axes.grid": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "font.size": 10,
        "lines.linewidth": 2,
    }
)


def to_list(values: Any) -> list:
    """Convert an array to a JSON-friendly list."""
    return np.asarray(values).tolist()


def fit_dict(h: np.ndarray, error: np.ndarray, batches: np.ndarray | None = None) -> dict:
    """Fit a slope and attach its Monte Carlo standard error when available."""
    out = asdict(fit_loglog(h, np.abs(error)))
    out["slope_mc_stderr"] = (
        None if batches is None else jackknife_slope_stderr(h, batches)
    )
    return out


def strong_dict(result: StrongResult) -> dict:
    return {
        "error": to_list(result.error),
        "stderr": to_list(result.stderr),
        "ci95_low": to_list(result.ci_low),
        "ci95_high": to_list(result.ci_high),
        "local_slopes": to_list(local_slopes(result.h, result.error)),
        "fit": fit_dict(result.h, result.error, result.batch_errors),
        # The same fit without the two coarsest step sizes.
        "fit_without_two_coarsest": fit_dict(
            result.h[2:], result.error[2:], result.batch_errors[:, 2:]
        ),
    }


def weak_estimate_dict(estimate: WeakEstimate, reference: np.ndarray) -> dict:
    """``reference`` is the best available size of the true weak error."""
    resolved = estimate.half_width < np.abs(reference)
    excludes_zero = np.abs(estimate.error) > estimate.half_width
    # "marginal": noise is below the weak error, yet this interval covers zero.
    status = np.where(resolved, np.where(excludes_zero, "yes", "marginal"), "no")
    return {
        "error": to_list(estimate.error),
        "stderr": to_list(estimate.stderr),
        "ci95_half_width": to_list(estimate.half_width),
        "resolved": to_list(resolved),
        "ci95_excludes_zero": to_list(excludes_zero),
        "status": to_list(status),
        "sign_changes": int(np.sum(np.diff(np.sign(estimate.error)) != 0)),
    }


def weak_call_dict(result: WeakCallResult, n_pairs: int) -> dict:
    h = result.plain.h
    reference = result.coupled.error
    plain = weak_estimate_dict(result.plain, reference)
    coupled = weak_estimate_dict(result.coupled, reference)

    # Fit each estimator to all of its points, resolved or not. The plain fit
    # gets no Monte Carlo s.e.: with points that are pure noise it has no meaning.
    plain["fit_all_points"] = fit_dict(h, result.plain.error)
    mask = np.array(plain["resolved"])
    plain["fit_resolved_points_only"] = (
        fit_dict(h[mask], result.plain.error[mask]) if mask.sum() >= 3 else None
    )
    coupled["fit_all_points"] = fit_dict(h, reference, result.coupled.batch_errors)
    coupled["fit_without_two_coarsest"] = fit_dict(
        h[2:], reference[2:], result.coupled.batch_errors[:, 2:]
    )
    coupled["local_slopes"] = to_list(local_slopes(h, np.abs(reference)))
    # Pairs the plain estimator would need for its half-width to equal the error.
    plain["pairs_needed_to_resolve"] = to_list(
        n_pairs * (result.plain.half_width / np.abs(reference)) ** 2
    )
    return {
        "strike": STRIKE,
        "n_antithetic_pairs": n_pairs,
        "black_scholes": result.black_scholes,
        "h": to_list(h),
        "plain": plain,
        "coupled": coupled,
        "antithetic_variance_ratio": to_list(result.antithetic_variance_ratio),
    }


def cir_experiment(n_paths: int) -> tuple[dict, dict]:
    """Failure rate of naive EM, and the mean under full truncation."""
    cases = {"feller_violated": CIRParams(), "feller_satisfied": CIRParams(xi=0.3)}
    levels = range(4, 11)
    summary: dict[str, Any] = {"n_paths": n_paths, "h": [], "cases": {}}
    summary["h"] = [CIRParams().T / 2**k for k in levels]
    example: dict[str, np.ndarray] = {}

    for name, params in cases.items():
        rng = np.random.default_rng(SEEDS["cir"])
        fine = brownian_increments(rng, n_paths, 2 ** max(levels), params.T)
        failed, mean, stderr = [], [], []
        for k in levels:
            dw = coarsen_to(fine, 2**k)
            naive = cir_naive_em(params, dw)
            bad = np.any(~(naive >= 0), axis=1)  # negative or NaN
            fixed = cir_full_truncation(params, dw)
            failed.append(float(bad.mean()))
            mean.append(float(fixed[:, -1].mean()))
            stderr.append(float(fixed[:, -1].std(ddof=1) / np.sqrt(n_paths)))
            if name == "feller_violated" and k == 6:
                # The first failing path that dies mid-way makes the clearest plot.
                first_bad = np.argmax(naive < 0, axis=1)
                row = int(np.flatnonzero((first_bad > 16) & (first_bad < 48))[0])
                example = {
                    "t": np.linspace(0, params.T, 2**k + 1),
                    "naive": naive[row],
                    "fixed": fixed[row],
                }
        summary["cases"][name] = {
            "params": asdict(params),
            "naive_failure_fraction": failed,
            "full_truncation_mean_vT": mean,
            "full_truncation_stderr": stderr,
            "exact_mean_vT": cir_exact_mean(params, params.T),
        }
    return summary, example


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=160, metadata={"Software": None})
    plt.close(fig)


def reference_line(ax: plt.Axes, h: np.ndarray, anchor: float, order: float) -> None:
    """Draw a dashed ``h**order`` guide through ``(h[0], anchor)``."""
    ax.loglog(h, anchor * (h / h[0]) ** order, "--", color=MUTED, lw=1)
    ax.annotate(
        f"slope {order:g}",
        (h[-1], anchor * (h[-1] / h[0]) ** order),
        textcoords="offset points",
        xytext=(4, -10),
        fontsize=8,
        color=MUTED,
    )


def plot_strong(results: dict[str, StrongResult], data: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    styles = {
        "euler_maruyama": ("Euler-Maruyama", BLUE, "o", 0.5),
        "milstein": ("Milstein", ORANGE, "s", 1.0),
    }
    for name, (label, colour, marker, order) in styles.items():
        r = results[name]
        slope = data[name]["fit"]["slope"]
        ax.errorbar(
            r.h, r.error, yerr=Z_95 * r.stderr, color=colour, marker=marker,
            ms=5, capsize=3, label=f"{label} (fitted slope {slope:.3f})",
        )
        reference_line(ax, r.h, r.error[0] * 0.6, order)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("step size h")
    ax.set_ylabel(r"$E\,|S_T - S_T^h|$")
    ax.set_title("Strong error with 95% confidence intervals")
    ax.legend(loc="upper left")
    save(fig, path)


def plot_weak_mean(h: np.ndarray, error: np.ndarray, slope: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.loglog(h, np.abs(error), "o-", color=BLUE, ms=5,
              label=f"closed form (fitted slope {slope:.3f})")
    reference_line(ax, h, np.abs(error)[0] * 0.55, 1.0)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("step size h")
    ax.set_ylabel(r"$|E[S_T^h] - E[S_T]|$")
    ax.set_title("Weak error for f(x) = x, no simulation")
    ax.legend(loc="upper left")
    save(fig, path)


def plot_weak_call(result: WeakCallResult, data: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), sharey=True)
    panels = [
        (axes[0], result.plain, data["plain"], ORANGE,
         "Plain antithetic minus Black-Scholes"),
        (axes[1], result.coupled, data["coupled"], BLUE,
         "Coupled difference on the same path"),
    ]
    floor = np.abs(result.coupled.error).min() / 6
    for ax, est, info, colour, title in panels:
        size = np.abs(est.error)
        status = np.array(info["status"])
        # Error bars are clipped at the axis floor so they survive the log scale.
        lower = size - np.maximum(size - est.half_width, floor)
        ax.errorbar(est.h, size, yerr=[np.maximum(lower, 0), est.half_width],
                    fmt="none", ecolor=colour, elinewidth=1.2, capsize=3)
        ax.plot(est.h, size, "-", color=colour, lw=1)
        markers = {
            "yes": ({"mfc": colour}, "resolved"),
            "marginal": ({"mfc": colour, "fillstyle": "left",
                          "markerfacecoloralt": SURFACE},
                         "marginal: 95% CI includes zero"),
            "no": ({"mfc": SURFACE}, "NOT resolved: noise exceeds error"),
        }
        for key, (style, label) in markers.items():
            pick = status == key
            if pick.any():
                ax.plot(est.h[pick], size[pick], "o", ls="none", mec=colour,
                        mew=1.5, ms=8, label=label, **style)
        reference_line(ax, est.h, np.abs(result.coupled.error)[0] * 0.35, 1.0)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_ylim(bottom=floor)
        ax.set_xlabel("step size h")
        ax.set_title(title)
        ax.legend(loc="upper left")
    axes[0].set_ylabel("|call weak error|")
    save(fig, path)


def plot_stability(path: Path) -> None:
    x = np.linspace(-3.0, 0.75, 600)
    top = 2.2
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.fill_between(x, 0, np.clip(-2 * x, 0, top), color=ORANGE, alpha=0.16, lw=0)
    em_top = np.clip(1 - (1 + x) ** 2, 0, None)
    ax.fill_between(x, 0, em_top, color=BLUE, alpha=0.4, lw=0)
    ax.plot(x[x <= 0], -2 * x[x <= 0], color=ORANGE, label="exact SDE: stable below y = -2x")
    inside = (x >= -2) & (x <= 0)
    ax.plot(x[inside], em_top[inside], color=BLUE,
            label=r"EM: stable below y = 1 - (1 + x)$^2$")
    ax.text(-1.0, 0.45, "EM stable", ha="center", color=INK)
    ax.text(-2.35, 1.75, "SDE stable,\nEM unstable", ha="center", color=INK)
    bx, by = PARAMS.mu / 4, PARAMS.sigma**2 / 4
    ax.plot(bx, by, "D", color=INK, ms=6, clip_on=False, zorder=5)
    ax.annotate("base parameters, h = 1/4\n(both grow, since mu > 0)", (bx, by),
                xytext=(0.04, 0.32), fontsize=8, color=MUTED,
                arrowprops={"arrowstyle": "->", "color": MUTED})
    ax.set_xlim(-3.0, 0.75)
    ax.set_ylim(0, top)
    ax.set_xlabel(r"x = $\mu h$")
    ax.set_ylabel(r"y = $\sigma^2 h$")
    ax.set_title("Mean-square stability regions")
    ax.legend(loc="upper right")
    save(fig, path)


def plot_cir(summary: dict, example: dict, path: Path) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.4, 4.2))
    t, naive, fixed = example["t"], example["naive"], example["fixed"]
    died = int(np.argmax(naive < 0))
    left.axhline(0, color=INK, lw=0.8)
    left.plot(t, fixed, color=BLUE, label="full truncation")
    left.plot(t[: died + 1], naive[: died + 1], "--", color=ORANGE, label="naive EM")
    left.plot(t[died], naive[died], "X", color=ORANGE, ms=10)
    left.annotate("v < 0: the next sqrt(v) is NaN", (t[died], naive[died]),
                  xytext=(0.52, 0.55), textcoords="axes fraction", fontsize=8,
                  color=MUTED, va="top",
                  arrowprops={"arrowstyle": "->", "color": MUTED})
    left.set_xlabel("t")
    left.set_ylabel("v")
    left.set_title("One path, same increments, h = 1/64")
    left.legend(loc="upper right", bbox_to_anchor=(1.0, 0.9))

    h = np.array(summary["h"])
    cases = [("feller_violated", ORANGE, "o", "Feller violated (xi = 0.6)"),
             ("feller_satisfied", BLUE, "s", "Feller satisfied (xi = 0.3)")]
    for name, colour, marker, label in cases:
        right.plot(h, summary["cases"][name]["naive_failure_fraction"],
                   marker=marker, ms=5, color=colour, label=label)
    right.set_xscale("log", base=2)
    right.set_ylim(-0.02, 1.02)
    right.set_xlabel("step size h")
    right.set_ylabel("fraction of paths")
    right.set_title("Naive EM paths that go negative")
    right.legend(loc="center left")
    save(fig, path)


# ---------------------------------------------------------------------------
# README tables
# ---------------------------------------------------------------------------


def h_label(h: float) -> str:
    return f"1/{round(1 / h)}"


def status_text(status: str) -> str:
    return status if status == "yes" else f"**{status}**"


def markdown_tables(results: dict) -> str:
    strong, mean, call = results["strong"], results["weak_mean"], results["weak_call"]
    em, mil = strong["euler_maruyama"], strong["milstein"]
    out = ["### Fitted slopes", "",
           "| Quantity | Theory | Fitted slope | Monte Carlo s.e. of slope |",
           "|---|---|---|---|"]
    rows = [
        ("EM strong", "0.5", em["fit"]),
        ("Milstein strong", "1", mil["fit"]),
        ("EM weak, f(x) = x (closed form)", "1", mean["fit"]),
        ("EM weak, call: coupled estimator", "1", call["coupled"]["fit_all_points"]),
        ("EM weak, call: plain antithetic, all points (**not reliable**)", "1",
         call["plain"]["fit_all_points"]),
    ]
    for name, theory, fit in rows:
        err = fit["slope_mc_stderr"]
        if err is not None:
            err_text = f"{err:.4f}"
        elif "closed form" in name:
            err_text = "none (no simulation)"
        else:
            err_text = "not meaningful"
        out.append(f"| {name} | {theory} | {fit['slope']:.4f} | {err_text} |")

    out += ["", f"### Strong error ({strong['n_paths']:,} paths)", "",
            "| h | EM error | s.e. | 95% CI | Milstein error | s.e. | 95% CI |",
            "|---|---|---|---|---|---|---|"]
    for i, h in enumerate(strong["h"]):
        cells = [h_label(h)]
        for block in (em, mil):
            cells += [f"{block['error'][i]:.5f}", f"{block['stderr'][i]:.5f}",
                      f"[{block['ci95_low'][i]:.5f}, {block['ci95_high'][i]:.5f}]"]
        out.append("| " + " | ".join(cells) + " |")

    plain, coupled = call["plain"], call["coupled"]
    out += ["", "### Weak error", "",
            f"Call values use {call['n_antithetic_pairs']:,} antithetic pairs. "
            f"Black-Scholes price: {call['black_scholes']:.6f}. "
            "Errors are signed (scheme minus exact); ± is the 95% half-width. "
            "**marginal**: the half-width is below the weak error, but only "
            "just, and this estimate's own interval includes zero.", "",
            "| h | f(x) = x (exact) | Call, plain antithetic | Resolved? "
            "| Call, coupled | Resolved? |",
            "|---|---|---|---|---|---|"]
    for i, h in enumerate(call["h"]):
        out.append(
            f"| {h_label(h)} | {mean['error'][i]:.6f} "
            f"| {plain['error'][i]:+.5f} ± {plain['ci95_half_width'][i]:.5f} "
            f"| {status_text(plain['status'][i])} "
            f"| {coupled['error'][i]:+.6f} ± {coupled['ci95_half_width'][i]:.6f} "
            f"| {status_text(coupled['status'][i])} |"
        )
    return "\n".join(out)


def update_readme(readme: Path, tables: str) -> None:
    start, end = "<!-- results:start -->", "<!-- results:end -->"
    text = readme.read_text(encoding="utf-8")
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    readme.write_text(
        f"{head}{start}\n{tables}\n{end}{tail}", encoding="utf-8", newline="\n"
    )


# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="smoke test")
    parser.add_argument("--out", type=Path, help="output directory (default: repo)")
    args = parser.parse_args()
    if args.quick and args.out is None:
        parser.error("--quick requires --out")
    out = (args.out or ROOT).resolve()
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    n_strong = 10_000 if args.quick else 200_000
    n_pairs = 40_000 if args.quick else 4_000_000
    n_cir = 2_000 if args.quick else 20_000

    print(f"strong error: {n_strong:,} paths")
    strong = strong_errors(PARAMS, n_strong, SEEDS["strong"], LEVELS)
    strong_data = {name: strong_dict(r) for name, r in strong.items()}
    h = strong["euler_maruyama"].h

    n_steps = np.array([2**k for k in LEVELS])
    mean_error = weak_error_mean(PARAMS, n_steps)
    mean_data = {
        "h": to_list(h),
        "error": to_list(mean_error),
        "local_slopes": to_list(local_slopes(h, np.abs(mean_error))),
        "fit": fit_dict(h, mean_error),
    }

    print(f"call weak error: {n_pairs:,} antithetic pairs (the slow part)")
    call = weak_call_errors(PARAMS, STRIKE, n_pairs, SEEDS["weak_call"], LEVELS)
    call_data = weak_call_dict(call, n_pairs)

    print(f"CIR demonstration: {n_cir:,} paths")
    cir_data, example = cir_experiment(n_cir)

    results = {
        "gbm_params": asdict(PARAMS),
        "seeds": SEEDS,
        "strong": {"n_paths": n_strong, "h": to_list(h), **strong_data},
        "weak_mean": mean_data,
        "weak_call": call_data,
        "stability": {
            "base_params_factor_at_h_quarter": float(
                em_ms_factor(PARAMS.mu / 4, PARAMS.sigma**2 / 4)
            ),
            "base_params_max_stable_h": max_stable_step(PARAMS.mu, PARAMS.sigma),
        },
        "cir": cir_data,
    }
    (out / "results.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    plot_strong(strong, strong_data, figures / "strong_error.png")
    plot_weak_mean(h, mean_error, mean_data["fit"]["slope"], figures / "weak_mean.png")
    plot_weak_call(call, call_data, figures / "weak_call.png")
    plot_stability(figures / "stability.png")
    plot_cir(cir_data, example, figures / "cir.png")

    if args.out is None:
        update_readme(ROOT / "README.md", markdown_tables(results))
        from build_site import build_site

        build_site(ROOT)

    print("\nFitted slopes")
    for label, fit in [
        ("EM strong        ", strong_data["euler_maruyama"]["fit"]),
        ("Milstein strong  ", strong_data["milstein"]["fit"]),
        ("EM weak, mean    ", mean_data["fit"]),
        ("EM weak, call    ", call_data["coupled"]["fit_all_points"]),
        ("(plain call, all)", call_data["plain"]["fit_all_points"]),
    ]:
        err = fit["slope_mc_stderr"]
        print(f"  {label} {fit['slope']:.4f}" + (f"  (MC s.e. {err:.4f})" if err else ""))


if __name__ == "__main__":
    main()
