"""Build the static results page in ``site/`` from ``results.json`` and the README.

Usage: ``python scripts/build_site.py`` (also run by ``make_results.py``).
The output is committed, so hosting it needs no build step.
"""

from __future__ import annotations

import html
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_URL = "https://github.com/Virinchi8/sde-convergence"

CSS = """
:root{--bg:#f6f6f3;--surface:#fcfcfb;--ink:#0b0b0b;--muted:#52514e;--line:#e0dfd9;--link:#1d5fae}
@media (prefers-color-scheme:dark){:root{--bg:#121211;--surface:#1a1a19;--ink:#f0efec;--muted:#c3c2b7;--line:#34332f;--link:#7ab4f5}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.6 system-ui,sans-serif}
main{max-width:960px;margin:0 auto;padding:32px 16px 64px}
h1{font-size:1.7rem;line-height:1.25;margin:0 0 8px}
h2{font-size:1.2rem;margin:40px 0 12px}
p,li{max-width:72ch}
a{color:var(--link)}
.muted{color:var(--muted)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:24px 0}
.tile{background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:14px 16px}
.tile b{display:block;font-size:1.9rem;line-height:1.3}
.tile span{color:var(--muted);font-size:.85rem}
figure{margin:16px 0;background:#fcfcfb;border:1px solid var(--line);border-radius:8px;padding:8px}
figure img{display:block;width:100%;height:auto}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:.88rem;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid var(--line);padding:6px 10px;text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}
code{font-family:ui-monospace,Consolas,monospace;font-size:.92em}
"""


def inline(text: str) -> str:
    """Convert the inline Markdown used in the README: code, bold and links."""
    out = html.escape(text, quote=False)
    out = re.sub(r"`([^`]+)`", r"<code>\1</code>", out)
    out = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", out)
    return re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", r'<a href="\2">\1</a>', out)


def readme_section(readme: str, title: str) -> str:
    """Render one ``## title`` section made of paragraphs and bullet lists."""
    match = re.search(
        rf"^## {re.escape(title)}\n(.*?)(?=^## |\Z)", readme, re.MULTILINE | re.DOTALL
    )
    if not match:
        raise ValueError(f"README has no section called {title!r}")
    blocks: list[str] = []
    for chunk in re.split(r"\n\s*\n", match.group(1).strip()):
        lines = chunk.splitlines()
        if lines[0].startswith("- "):
            items: list[str] = []
            for line in lines:
                if line.startswith("- "):
                    items.append(line[2:])
                else:
                    items[-1] += " " + line.strip()
            blocks.append(
                "<ul>" + "".join(f"<li>{inline(i)}</li>" for i in items) + "</ul>"
            )
        else:
            blocks.append(f"<p>{inline(' '.join(lines))}</p>")
    return "\n".join(blocks)


def table(header: list[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{html.escape(c)}</th>" for c in header)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in row) + "</tr>"
        for row in rows
    )
    return (
        f'<div class="scroll"><table><thead><tr>{head}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>"
    )


def figure(name: str, alt: str) -> str:
    return (
        f'<figure><a href="figures/{name}"><img src="figures/{name}" '
        f'alt="{html.escape(alt)}" loading="lazy"></a></figure>'
    )


def build_site(root: Path = ROOT) -> Path:
    """Write ``site/index.html`` and copy the figures next to it."""
    results = json.loads((root / "results.json").read_text(encoding="utf-8"))
    readme = (root / "README.md").read_text(encoding="utf-8")
    site = root / "site"
    (site / "figures").mkdir(parents=True, exist_ok=True)
    for png in sorted((root / "figures").glob("*.png")):
        shutil.copyfile(png, site / "figures" / png.name)

    strong, mean, call = results["strong"], results["weak_mean"], results["weak_call"]
    labels = [f"1/{round(1 / h)}" for h in strong["h"]]

    tiles = "".join(
        f'<div class="tile"><span>{name}</span><b>{fit["slope"]:.3f}</b>'
        f"<span>theory {theory}</span></div>"
        for name, theory, fit in [
            ("EM strong slope", "0.5", strong["euler_maruyama"]["fit"]),
            ("Milstein strong slope", "1", strong["milstein"]["fit"]),
            ("EM weak slope, f(x) = x", "1", mean["fit"]),
            ("EM weak slope, call (coupled)", "1", call["coupled"]["fit_all_points"]),
        ]
    )

    strong_rows = []
    for i, label in enumerate(labels):
        row = [label]
        for name in ("euler_maruyama", "milstein"):
            block = strong[name]
            row += [
                f"{block['error'][i]:.5f}",
                f"[{block['ci95_low'][i]:.5f}, {block['ci95_high'][i]:.5f}]",
            ]
        strong_rows.append(row)

    weak_rows = []
    for i, label in enumerate(labels):
        row = [label, f"{mean['error'][i]:.6f}"]
        for key in ("plain", "coupled"):
            block = call[key]
            row += [
                f"{block['error'][i]:+.5f} ± {block['ci95_half_width'][i]:.5f}",
                block["status"][i],
            ]
        weak_rows.append(row)

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SDE Convergence: Euler-Maruyama on GBM</title>
<style>{CSS}</style>
</head>
<body>
<main>
<h1>How fast does Euler-Maruyama converge on geometric Brownian motion?</h1>
<p class="muted">dS = μS dt + σS dW with S₀ = 100, μ = 0.05, σ = 0.2, T = 1.
Step sizes h = T/2<sup>k</sup>, k = 2…9.
<a href="{REPO_URL}">Source code on GitHub</a>.</p>
<div class="tiles">{tiles}</div>

<h2>Strong error E|S_T − S_T^h|</h2>
<p>{strong["n_paths"]:,} paths. Every step size uses the same Brownian paths.</p>
{figure("strong_error.png", "Log-log plot of strong error against step size for Euler-Maruyama and Milstein")}
{table(["h", "EM error", "EM 95% CI", "Milstein error", "Milstein 95% CI"], strong_rows)}

<h2>Weak error</h2>
{figure("weak_mean.png", "Log-log plot of the closed-form weak error of the mean")}
<p>For the call with strike 100 ({call["n_antithetic_pairs"]:,} antithetic pairs),
the plain estimator is mostly Monte Carlo noise at small h. The coupled estimator
has the same expectation and much lower variance.</p>
{figure("weak_call.png", "Call weak error from the plain and coupled estimators, marking unresolved points")}
{table(["h", "f(x) = x", "Call, plain ± 95%", "Resolved", "Call, coupled ± 95%", "Resolved"], weak_rows)}

<h2>Mean-square stability</h2>
{figure("stability.png", "Mean-square stability region of Euler-Maruyama inside the region of the exact SDE")}

<h2>Failure on the CIR square-root process</h2>
{figure("cir.png", "A naive Euler-Maruyama path going negative, and the fraction of paths that fail by step size")}

<h2>What did not hold up</h2>
{readme_section(readme, "What did not hold up")}

<h2>AI assistance</h2>
{readme_section(readme, "AI assistance")}
</main>
</body>
</html>
"""
    index = site / "index.html"
    index.write_text(page, encoding="utf-8", newline="\n")
    return index


if __name__ == "__main__":
    print(f"wrote {build_site()}")
