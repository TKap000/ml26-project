"""Re-label coefficient tables and redraw coefficient plots from a finished run (no retraining).

Usage: .venv/bin/python src/report.py main no_cobn
"""
from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import data_prep as dp  # noqa: E402

BLUE, ORANGE, INK2, SURF = "#2a78d6", "#eb6834", "#52514e", "#fcfcfb"


def short_label(feature: str) -> str:
    if feature.startswith("COBN_S_"):
        return f"born in: {dp.country_name(feature.removeprefix('COBN_S_'))[:22]}"
    if feature.startswith("missingindicator_"):
        return f"{feature.removeprefix('missingindicator_')} [missing]"
    return feature


def plot_top_coefficients(c: pd.DataFrame, name: str, path, k: int = 25):
    c = c.head(k).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 8), facecolor=SURF)
    ax.set_facecolor(SURF)
    ax.barh([short_label(f) for f in c.feature], c.coef_points_per_SD,
            color=[BLUE if v > 0 else ORANGE for v in c.coef_points_per_SD], height=0.7)
    ax.axvline(0, color=INK2, linewidth=1)
    ax.grid(axis="x", color="#e4e3df"); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set(xlabel="coefficient (math points per 1 SD of feature)",
           title=f"{name}: {k} largest standardized coefficients (blue = higher score, orange = lower)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def relabel(run: str):
    out = dp.ROOT / "outputs" / run
    cb = dp.load_codebook()
    for f in sorted(out.glob("coefficients_*.csv")):
        name = f.stem.removeprefix("coefficients_")
        c = pd.read_csv(f)
        c["description"] = [dp.describe_feature(x, cb) for x in c.feature]
        c.to_csv(f, index=False)
        plot_top_coefficients(c, name, out / "figures" / f"top_coefficients_{name}.png")
        print("relabelled", f)


if __name__ == "__main__":
    for r in sys.argv[1:] or ["main"]:
        relabel(r)
