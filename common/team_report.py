"""Shared result saving and plots for all PISA 2022 math models.

Use together with team_prep.py, so every model's results are stored and drawn the same way:

    from team_prep import evaluate
    from team_report import save_result, plot_pred_vs_actual, plot_top_features, \
        plot_validation_curve, plot_model_comparison

    save_result("Lasso", "full", pred_test, pv_te, author="Nikolai")   # -> team_results.csv
    plot_pred_vs_actual(pred_test, pv_te, "Lasso", "figures/lasso_pred_vs_actual.png")
    plot_top_features(importance_series, "Lasso", "figures/lasso_top_features.png")
    plot_model_comparison("team_results.csv", "figures/model_comparison.png")
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")                      # write files, no window needed
import matplotlib.pyplot as plt  # noqa: E402

from team_prep import TARGET, evaluate  # noqa: E402

RESULTS_CSV = Path("team_results.csv")
TARGET_RMSE = 50                           # project goal

# One palette for every team figure
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.axisbelow": True, "lines.linewidth": 2, "font.size": 10, "savefig.dpi": 150,
})


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------------------
# 1. Store results in one shared table
# --------------------------------------------------------------------------------------
def save_result(model: str, feature_set: str, pred_test, pv_test: pd.DataFrame,
                author: str = "", params: str = "", val_rmse: float | None = None,
                top_features: str = "", path: str | Path = RESULTS_CSV) -> dict:
    """Score test predictions with `evaluate` and add one row to the team results CSV.

    A row for the same (model, feature_set) is replaced, so re-running a model updates it.
    `top_features`: short text for the slide, e.g. "MATHEFF (+), REPEAT (-), GRADE (+)".
    """
    row = {"model": model, "feature_set": feature_set, **evaluate(pred_test, pv_test),
           "val_rmse": None if val_rmse is None else round(float(val_rmse), 3),
           "params": params, "top_features": top_features, "author": author,
           "timestamp": datetime.now().isoformat(timespec="seconds")}
    path = Path(path)
    df = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if len(df):
        df = df[~((df.model == model) & (df.feature_set == feature_set))]
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(path, index=False)
    return row


# --------------------------------------------------------------------------------------
# 2. Plots
# --------------------------------------------------------------------------------------
def plot_pred_vs_actual(pred_test, pv_test: pd.DataFrame, name: str, path) -> Path:
    """Left: predicted vs actual PV1MATH (density). Right: histogram of the errors."""
    y = pv_test[TARGET].to_numpy()
    p = np.asarray(pred_test, dtype=float)
    resid = y - p
    m = evaluate(p, pv_test)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    hb = ax[0].hexbin(y, p, gridsize=70, cmap="Blues", mincnt=1, bins="log")
    lim = [min(y.min(), p.min()), max(y.max(), p.max())]
    ax[0].plot(lim, lim, color=INK2, linewidth=1)
    ax[0].set(xlabel=f"actual {TARGET}", ylabel="predicted",
              title=f"{name}: test set (RMSE {m['rmse']:.1f}, R² {m['r2']:.2f})")
    fig.colorbar(hb, ax=ax[0], label="students (log scale)")
    ax[1].hist(resid, bins=80, color=BLUE, edgecolor=SURF, linewidth=0.5)
    ax[1].axvline(0, color=INK2, linewidth=1)
    ax[1].set(xlabel="error (actual − predicted), points", ylabel="students",
              title=f"Errors: mean {resid.mean():.1f}, MAE {m['mae']:.1f}")
    return _save(fig, path)


def plot_top_features(importance: pd.Series, name: str, path, k: int = 20,
                      label: str | None = None, descriptions: dict[str, str] | None = None) -> Path:
    """Horizontal bars of the k most important features.

    importance: pd.Series, index = feature name, values = coefficient (signed),
                mean |SHAP|, EBM term importance, permutation importance, ...
                Signed values are drawn blue (+) / orange (−); all-positive values blue.
    descriptions: optional {feature: text} to show next to the code (e.g. from the codebook).
    """
    s = importance.dropna()
    s = s.reindex(s.abs().sort_values(ascending=False).index).head(k)[::-1]
    names = [f"{f}  {descriptions[f][:45]}" if descriptions and f in descriptions else f for f in s.index]
    signed = (s < 0).any()
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(s) + 1.2))
    ax.barh(names, s.values, color=[BLUE if v >= 0 else ORANGE for v in s.values], height=0.7)
    if signed:
        ax.axvline(0, color=INK2, linewidth=1)
    ax.set(xlabel=label or ("effect on score (points per 1 SD)" if signed else "importance"),
           title=f"{name}: top {len(s)} features")
    ax.grid(axis="y", visible=False)
    return _save(fig, path)


def plot_validation_curve(values, val_rmse, name: str, path, param: str = "hyperparameter",
                          train_rmse=None, log_x: bool = False) -> Path:
    """RMSE on validation (and train) for each tried hyperparameter value; best value marked."""
    values, val_rmse = np.asarray(values), np.asarray(val_rmse, dtype=float)
    best = int(np.argmin(val_rmse))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(values, val_rmse, color=BLUE, marker="o", markersize=4, label="validation")
    if train_rmse is not None:
        ax.plot(values, train_rmse, color=ORANGE, marker="o", markersize=4, linestyle="--", label="train")
    ax.axvline(values[best], color=INK2, linewidth=1)
    ax.annotate(f"best {param} = {values[best]:g}\nval RMSE {val_rmse[best]:.2f}",
                (values[best], val_rmse[best]), textcoords="offset points", xytext=(8, 12), color=INK2)
    if log_x:
        ax.set_xscale("log")
    ax.set(xlabel=param, ylabel="RMSE (points)", title=f"{name}: tuning on the validation set")
    ax.legend(frameon=False)
    return _save(fig, path)


def plot_model_comparison(results: str | Path | pd.DataFrame = RESULTS_CSV, path="model_comparison.png",
                          feature_set: str = "full", baseline_rmse: float | None = None) -> Path:
    """Test RMSE and MAE of every model in the team results table (one feature set)."""
    df = pd.read_csv(results) if not isinstance(results, pd.DataFrame) else results
    df = df[df.feature_set == feature_set].sort_values("rmse", ascending=False)
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(df) + 1.6))
    ax.barh(y + 0.2, df.rmse, 0.38, color=BLUE, label="RMSE")
    ax.barh(y - 0.2, df.mae, 0.38, color=ORANGE, label="MAE")
    for yi, r, a in zip(y, df.rmse, df.mae):
        for v, yy in ((r, yi + 0.2), (a, yi - 0.2)):
            ax.text(v + 0.8, yy, f"{v:.1f}", va="center", color=INK2, fontsize=9,
                    bbox=dict(facecolor=SURF, edgecolor="none", pad=0.6))
    ax.axvline(TARGET_RMSE, color=INK2, linewidth=1, linestyle="--")
    ax.text(TARGET_RMSE, -0.75, " goal 50", color=INK2, fontsize=9)
    if baseline_rmse:
        ax.axvline(baseline_rmse, color=INK2, linewidth=1, linestyle=":")
        ax.text(baseline_rmse, -0.75, "baseline ", color=INK2, fontsize=9, ha="right")
    ax.set_yticks(y, df.model)
    ax.set(xlabel="points on the test set (lower is better)",
           title=f"Model comparison, feature set '{feature_set}'")
    ax.set_ylim(-0.9, len(df) - 0.4)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    ax.grid(axis="y", visible=False)
    return _save(fig, path)
