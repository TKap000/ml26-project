"""Before / after comparison of the regularized regression on the SAME columns and SAME metric.

before = original pipeline (own data_prep.py, linear inputs, tuned on validation, retrained on train+val),
         run on the school feature set               -> outputs/before_school/
after  = improved non-linear model (splines + one-hot answers + interactions, team rules)
         on the school feature set                    -> outputs/nonlinear_school/
Both are scored on the same test set, as the mean over the 10 plausible values (team metric).

Usage (from regularized_regression/):  .venv/bin/python src/compare_before_after.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "common"))
import team_report as tr  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

t = pd.read_csv(ROOT / "outputs" / "team_results.csv")
rows = {
    "Before\n(original, linear inputs)": t[(t.model == "Lasso_before") & (t.feature_set == "school")].iloc[0],
    "After\n(non-linear inputs)": t[(t.model == "Lasso_nonlinear") & (t.feature_set == "school")].iloc[0],
}
table = pd.DataFrame({k.replace("\n", " "): {"RMSE (10-PV mean)": v.rmse_pv_mean, "MAE (10-PV mean)": v.mae_pv_mean,
                                             "R² (PV1)": v.r2, "RMSE (PV1)": v.rmse, "MAE (PV1)": v.mae}
                      for k, v in rows.items()}).T
table.loc["Change"] = table.iloc[1] - table.iloc[0]
table.round(3).to_csv(ROOT / "outputs" / "before_vs_after_school.csv")
print(table.round(3).to_string())

fig, ax = plt.subplots(figsize=(7, 4.2))
labels = list(rows)
x = np.arange(2)
rm = [rows[k].rmse_pv_mean for k in labels]
ma = [rows[k].mae_pv_mean for k in labels]
ax.bar(x - 0.2, rm, 0.38, color=tr.BLUE, label="RMSE")
ax.bar(x + 0.2, ma, 0.38, color=tr.ORANGE, label="MAE")
for xi, r, m in zip(x, rm, ma):
    ax.text(xi - 0.2, r + 0.6, f"{r:.2f}", ha="center", color=tr.INK2)
    ax.text(xi + 0.2, m + 0.6, f"{m:.2f}", ha="center", color=tr.INK2)
ax.set_xticks(x, labels)
ax.set_ylim(0, max(rm) * 1.15)
ax.set(ylabel="points on the test set (10-PV mean, lower is better)",
       title=f"Regularized regression, school features: RMSE {rm[0]:.2f} → {rm[1]:.2f} ({rm[1]-rm[0]:+.2f})")
ax.legend(frameon=False, loc="upper right")
ax.grid(axis="x", visible=False)
print("saved", tr._save(fig, ROOT / "outputs" / "before_vs_after_school.png"))
