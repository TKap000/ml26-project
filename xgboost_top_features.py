from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

top_features = pd.Series({
    "Weekly class periods (ST059Q02JA)": 0.0518,
    "Grade repetition (REPEAT)": 0.0427,
    "Digital devices in IT class (IC173Q04JA)": 0.0363,
    "Stress resistance (STRESAGR)": 0.0282,
    "Teacher interest in learning (ST297Q03JA)": 0.0260,
}).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(8, 4.3), dpi=200)
bars = ax.barh(top_features.index, top_features.values, color="#1f77b4", height=0.58)

fig.suptitle("XGBoost: Top 5 features", fontsize=14, fontweight="bold", y=0.96)
ax.set_xlabel("Feature importance (gain)", fontsize=12)
ax.tick_params(axis="both", labelsize=11.5)
ax.grid(axis="x", linestyle="--", alpha=0.4)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.set_xlim(0, 0.060)

for bar in bars:
    w = bar.get_width()
    ax.text(w + 0.0008, bar.get_y() + bar.get_height() / 2, f"{w:.4f}", va="center", fontsize=11)

plt.tight_layout(rect=[0, 0, 1, 0.92])
out_path = FIG_DIR / "XGBoost_school_top5_features.png"
plt.savefig(out_path)
print(f"Saved: {out_path}")
