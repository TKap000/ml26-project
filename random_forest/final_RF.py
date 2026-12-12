# Final presentation version of the Random Forest with SHAP values
# Author: Triinu Vaher

#%% Imports
import pandas as pd
import numpy as np
import itertools
from sklearn.ensemble import RandomForestRegressor
import shap
from sklearn.metrics import root_mean_squared_error, mean_absolute_error
import os
import time

import os, sys
from pathlib import Path

start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ROOT = next(p for p in [start, *start.parents] if (p / "common").is_dir())
sys.path.insert(0, str(ROOT / "common"))
os.chdir(ROOT)            # so cache/, figures/ and team_results.csv resolve from the repo root
print("repo root:", ROOT)

from team_prep import evaluate, load_data, make_encoder, sanity_check, split
from team_report import (plot_model_comparison, plot_pred_vs_actual, plot_top_features,
                         plot_validation_curve, save_result)

MODEL, FEATURE_SET, AUTHOR = "RandomForest", "school", "Triinu"

# %% Data (same for everybody)
X, y, pv = load_data(feature_set=FEATURE_SET)
(X_tr, y_tr, pv_tr), (X_va, y_va, pv_va), (X_te, y_te, pv_te) = split(X, y, pv)
sanity_check(y_tr, y_va, y_te, pv_te)

# %% Encode
enc = make_encoder(X_tr, "tree").fit(X_tr)   
cols = enc.get_feature_names_out()
A_tr, A_va, A_te = (pd.DataFrame(enc.transform(X_), columns=cols, index=X_.index)
                    for X_ in (X_tr, X_va, X_te))

#%% Resumable tuning (since the amount of combinations is large, we save the results after every fit to rf_tuning.csv)
tr_sub = A_tr.sample(50_000, random_state=7)          
rows = []
os.makedirs("cache", exist_ok=True)
TUNING_FILE = "cache/rf_tuning.csv"

grid = {"min_samples_leaf": [10, 30, 100, 200, 500],
        "max_features": [0.2, 0.33, 0.5, 0.7, 1.0],
        "max_samples": [0.3, 0.5]}
KEYS = list(grid)

rows = pd.read_csv(TUNING_FILE).to_dict("records") if os.path.exists(TUNING_FILE) else []
done = {tuple(r[k] for k in KEYS) for r in rows}
print(f"{len(done)} combinations already done")

tr_sub = A_tr.sample(50_000, random_state=7)
for combo in itertools.product(*grid.values()):
    if combo in done:
        continue
    msl, mf, ms = combo
    t0 = time.time()
    m = RandomForestRegressor(n_estimators=50, min_samples_leaf=msl, max_features=mf,
                              max_samples=ms, n_jobs=-1, random_state=7).fit(A_tr, y_tr)
    p_va = m.predict(A_va)
    rows.append({"min_samples_leaf": msl, "max_features": mf, "max_samples": ms,
                 "val_rmse": root_mean_squared_error(y_va, p_va),
                 "val_mae": mean_absolute_error(y_va, p_va),
                 "train_rmse": root_mean_squared_error(y_tr.loc[tr_sub.index], m.predict(tr_sub)),
                 "fit_s": round(time.time() - t0)})
    pd.DataFrame(rows).to_csv(TUNING_FILE, index=False)   # saved after EVERY fit
    print(rows[-1], flush=True)

tuning = pd.DataFrame(rows).sort_values("val_rmse")
bp = tuning.iloc[0]
print(tuning)


# %% Refit the best setting with more trees
import joblib

TAG = f"msl{int(bp.min_samples_leaf)}_mf{bp.max_features}_ms{bp.max_samples}_t500"
MODEL_FILE = f"cache/model_{TAG}.joblib"

if os.path.exists(MODEL_FILE):
    model = joblib.load(MODEL_FILE)
else:
    model = RandomForestRegressor(n_estimators=500, min_samples_leaf=int(bp.min_samples_leaf),
                                  max_features=float(bp.max_features), max_samples=float(bp.max_samples),
                                  n_jobs=-1, random_state=7).fit(A_tr, y_tr)
    joblib.dump(model, MODEL_FILE, compress=3)
print(f"model file: {os.path.getsize(MODEL_FILE)/1e9:.2f} GB")

val_best = root_mean_squared_error(y_va, model.predict(A_va))

# %% Score the TEST set once, with the best setting
pred = model.predict(A_te)
print("test:", evaluate(pred, pv_te))



# Since the Random Forest model was not chosen as the final modeland running the following cells is time costly, the following cells might have errors

# %% Importance: mean |SHAP| on a test subsample
A_shap = A_te.sample(500, random_state=7)
sv = shap.TreeExplainer(model).shap_values(A_shap, check_additivity=False)
importance = pd.Series(np.abs(sv).mean(axis=0), index=cols).sort_values(ascending=False)
top_text = ", ".join(f"{f}" for f in importance.head(5).index)

#%% 5. save the result row + figures
params = f"msl={int(bp.min_samples_leaf)}, mf={bp.max_features}, ms={bp.max_samples}, trees=500"
save_result(MODEL, FEATURE_SET, pred, pv_te, author=AUTHOR, params=params,
            val_rmse=val_best, top_features=top_text)

#%% Plotting
os.makedirs("figures", exist_ok=True)

# a) validation curve: min_samples_leaf on the x-axis, other two settings held at their best values
sub = (tuning[(tuning.max_features == bp.max_features) & (tuning.max_samples == bp.max_samples)]
       .sort_values("min_samples_leaf"))
plot_validation_curve(sub.min_samples_leaf.tolist(), sub.val_rmse.tolist(), MODEL,
                      f"figures/{MODEL}_validation.png", param="min_samples_leaf",
                      train_rmse=sub.train_rmse.tolist(), log_x=True)

# b) predicted vs actual on the test set
plot_pred_vs_actual(pred, pv_te, MODEL, f"figures/{MODEL}_pred_vs_actual.png")

# c) top features (mean |SHAP|, so all values are positive)
plot_top_features(importance, MODEL, f"figures/{MODEL}_top_features.png")
