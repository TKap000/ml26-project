"""Train, tune and evaluate Explainable Boosting Machine (EBM) on PISA 2022 math scores."""
from __future__ import annotations

import gc
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from interpret.glassbox import ExplainableBoostingRegressor
from sklearn.metrics import root_mean_squared_error

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "common"))

from team_prep import (  # noqa: E402
    ebm_feature_types,
    evaluate,
    load_data,
    sanity_check,
    split,
)
from team_report import (  # noqa: E402
    plot_pred_vs_actual,
    plot_top_features,
    plot_validation_curve,
    save_result,
)

MODEL = "EBM"
AUTHOR = "Karl Johannes"

DEFAULT_CSV = ROOT / "new_output_file_2022.csv"
PARENT_CSV = ROOT.parent / "new_output_file_2022.csv"
CSV_FILE = Path(os.environ.get("PISA_CSV", DEFAULT_CSV if DEFAULT_CSV.exists() else PARENT_CSV))


def run_feature_set(feature_set: str) -> None:
    t0 = time.time()
    print("\n==========================================")
    print(f"Running {MODEL} | feature_set = '{feature_set}'")
    print("==========================================")

    # 1. Load + split + sanity check
    X, y, pv = load_data(csv_path=CSV_FILE, feature_set=feature_set)
    feat_types = ebm_feature_types(X)

    for col in X.columns:
        if X[col].dtype == "float64":
            X[col] = X[col].astype("float32")

    (X_tr, y_tr, pv_tr), (X_va, y_va, pv_va), (X_te, y_te, pv_te) = split(X, y, pv)
    sanity_check(y_tr, y_va, y_te, pv_te)
    del X
    gc.collect()

    # 2. Tune interactions on VALIDATION set
    interaction_options = list((0, 10))
    val_rmse, train_rmse, models = [], [], []

    for inter in interaction_options:
        t_fit = time.time()
        m = ExplainableBoostingRegressor(
            feature_types=feat_types,
            interactions=inter,
            outer_bags=2,
            max_bins=128,
            random_state=7,
            n_jobs=2,
        )
        m.fit(X_tr, y_tr)
        v_score = root_mean_squared_error(y_va, m.predict(X_va))
        t_score = root_mean_squared_error(y_tr, m.predict(X_tr))
        val_rmse.append(v_score)
        train_rmse.append(t_score)
        models.append(m)
        print(
            f"interactions={inter:<2} | val RMSE={v_score:.3f} | "
            f"train RMSE={t_score:.3f} ({(time.time() - t_fit) / 60:.1f} min)"
        )

    best_idx = int(np.argmin(val_rmse))
    best_inter = interaction_options[best_idx]
    best_model = models[best_idx]

    # 3. Evaluate ONCE on TEST set
    pred_test = best_model.predict(X_te)
    scores = evaluate(pred_test, pv_te)
    print(f"\nTEST ({feature_set}): {scores}")

    # 4. Feature importances
    importance = pd.Series(best_model.term_importances(), index=best_model.term_names_)
    top = importance.sort_values(ascending=False)
    top_text = ", ".join(top.head(5).index.tolist())
    print("Top 10 terms:")
    print(top.head(10).round(4))

    # 5. Save result row + standard team plots
    tag = f"{MODEL}_{feature_set}"
    params_str = f"interactions={best_inter}, max_bins=128, outer_bags=2"
    save_result(
        MODEL,
        feature_set,
        pred_test,
        pv_te,
        author=AUTHOR,
        params=params_str,
        val_rmse=val_rmse[best_idx],
        top_features=top_text,
        path=ROOT / "team_results.csv",
    )

    fig_dir = ROOT / "figures"
    plot_validation_curve(
        interaction_options,
        val_rmse,
        f"{MODEL} ({feature_set})",
        fig_dir / f"{tag}_validation.png",
        param="interactions",
        train_rmse=train_rmse,
    )
    plot_pred_vs_actual(
        pred_test,
        pv_te,
        f"{MODEL} ({feature_set})",
        fig_dir / f"{tag}_pred_vs_actual.png",
    )
    plot_top_features(
        importance,
        f"{MODEL} ({feature_set})",
        fig_dir / f"{tag}_top_features.png",
        k=20,
        label="EBM term importance (mean abs score)",
    )
    print(f"Finished '{feature_set}' in {(time.time() - t0) / 60:.1f} min.")


if __name__ == "__main__":
    for fs in ["full", "school"]:
        run_feature_set(fs)
