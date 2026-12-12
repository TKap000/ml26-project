"""Train, tune and evaluate XGBoost on PISA 2022 math scores using team_prep & team_report."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import root_mean_squared_error

# Allow importing from common/
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "common"))

from team_prep import (  # noqa: E402
    NOMINAL,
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

MODEL = "XGBoost"
AUTHOR = "Karl Johannes"

# Locate CSV automatically (either in repo folder or parent pisa_projekt folder)
DEFAULT_CSV = ROOT / "new_output_file_2022.csv"
PARENT_CSV = ROOT.parent / "new_output_file_2022.csv"
CSV_FILE = Path(os.environ.get("PISA_CSV", DEFAULT_CSV if DEFAULT_CSV.exists() else PARENT_CSV))


def prepare_for_xgb(X: pd.DataFrame) -> pd.DataFrame:
    """Convert nominal columns to pandas 'category' (via Int64) and downcast numerics to float32."""
    X_out = X.copy()
    for col in X_out.columns:
        if col in NOMINAL:
            X_out[col] = X_out[col].round().astype("Int64").astype("category")
        else:
            X_out[col] = X_out[col].astype("float32")
    return X_out



def run_feature_set(feature_set: str) -> None:
    t0 = time.time()
    print("\n==========================================")
    print(f"Running {MODEL} | feature_set = '{feature_set}'")
    print("==========================================")

    # 1. Load + split + sanity check
    X, y, pv = load_data(csv_path=CSV_FILE, feature_set=feature_set)
    X = prepare_for_xgb(X)
    (X_tr, y_tr, pv_tr), (X_va, y_va, pv_va), (X_te, y_te, pv_te) = split(X, y, pv)
    sanity_check(y_tr, y_va, y_te, pv_te)

    # 2. Tune max_depth on VALIDATION set (using early stopping for optimal n_estimators)
    depths = [4, 6, 8]
    val_rmse, train_rmse, models = [], [], []

    for d in depths:
        t_fit = time.time()
        m = xgb.XGBRegressor(
            n_estimators=1500,
            learning_rate=0.05,
            max_depth=d,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=20,
            tree_method="hist",
            enable_categorical=True,
            early_stopping_rounds=40,
            eval_metric="rmse",
            n_jobs=-1,
            random_state=7,
        )
        m.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va)],
            verbose=False,
        )
        v_score = root_mean_squared_error(y_va, m.predict(X_va))
        t_score = root_mean_squared_error(y_tr, m.predict(X_tr))
        val_rmse.append(v_score)
        train_rmse.append(t_score)
        models.append(m)
        print(
            f"max_depth={d:<2} | best_iter={m.best_iteration:<4} | "
            f"val RMSE={v_score:.3f} | train RMSE={t_score:.3f} ({time.time() - t_fit:.1f}s)"
        )

    best_idx = int(np.argmin(val_rmse))
    best_depth = depths[best_idx]
    best_model = models[best_idx]

    # 3. Evaluate ONCE on TEST set
    pred_test = best_model.predict(X_te)
    scores = evaluate(pred_test, pv_te)
    print(f"\nTEST ({feature_set}): {scores}")

    # 4. Feature importances (gain)
    importance = pd.Series(best_model.feature_importances_, index=X.columns)
    top = importance.sort_values(ascending=False)
    top_text = ", ".join(top.head(5).index.tolist())
    print("Top 10 features:")
    print(top.head(10).round(4))

    # 5. Save result row + standard team plots
    tag = f"{MODEL}_{feature_set}"
    params_str = f"max_depth={best_depth}, n_estimators={best_model.best_iteration}, lr=0.05"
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
        depths,
        val_rmse,
        f"{MODEL} ({feature_set})",
        fig_dir / f"{tag}_validation.png",
        param="max_depth",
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
        label="XGBoost feature importance (gain)",
    )
    print(f"Finished '{feature_set}' in {(time.time() - t0) / 60:.1f} min.")


if __name__ == "__main__":
    for fs in ["full", "school"]:
        run_feature_set(fs)
