"""Baseline Explainable Boosting Machine (EBM) on PISA 2022 school-actionable math scores."""
from __future__ import annotations

import gc
import os
import sys
import time
from pathlib import Path

from interpret.glassbox import ExplainableBoostingRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "common"))

from team_prep import (  # noqa: E402
    ebm_feature_types,
    evaluate,
    load_data,
    sanity_check,
    split,
)

MODEL = "EBM_baseline"
AUTHOR = "Karl Johannes"

DEFAULT_CSV = ROOT / "new_output_file_2022.csv"
PARENT_CSV = ROOT.parent / "new_output_file_2022.csv"
CSV_FILE = Path(os.environ.get("PISA_CSV", DEFAULT_CSV if DEFAULT_CSV.exists() else PARENT_CSV))


def main() -> None:
    t0 = time.time()
    feature_set = "school"
    print("\n==========================================")
    print(f"Running {MODEL} | feature_set = '{feature_set}'")
    print("==========================================")

    X, y, pv = load_data(csv_path=CSV_FILE, feature_set=feature_set)
    feat_types = ebm_feature_types(X)

    for col in X.columns:
        if X[col].dtype == "float64":
            X[col] = X[col].astype("float32")

    (X_tr, y_tr, pv_tr), (X_va, y_va, pv_va), (X_te, y_te, pv_te) = split(X, y, pv)
    sanity_check(y_tr, y_va, y_te, pv_te)
    del X
    gc.collect()

    ebm = ExplainableBoostingRegressor(
        feature_types=feat_types,
        interactions=0,
        max_bins=64,
        max_rounds=1000,
        random_state=42,
        n_jobs=-1,
    )
    ebm.fit(X_tr, y_tr)

    preds_te = ebm.predict(X_te)
    metrics = evaluate(preds_te, pv_te)
    print(f"\n[{MODEL} | {feature_set}] Test metrics (10-PV):", metrics)
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
