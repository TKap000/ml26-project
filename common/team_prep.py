"""Shared data preparation and evaluation for all PISA 2022 math models.

Every model (linear, regularized, EBM, random forest, ...) imports this file, so that
  * all models see the same cleaned columns and the same rows,
  * all models use the same 70/15/15 split (random_state=7, shuffle=True),
  * all models are scored on the test set in exactly the same way.

Only the last step, turning the cleaned table into model input, differs per model family
(trees do not need one-hot encoding or scaling, linear models do). That step is fitted on
the TRAIN set only.

Quick start:

    from team_prep import load_data, split, make_encoder, evaluate

    X, y, pv = load_data(feature_set="full")          # or "school"
    (X_tr, y_tr, pv_tr), (X_va, y_va, pv_va), (X_te, y_te, pv_te) = split(X, y, pv)

    model = make_pipeline(make_encoder(X, "linear"), Ridge(alpha=562))
    model.fit(X_tr, y_tr)
    print(evaluate(model.predict(X_te), pv_te))
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# --------------------------------------------------------------------------------------
# Settings agreed by the team
# --------------------------------------------------------------------------------------
RANDOM_STATE = 7
TARGET = "PV1MATH"
PV_MATH = [f"PV{i}MATH" for i in range(1, 11)]

# Path to the team CSV (output of Puhastan_CSV.py). Override with the PISA_CSV env var.
CSV_PATH = Path(os.environ.get("PISA_CSV", "new_output_file_2022.csv"))

# Unordered category codes: must NOT be used as plain numbers.
NOMINAL = ["ISCEDP", "IMMIG", "COBN_S"]

# Columns dropped for everybody.
#   ST330D10WA: country-specific free-text code, ~79 % are "no answer" codes 9999999/9999997.
DROP_ALWAYS = ["ST330D10WA"]

# PISA "missing" codes that survived the export -> NaN.
# (Full sentinel scan over all 293 columns found only this one besides ST330D10WA.)
SENTINELS = {"COBN_S": [999999]}

# Feature set "school": DRAFT list of features that a school cannot change.
# The team still has to agree on this list (slide "Next steps").
NOT_SCHOOL_ACTIONABLE = [
    "COBN_S",    # student's country of birth
    "IMMIG",     # immigrant background
    "AGE",       # age
    "MATHEFF",   # math self-efficacy
    "MATHEF21",  # math self-efficacy, 21st-century math
]
FEATURE_SETS = {
    "full": [],                        # every questionnaire column
    "school": NOT_SCHOOL_ACTIONABLE,   # without the columns above
}


# --------------------------------------------------------------------------------------
# 1. Load and clean (same for every model)
# --------------------------------------------------------------------------------------
def load_data(csv_path: str | Path = CSV_PATH, feature_set: str = "full",
              target: str = TARGET):
    """Return X (cleaned predictors), y (target) and pv (all 10 math PVs, for scoring).

    No rows are dropped: no student answered every question, so dropping incomplete rows
    would remove the whole data set. Missing values are handled in `make_encoder`.
    """
    csv_path = Path(csv_path)
    cache = csv_path.with_suffix(".parquet")
    if cache.exists():                       # ~1 s instead of ~25 s
        df = pd.read_parquet(cache)
    else:
        df = pd.read_csv(csv_path, low_memory=False)
        try:
            df.to_parquet(cache)
        except ImportError:                  # pyarrow not installed: just skip the cache
            pass

    pv_cols = [c for c in df.columns if c.startswith("PV")]   # all PVs: math AND sub-scales
    drop = pv_cols + DROP_ALWAYS + FEATURE_SETS[feature_set]
    X = df.drop(columns=drop, errors="ignore").copy()
    for col, codes in SENTINELS.items():
        if col in X:
            X.loc[X[col].isin(codes), col] = np.nan
    return X, df[target].astype(float), df[PV_MATH]


# --------------------------------------------------------------------------------------
# 2. Split (same for every model)
# --------------------------------------------------------------------------------------
def split(X, y, pv):
    """70 % train / 15 % validation / 15 % test, random_state=7, shuffle=True."""
    X_tr, X_tmp, y_tr, y_tmp, pv_tr, pv_tmp = train_test_split(
        X, y, pv, test_size=0.30, random_state=RANDOM_STATE, shuffle=True)
    X_va, X_te, y_va, y_te, pv_va, pv_te = train_test_split(
        X_tmp, y_tmp, pv_tmp, test_size=0.50, random_state=RANDOM_STATE, shuffle=True)
    return (X_tr, y_tr, pv_tr), (X_va, y_va, pv_va), (X_te, y_te, pv_te)


# --------------------------------------------------------------------------------------
# 3. Encode (differs per model family, always fitted on TRAIN only)
# --------------------------------------------------------------------------------------
def make_encoder(X: pd.DataFrame, kind: str = "linear", missing_flags: bool = True):
    """Return an unfitted sklearn transformer. Put it in a Pipeline in front of the model.

    kind="linear": median imputation + missing flags + one-hot nominals + StandardScaler.
                   For LinearRegression / Ridge / Lasso / ElasticNet.
    kind="tree":   median imputation + missing flags + one-hot nominals, no scaling.
                   For RandomForest and other sklearn trees that cannot take NaN.
    For EBM and HistGradientBoosting (they handle NaN themselves) skip the encoder and use
    `ebm_feature_types(X)` / `categorical_mask(X)` instead.

    Missing flags: one 0/1 column per feature with gaps ("was this answer missing?").
    They carry real signal (in the regularized model RMSE 65.0 -> 62.1).
    Note: they partly reveal the student's country, because countries skip different
    questions.
    """
    nominal = [c for c in NOMINAL if c in X.columns]
    numeric = [c for c in X.columns if c not in nominal]
    ct = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median", add_indicator=missing_flags,
                                  keep_empty_features=True), numeric),
            ("cat", Pipeline([
                ("imp", SimpleImputer(strategy="constant", fill_value=-1)),
                # categories with < 500 training students are merged into one "infrequent"
                ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                      min_frequency=500, sparse_output=False)),
            ]), nominal),
        ],
        verbose_feature_names_out=False,
    )
    if kind == "linear":
        return Pipeline([("ct", ct), ("scale", StandardScaler())])
    if kind == "tree":
        return ct
    raise ValueError(f"unknown kind {kind!r}; use 'linear' or 'tree'")


def ebm_feature_types(X: pd.DataFrame) -> list[str]:
    """`feature_types` for ExplainableBoostingRegressor: nominal codes as categories."""
    return ["nominal" if c in NOMINAL else "continuous" for c in X.columns]


def categorical_mask(X: pd.DataFrame) -> list[bool]:
    """`categorical_features` for HistGradientBoostingRegressor."""
    return [c in NOMINAL for c in X.columns]


# --------------------------------------------------------------------------------------
# 4. Evaluate (same for every model)
# --------------------------------------------------------------------------------------
def evaluate(pred, pv_test: pd.DataFrame) -> dict[str, float]:
    """Score test-set predictions the same way for every model.

    rmse / mae / r2   : against PV1MATH (the number for the slide table)
    rmse_pv_mean etc. : average of the metric over the 10 plausible values
    """
    pred = np.asarray(pred, dtype=float)
    rmse = [root_mean_squared_error(pv_test[c], pred) for c in PV_MATH]
    mae = [mean_absolute_error(pv_test[c], pred) for c in PV_MATH]
    return {
        "rmse": round(rmse[0], 3),
        "mae": round(mae[0], 3),
        "r2": round(r2_score(pv_test[TARGET], pred), 4),
        "rmse_pv_mean": round(float(np.mean(rmse)), 3),
        "mae_pv_mean": round(float(np.mean(mae)), 3),
    }


def baseline(y_train, pv_test) -> dict[str, float]:
    """Median-of-train baseline, scored with `evaluate`."""
    return evaluate(np.full(len(pv_test), np.median(y_train)), pv_test)


# Reference values: everyone must get exactly these (same CSV, same split).
EXPECTED_SIZES = (429_620, 92_062, 92_062)
EXPECTED_BASELINE_RMSE = 102.521


def sanity_check(y_train, y_val, y_test, pv_test) -> None:
    """Stop with an error if your data / split differs from the team's. Run it once after `split`."""
    sizes = (len(y_train), len(y_val), len(y_test))
    assert sizes == EXPECTED_SIZES, f"split sizes {sizes} != team sizes {EXPECTED_SIZES}: different CSV or rows dropped?"
    b = baseline(y_train, pv_test)["rmse"]
    assert abs(b - EXPECTED_BASELINE_RMSE) < 0.01, \
        f"baseline RMSE {b} != {EXPECTED_BASELINE_RMSE}: different target or test set?"
    print(f"sanity check OK: split {sizes}, baseline test RMSE {b}")
