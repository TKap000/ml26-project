"""Data loading, feature typing, splitting and preprocessing for the PISA 2022 math model.

Split rule (project requirement): 70 % train / 15 % validation / 15 % test, using
sklearn.model_selection.train_test_split(..., random_state=7, shuffle=True).
It is done in two steps: 70/30, then the 30 % is split 50/50 into validation and test.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import os

ROOT = Path(__file__).resolve().parents[1]
# Data files are not in git. Point to them with env vars, or put them in ROOT/data/.
RAW_CSV = Path(os.environ.get("PISA_CSV", ROOT / "data" / "new_output_file_2022.csv"))
CACHE = ROOT / "data" / "pisa2022.parquet"
CODEBOOK = Path(os.environ.get("PISA_CODEBOOK", ROOT / "data" / "PISA2022_jamata_codebook_puhastatud.xlsx"))

RANDOM_STATE = 7
TARGET = "PV1MATH"

# Nominal (unordered) categorical codes -> one-hot. Everything else is treated as numeric
# (continuous indices, counts and ordered Likert-type answer codes).
NOMINAL = ["ISCEDP", "IMMIG", "COBN_S"]
# Country-specific free-text code, ~80 % sentinel values (9999999 / 9999997): not usable.
DROP = ["ST330D10WA"]
# Sentinel "missing" codes that survived the CSV export.
SENTINELS = {"COBN_S": [999999]}


def load_raw(csv_path: Path = RAW_CSV) -> pd.DataFrame:
    """Read the team CSV (cached as parquet after the first read, ~25 s -> ~1 s)."""
    if CACHE.exists():
        return pd.read_parquet(CACHE)
    df = pd.read_csv(csv_path, low_memory=False)
    CACHE.parent.mkdir(exist_ok=True)
    df.to_parquet(CACHE)
    return df


def build_xy(df: pd.DataFrame, target: str = TARGET, drop_extra: list[str] | None = None):
    """Return X (predictors only), y (target) and the 10 PV columns (for PV-robustness checks)."""
    pv_cols = [c for c in df.columns if c.startswith("PV")]
    pv_math = df[[f"PV{i}MATH" for i in range(1, 11)]]
    X = df.drop(columns=pv_cols + DROP + (drop_extra or []), errors="ignore").copy()
    for col, codes in SENTINELS.items():
        if col in X:
            X.loc[X[col].isin(codes), col] = np.nan
    return X, df[target].astype(float), pv_math


def split(X, y, pv):
    """70/15/15 split with random_state=7, shuffle=True."""
    X_tr, X_tmp, y_tr, y_tmp, pv_tr, pv_tmp = train_test_split(
        X, y, pv, test_size=0.30, random_state=RANDOM_STATE, shuffle=True)
    X_va, X_te, y_va, y_te, pv_va, pv_te = train_test_split(
        X_tmp, y_tmp, pv_tmp, test_size=0.50, random_state=RANDOM_STATE, shuffle=True)
    return (X_tr, y_tr, pv_tr), (X_va, y_va, pv_va), (X_te, y_te, pv_te)


def make_preprocessor(X: pd.DataFrame, missing_flags: bool = True) -> Pipeline:
    """Impute (median + missing-indicator flags), one-hot nominals, then standardise ALL columns.

    Standardising every output column (incl. indicators and dummies) makes the L1/L2 penalty
    treat all features on the same scale and makes coefficients comparable
    ("points of math score per 1 SD of the feature").
    """
    nominal = [c for c in NOMINAL if c in X.columns]
    numeric = [c for c in X.columns if c not in nominal]
    ct = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median", add_indicator=missing_flags), numeric),
            ("cat", Pipeline([
                ("imp", SimpleImputer(strategy="constant", fill_value=-1)),
                ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=500,
                                      sparse_output=False, drop=None)),
            ]), nominal),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([("ct", ct), ("scale", StandardScaler())])


def load_codebook() -> dict[str, str]:
    """Code -> description lookup from the cleaned team codebook."""
    try:
        cb = pd.read_excel(CODEBOOK, "Codebook")
        return dict(zip(cb["Code"].astype(str), cb["Description"].astype(str)))
    except Exception:  # codebook is optional, only used for nicer output tables
        return {}


def country_name(code: str) -> str:
    """COBN_S codes are ISO-3166 numeric country code * 100 + a 2-digit PISA suffix."""
    try:
        import pycountry
        c = pycountry.countries.get(numeric=f"{int(float(code)) // 100:03d}")
        return c.name if c else "unknown code"
    except (ImportError, ValueError):
        return "infrequent/other" if "infrequent" in code else "?"


def describe_feature(name: str, cb: dict[str, str]) -> str:
    if name.startswith("missingindicator_"):
        base = name.removeprefix("missingindicator_")
        return f"[MISSING flag] {cb.get(base, base)}"
    for nom in NOMINAL:
        if name.startswith(nom + "_"):
            val = name.removeprefix(nom + "_")
            if nom == "COBN_S":
                val = f"{val} ({country_name(val)})"
            return f"{cb.get(nom, nom)} = {val}"
    return cb.get(name, "")
