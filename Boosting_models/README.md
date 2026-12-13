# Tree-Based & Boosting Models

### Scripts
* `xgboost_model.py`: Trains and evaluates `XGBRegressor` (`max_depth` in `[4, 6, 8]`, `learning_rate=0.05`, early stopping) on both `full` and `school` feature sets using `common/team_prep.py`.
* `ebm_model.py`: Trains and evaluates tuned `ExplainableBoostingRegressor` (`interactions` in `[0, 10]`, `max_bins=128`) with categorical feature handling on both `full` and `school` feature sets.
* `ebm_baseline.py`: Evaluates an untuned baseline `ExplainableBoostingRegressor` (`interactions=0`, `max_bins=64`, `max_rounds=1000`) on the `school` feature set for a direct before/after comparison.
* `xgboost_top_features.py`: Plots the top 5 feature importances (`figures/XGBoost_school_top5_features.png`) with decoded PISA variable names.

### Test Results Summary (10-PV Mean)

*Note: `school` (287 features) includes only variables directly actionable within the school environment, whereas `full` (292 features) also includes five non-school student background factors (`COBN_S`, `IMMIG`, `AGE`, `MATHEFF`, `MATHEF21`).*

| Model | Feature Set | Test RMSE (10-PV) | Test MAE (10-PV) | Test R² (`PV1MATH`) |
| :--- | :--- | :---: | :---: | :---: |
| **XGBoost** | `full` | 55.78 | 43.76 | 0.704 |
| **XGBoost** | `school` | **58.49** | **45.93** | **0.673** |
| **EBM (tuned)** | `full` | 59.00 | 46.45 | 0.667 |
| **EBM (tuned)** | `school` | 62.56 | 49.33 | 0.625 |
| **EBM (baseline)** | `school` | 63.04 | 49.69 | 0.619 |
