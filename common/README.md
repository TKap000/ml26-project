# Shared data preparation (`team_prep.py`)

## In short: what was missing, and how we fix it

Each of us cleaned the data in our own way, so the models in the slide table were not
working with the same data. All of us use the same rows and the same split, so the
problems come from how each person prepared the columns:

| Who | What was missing |
|---|---|
| **Linear regression (Kaspar)** | Columns that are more than 20 % empty were removed. Most PISA questions were asked only in some countries, so 249 of 293 columns were thrown away and the model saw only **44**. This is the main reason for its RMSE of 85.8. The same linear regression on all columns gets **62.1**. |
| **EBM (Karl Johannes)** | **1.** "No answer" codes were left in as if they were real numbers: 9999999 in `ST330D10WA` (79 % of that column) and 999999 in `COBN_S`. **2.** Country of birth was used as a plain number (code 840 looks "bigger" than 233), so country shows up as the most important feature. **3.** No tuning, and interactions were turned off. |
| **Random forest (Triinu)** | Country, school programme and immigrant codes were used as plain numbers. Empty answers were filled with the median, with no note that they were empty, so the model cannot learn from *which* questions were skipped. Its test score was averaged over 10 PVs while everyone else used PV1. |
| **Regularized regression (Nikolai)** | The cleaning was fine, but the model was retrained on train + validation while the others trained on train only, so the testing was not exactly the same. |

**How this file solves it.** Everyone loads the data through this one file instead of
cleaning it themselves:

1. **The same cleaning for all:**
   - "No answer" codes become real missing values.
   - The broken column `ST330D10WA` is removed.
   - No columns or rows are thrown away just because they have gaps.
2. **A "was missing" flag per column.** Skipping a question is itself useful information
   (it improved the regularized model from 65.0 to 62.1).
3. **Codes treated as categories,** not numbers.
4. **Only the last step differs per model:** linear models get scaled, one-hot encoded
   data, and EBM gets the data with the categories marked. Trees don't need scaling and
   linear models do, so this is the one place where models should differ.
5. **One scoring function and one testing rule** (train → tune on validation → test
   once), so the numbers in the slide table are finally comparable.
6. **Two feature sets, "full" and "school".** This answers the slide's question of what
   happens if we drop features that a school cannot change.

**Proposal:** every model imports this one file. Then all models use the same cleaned
data, the same split and the same scoring, and the numbers in the slide table can be
compared fairly.

## Details: how each model prepared the data before

Before this file, each model cleaned the data differently:

| | Linear reg. | Regularized | EBM | RF + SHAP |
|---|---|---|---|---|
| Features | 44 (drops columns <80 % filled) | 292 | 293 | 292 |
| `ST330D10WA` (79 % "no answer" codes) | kept as number | dropped | kept as number | dropped |
| `COBN_S` = 999999 (missing code) | kept as number | → missing | kept as number | → missing |
| Country / programme / immigrant codes | used as numbers | one-hot | used as numbers | used as numbers |
| Missing values | median | median + missing flags | native | median |
| Scored against | PV1 | PV1 | PV1 | mean of 10 PVs |

The split is already identical for everybody (same CSV, `random_state=7`, no rows dropped).

## What the file does

1. **`load_data(feature_set=...)`**: the same cleaning for everybody:
   - drops all PV columns from the inputs,
   - drops `ST330D10WA`,
   - turns `COBN_S` code 999999 into missing,
   - drops **no rows**.

   Feature sets:
   - `"full"`: all 292 features.
   - `"school"`: without features a school cannot change. The list is still a **draft**:
     `COBN_S, IMMIG, AGE, MATHEFF, MATHEF21`. Edit `NOT_SCHOOL_ACTIONABLE` once the team agrees.
2. **`split(X, y, pv)`**: 70 / 15 / 15, `random_state=7`, `shuffle=True`.
3. **`make_encoder(X, kind)`**: the only model-specific part, always fitted on train only.
   - `"linear"`: median + missing flags + one-hot (`ISCEDP`, `IMMIG`, `COBN_S`) + scaling
   - `"tree"`: the same without scaling (RandomForest)
   - EBM / HistGradientBoosting: no encoder (they handle missing values natively); pass
     `feature_types=ebm_feature_types(X)` / `categorical_features=categorical_mask(X)` so that
     country codes are treated as categories, not numbers.
4. **`evaluate(pred, pv_test)`**: the same scores for everybody:
   - `rmse`, `mae`, `r2` against PV1MATH (**use these in the slide table**),
   - `rmse_pv_mean`, `mae_pv_mean`, averaged over all 10 PVs.

   `baseline(y_train, pv_test)` gives the median baseline.

## Agreed testing process

- Fit on **train**, choose hyperparameters on **validation**, score **test** once.
- No retraining on train + validation (it changed RMSE by only 0.006).
- A single validation set is enough: with 430 k training rows, validation and test differ by
  less than 0.5 RMSE for every model. 5-fold CV would make RF and EBM ~5× slower for no gain.
- Report both feature sets, `full` and `school`.

## Usage

Put `team_prep.py` next to your script (or add `common/` to the path) and point it to the CSV:

```bash
export PISA_CSV=/path/to/new_output_file_2022.csv
```

The default is `new_output_file_2022.csv` in the current folder. After the first run, a
`.parquet` copy is saved next to the CSV, which makes loading ~20× faster.

```python
from sklearn.pipeline import make_pipeline
from team_prep import load_data, split, make_encoder, evaluate, baseline, ebm_feature_types

X, y, pv = load_data(feature_set="full")            # or "school"
(X_tr, y_tr, pv_tr), (X_va, y_va, pv_va), (X_te, y_te, pv_te) = split(X, y, pv)
print("baseline", baseline(y_tr, pv_te))
```

```python
# Linear / Ridge / Lasso
from sklearn.linear_model import LinearRegression
model = make_pipeline(make_encoder(X, "linear"), LinearRegression()).fit(X_tr, y_tr)
print(evaluate(model.predict(X_te), pv_te))
```

```python
# Random forest
from sklearn.ensemble import RandomForestRegressor
model = make_pipeline(make_encoder(X, "tree"),
                      RandomForestRegressor(n_estimators=100, max_features=0.33,
                                            min_samples_leaf=10, n_jobs=-1, random_state=7))
```

```python
# EBM
from interpret.glassbox import ExplainableBoostingRegressor
model = ExplainableBoostingRegressor(feature_types=ebm_feature_types(X), random_state=7)
model.fit(X_tr, y_tr)
```

Feature names after encoding (for coefficients, SHAP, ...):
`model[0].get_feature_names_out()`. Missing flags appear as `missingindicator_<column>`.

## Step by step: train, validate and report a model

A complete, runnable version of these steps is in [`example_model.py`](example_model.py) (Ridge). Copy it and
swap in your own model.

| # | Step | Code | Check |
|---|---|---|---|
| 1 | Load + split | `load_data(feature_set)`, `split(X, y, pv)` | – |
| 2 | **Sanity check** | `sanity_check(y_tr, y_va, y_te, pv_te)` | prints `sanity check OK`; stops with an error if your split or test set differs from the team's (sizes must be 429 620 / 92 062 / 92 062, baseline RMSE 102.521) |
| 3 | **Tune** | fit on `X_tr`, compare settings by RMSE on `X_va` | never look at the test set while tuning |
| 4 | **Test once** | `evaluate(best_model.predict(X_te), pv_te)` | RMSE / MAE / R² against PV1 + averages over 10 PVs |
| 5 | **Save the result** | `save_result(...)` | adds one row to `team_results.csv` |
| 6 | **Plots** | `team_report` plot functions (below) | same style for every model |
| 7 | Repeat with `feature_set="school"` | – | – |

```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.pipeline import make_pipeline
from team_prep import load_data, split, sanity_check, make_encoder, evaluate

X, y, pv = load_data(feature_set="full")
(X_tr, y_tr, pv_tr), (X_va, y_va, pv_va), (X_te, y_te, pv_te) = split(X, y, pv)
sanity_check(y_tr, y_va, y_te, pv_te)

# tune on validation (example: random forest leaf size)
scores, models = {}, {}
for leaf in [5, 10, 20, 50]:
    m = make_pipeline(make_encoder(X_tr, "tree"),
                      RandomForestRegressor(n_estimators=100, min_samples_leaf=leaf, n_jobs=-1, random_state=7))
    m.fit(X_tr, y_tr)
    scores[leaf] = root_mean_squared_error(y_va, m.predict(X_va))
    models[leaf] = m
best_leaf = min(scores, key=scores.get)
best_model = models[best_leaf]

# test once
pred = best_model.predict(X_te)
print(evaluate(pred, pv_te))
```

## Saving results and plots (`team_report.py`)

`team_report.py` stores every model's test result in one table and draws the figures in one shared style, so
the slides and the final report look the same for every model.

### 1. Save your result to the team table

```python
from team_report import save_result

save_result("Random forest", "full", pred, pv_te,
            author="Triinu", params="min_samples_leaf=10",
            val_rmse=scores[best_leaf],
            top_features="MATHEFF (+), ST059Q02JA (+), FAMCON (+), REPEAT (-)")
```

This writes or updates one row in `team_results.csv`. The columns are:

`model, feature_set, rmse, mae, r2, rmse_pv_mean, mae_pv_mean, val_rmse, params, top_features, author, timestamp`

Running the same model and feature set again replaces its row. The `rmse`, `mae` and `top_features` columns are
exactly what goes into the slide's *Models* table.

To combine everybody's results, append the rows from each person's `team_results.csv` into one file, or point
`path=` at a shared file.

### 2. Plots

| Function | What it shows | Use it for |
|---|---|---|
| `plot_model_comparison(csv_or_df, path, feature_set="full", baseline_rmse=102.5)` | Test RMSE and MAE of all models in the team table, with the 50-point goal and the baseline | The final model comparison slide |
| `plot_pred_vs_actual(pred, pv_te, name, path)` | Predicted vs. actual score (density), plus the error histogram | Whether a model is biased for low or high scorers |
| `plot_top_features(importance, name, path, k=20)` | The k most important features. Signed values (coefficients) are blue +, orange −; unsigned values (mean \|SHAP\|, EBM importance) are all blue | The *Most important variables* column |
| `plot_validation_curve(values, val_rmse, name, path, param=..., train_rmse=..., log_x=...)` | Validation (and train) RMSE for each tried setting, with the best one marked | Showing that tuning was done on validation |

What to pass as `importance` for each model:

| Model | `importance` |
|---|---|
| Linear / Ridge / Lasso | `pd.Series(model[-1].coef_, index=model[0].get_feature_names_out())` |
| Random forest + SHAP | `pd.Series(np.abs(shap_values).mean(axis=0), index=X_shap.columns)` |
| EBM | `pd.Series(ebm.term_importances(), index=ebm.term_names_)` |

Example output (Ridge, from `example_model.py`). The comparison chart shows the current slide numbers, which are
not yet on the shared prep:

| | |
|---|---|
| ![model comparison](docs/example_model_comparison.png) | ![validation curve](docs/example_validation.png) |
| ![predicted vs actual](docs/example_pred_vs_actual.png) | ![top features](docs/example_top_features.png) |

## Check run (Ridge, alpha = 562)

| Feature set | Columns | Val RMSE | Test RMSE | Test MAE | Test R² |
|---|---|---|---|---|---|
| baseline (median) | – | – | 102.52 | 83.30 | – |
| `full` | 292 | 62.00 | **62.13** | 49.01 | 0.630 |
| `school` (draft list) | 287 | 65.88 | **65.98** | 52.11 | 0.583 |

Dropping the 5 "not school-actionable" features costs about 4 RMSE points.

The baseline averaged over 10 PVs is 102.45, which matches the slide.

Requirements: `pandas`, `numpy`, `scikit-learn >= 1.4`, `matplotlib` (for `team_report.py`), and
optionally `pyarrow` for the cache.

## Files

| File | Purpose |
|---|---|
| `team_prep.py` | Load, clean, split, encode, `sanity_check`, `evaluate` |
| `team_report.py` | `save_result` to `team_results.csv`, plus the shared plots |
| `example_model.py` | The whole workflow end to end (Ridge), ready to copy |
| `docs/` | Example figures shown in this README |
