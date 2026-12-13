# Regularized regression – PISA 2022 math score

Part of the team project *Predicting mathematics performance on PISA data*.
This folder holds the **regularized linear regression** model family (Ridge, Lasso, ElasticNet), with OLS and a
mean-predictor baseline for comparison. Author of this part: Nikolai.

**Contents:** [Final result: before vs after](#final-result-before-vs-after-school-features) ·
[Overview in plain words](#overview-in-plain-words) ·
[Technical summary](#technical-summary) · [How to run](#how-to-run) · [Pipeline](#pipeline) ·
[Results](#results) · [Output files](#output-files) · [Notes / decisions log](#notes--decisions-log)

---

## Final result: before vs after (school features)

Both rows use **the same 287 school features**, **the same test set**, and **the same team metric**: the error
averaged over the 10 plausible values. Only the model changed.

| | RMSE | MAE | R² |
|---|---|---|---|
| Baseline (predict the train median) | 102.45 | 83.28 | – |
| **Before:** original pipeline (own data prep, straight-line effects, tuned on validation, retrained on train+val) | 66.01 | 52.09 | 0.583 |
| **After:** improved model (curved effects + answer options + interactions, team rules) | **63.39** | **49.94** | **0.614** |
| **Change** | **−2.62** | **−2.15** | **+0.031** |

On the full feature set (reference only), the same improvement gives 62.20 → **59.68** RMSE and 49.04 → **46.95** MAE.

![before vs after](outputs/before_vs_after_school.png)

**What changed, in plain words.** The original model gave every feature one straight line: "+1 step of X →
+n points". The data shows that many effects are curved instead. For example, having very few class periods per week costs a
lot more than the straight line suggests, and life satisfaction scores are worse at both extremes than in the
middle. The improved
model is still a regularized linear model (Lasso), but its inputs let each feature bend:

1. **Curves for the 42 continuous indices.** Each index is split into smooth pieces (cubic splines, 6 knots), so
   Lasso can fit a curve instead of a line.
2. **One weight per answer option for the 245 questionnaire items.** "Never / Sometimes / Often / Always" each get
   their own effect, and "missing" is its own option.
3. **Interactions between the 20 features most related to the score** (190 pairs). The pairs are chosen on the
   training data only.

Lasso then switches off the pieces that don't help. All choices were made on the **validation** set: the penalty
strength, and whether to add the interactions (validation RMSE 63.31 without them, 63.19 with). The test set was
scored once at the end.

**Is the improvement real?** Yes:
- The test set is untouched, and the gain on test (−2.6) matches the gain on validation (−2.7).
- Train and test error are almost the same (63.2 vs 63.4), so the extra flexibility is not overfitting.
- Ridge, Lasso and ElasticNet all give the same score, so the result doesn't depend on which penalty is used.

**What matters most in the improved model** (size of each feature's effect on the score, in points; school
features only):

| Feature | Effect | Direction |
|---|---|---|
| Psychosomatic symptoms `PSYCHSYM` | 13.9 | more symptoms → lower score |
| Class periods per week `ST059Q02JA` | 13.5 | very few lessons → much lower; curved above that |
| Stress resistance `STRESAGR` | 11.7 | more resistant → higher |
| Grade repetition `REPEAT` | 11.3 | repeated → lower |
| Life satisfaction `LIFESAT` | 8.9 | curved: lower at both extremes |
| Computer tutoring outside school `ST297Q03JA` | 7.5 | received → lower |
| Rated quality of math instruction `ST272Q01JA` | 7.1 | higher rating → higher |

The well-being indices (`PSYCHSYM`, `LIFESAT`, `STRESAGR`) come from an optional questionnaire module, so part of
their effect is the "missing answer" signal, which partly stands for "which country". These are associations, not
causes.

How to reproduce:

```bash
.venv/bin/python src/train.py --drop COBN_S IMMIG AGE MATHEFF MATHEF21 --tag before_school   # with the original code (git 3efa90d)
.venv/bin/python src/train_nonlinear.py --feature-set school --interactions 20 --tag nonlinear_school
.venv/bin/python src/train_nonlinear.py --feature-set full   --interactions 20 --tag nonlinear_full
.venv/bin/python src/compare_before_after.py
```

Outputs:
- `outputs/before_school/` and `outputs/nonlinear_school/`: tuning tables, test results, feature importance
  (`feature_importance.csv`) and figures. The figures include `effect_curves.png`, which shows the learned curves.
- `outputs/nonlinear_full/`: the same for the full feature set.
- `outputs/before_vs_after_school.csv` and `.png`
- The rows `Lasso_before` and `Lasso_nonlinear` in `outputs/team_results.csv` and in the repo-wide `../team_results.csv`.

![effect curves](outputs/nonlinear_school/figures/effect_curves.png)

---

## Overview in plain words

### What we built
A model that **guesses a student's PISA math score from their questionnaire answers**: how confident they feel
about math, how many lessons they have, whether they repeated a grade, how they use computers at school, how they
feel at school, and so on.

It is a **regularized linear regression**. Each answer gets a weight ("more math confidence → more points",
"repeated a grade → fewer points"), and the weights are added up into a predicted score. *Regularized* means the
model is penalised for making the weights too large, so it does not memorise noise. We tried three versions of that
penalty:

- **Ridge** – shrinks all weights a little;
- **Lasso** – can switch useless features off completely;
- **ElasticNet** – a mix of the two.

### How we did it
1. **Data:** 613,744 students from PISA 2022, 292 questionnaire features.
2. **Split:** 70 % of students to learn from, 15 % to tune the settings, and 15 % kept hidden until the very
   end for an honest final score (team rule, `random_state=7`).
3. **Missing answers:** the plan was to drop students with missing answers, but **every single student had
   something missing**. PISA gives each student only part of the questionnaire, and some countries skip whole
   sections. So we filled the gaps with typical values and added a flag that says "this one was missing".
4. **Tuning:** we tried ~270 penalty settings and kept the one that did best on the tuning group.
5. **Retraining:** we re-trained on the learning + tuning groups together and scored the model on the hidden 15 %.

### How good is it?

| | Average miss (RMSE) |
|---|---|
| Guessing the average score for everyone | **102 points** |
| **Our model** | **62 points** |
| Team goal | under 50 points |

- The model **cuts the error by about 40 %** compared with guessing, and explains **63 %** of the differences
  between students.
- A typical prediction is off by about **49 points** (MAE). For scale, most PISA scores fall between about 250 and 650.
- **We did not reach the goal of 50.**

### Why not better?
1. **The score itself is fuzzy.** PISA does not give one exact score per student; it gives 10 "plausible" scores,
   and they differ by about **26 points** for the same student. Even a perfect model would miss by around 26–29.
2. **The model is the limit, not the amount of data.** It scores the same on data it learned from and on hidden data
   (62 vs 62), so it is not overfitting. That is also why Ridge, Lasso and ElasticNet all came out identical: there
   was nothing for the penalty to fix. A straight-line model simply cannot capture effects like "this matters only for
   some students". Tree-based models (gradient boosting, EBM) can, so they are likely to do better.
3. **The strongest predictors were left out on purpose.** The team chose only school-related features, so family
   wealth / parents' education (`ESCS`) and the country (`CNT`) are not included. In PISA these are usually the biggest
   factors.

### What matters most for math scores

| Effect | Feature |
|---|---|
| ⬆ strongest positive | **Math self-efficacy**: believing you can do math (about +14 points per step) |
| ⬆ positive | more lesson time per week |
| ⬆ positive | being in a higher grade than usual for your age |
| ⬆ positive | creative, engaging classrooms and exposure to real math tasks |
| ⬆ positive | ICT available at school |
| ⬇ negative | having repeated a grade |

**Three things to keep in mind:**
- **Some features secretly mean "which country".** Country of birth, and the "missing answer" flags (which mostly
  show which optional sections a country ran), stand in for country. Japan, Korea and Singapore come out positive,
  some Latin American countries negative. They help accuracy but do not show what schools do. Removing them costs
  about 3 points of accuracy and leaves a cleaner picture of school factors.
- **These are links, not proof of cause.** For example, teacher support comes out slightly negative. That probably
  does not mean support hurts; more likely, teachers help weaker classes more.
- **Lasso can drop about 40 % of the features** and lose almost nothing, which shows that many questions overlap.

### In one sentence
> An honest linear baseline: about **40 % better than guessing**, but short of the 50-point goal, mostly because of
> noise in the scores and the limits of a straight-line model. The non-linear models should do better, and adding
> family background or country would help most.

---

## Technical summary

| | value |
|---|---|
| Target | `PV1MATH` (plausible value 1, as decided in the project plan) |
| Data | 613,744 students, 292 raw features → 697 model features |
| Split | 70 / 15 / 15 → 429,620 train · 92,062 validation · 92,062 test (`random_state=7, shuffle=True`) |
| Selected model | **Lasso**, alpha = 0.0051 (lowest validation RMSE) |
| **Test RMSE** (retrained on train+val) | **62.13** points (mean-predictor baseline: 102.16) |
| **Test MAE** | **49.01** points (baseline: 83.48) |
| Test R² | 0.630 |
| Project goal RMSE < 50 | **not reached** with a linear model on this feature set (see *Why ~62*) |

Ridge, Lasso, ElasticNet and plain OLS all land within **0.01 points** of each other. With 430k rows and
~700 features the linear model does not overfit (train RMSE 62.08 vs test RMSE 62.13), so the penalty
buys no accuracy. The value of regularization here is **interpretation**: Lasso drops features, and a sparse
Lasso keeps 409 of 699 features for only +0.44 RMSE.

## How to run

```bash
cd regularized_regression
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python src/train.py --tag shared_full                          # shared team prep, all features (~5 min)
.venv/bin/python src/train.py --feature-set school --tag shared_school   # shared team prep, school-only features
.venv/bin/python src/train.py --tag main                          # main run (~9 min, ~10 GB RAM)
.venv/bin/python src/train.py --drop COBN_S --tag no_cobn         # ablation: without country of birth
.venv/bin/python src/train.py --no-missing-flags --tag no_flags   # ablation: without missing-value flags
.venv/bin/python src/report.py main no_cobn no_flags              # re-label coefficient tables / plots only
```

**Data is not in git.** Put (or symlink) `new_output_file_2022.csv` and `PISA2022_jamata_codebook_puhastatud.xlsx`
into `regularized_regression/data/`, or point to them with environment variables:

```bash
PISA_CSV=/path/to/new_output_file_2022.csv PISA_CODEBOOK=/path/to/codebook.xlsx .venv/bin/python src/train.py
```

`train.py` loads, cleans, splits and scores the data through the shared team module `../common/team_prep.py`. Its
parquet cache is written next to the CSV. The first run caches the CSV as a parquet file, so later reads take ~1 s
instead of ~25 s. The codebook is
optional and only used for the descriptions in the coefficient tables.

## Pipeline

1. **Load** the team CSV (383 columns: 90 plausible-value columns + 293 predictors).
2. **Predictors:** every non-PV column, except
   - `ST330D10WA` dropped: a country-specific text code, ~80 % sentinel values (9999999 / 9999997);
   - `COBN_S == 999999` treated as missing.
   - All `PV*` columns are excluded from the predictors (target + subscales would leak the answer).
3. **Split** 70/15/15 in two steps, both with `train_test_split(..., random_state=7, shuffle=True)`:
   70 % train vs 30 % rest, then the rest 50/50 into validation and test.
4. **Preprocessing** (fitted on the training set only, inside an sklearn `Pipeline`):
   - numeric + ordinal (Likert codes, WLE indices, counts): median imputation **+ a missing-indicator column**
     for every feature that has missing values;
   - nominal `ISCEDP`, `IMMIG`, `COBN_S`: one-hot encoded (categories with fewer than 500 students merged into "infrequent");
   - `StandardScaler` on **all** output columns, so the penalty treats features equally and coefficients mean
     *"math points per 1 SD of the feature"*.
5. **Tuning on the validation set:**
   - Ridge: 31 alphas, 1e-1 … 3e6;
   - Lasso / ElasticNet: full regularization path, 40 alphas each, for `l1_ratio ∈ {1.0 (Lasso), 0.9, 0.7, 0.5, 0.3, 0.1}`;
   - best = lowest validation RMSE; `Lasso_sparse` = fewest features within +0.5 RMSE of the best Lasso.
6. **Test, two ways** for every model:
   - *train-only*: fitted on train, scored on test;
   - *retrained*: preprocessing and model re-fitted on train+validation with the chosen hyperparameters, scored on test.
     Ridge alpha is scaled by n(train+val)/n(train) so the regularization strength stays the same.
     These are the reported final numbers.
7. **Robustness:** test predictions are also scored against all 10 plausible values.

### Why no row dropping?
The project plan said rows with missing entries would be removed. **That is impossible here: not a single student
has all 293 features.** On average 49 % of the cells are missing, because PISA rotates questionnaire items and the
FL, ICT and well-being modules are optional per country (73–83 % missing). Imputation plus missing indicators keeps all
613,744 students.

## Results

### Update 2026-11-26: retrained with the shared team data prep

The model now loads its data through the team module [`common/team_prep.py`](../common/README.md), so it uses
the same cleaning, split and scoring as the other team models. It also follows the agreed testing rule: train on the
training set → tune on validation → score the test set once, with **no retraining on train+val**. Two feature sets
were run:

- `full`: all 292 features
- `school`: the draft list without features a school cannot change (`COBN_S`, `IMMIG`, `AGE`, `MATHEFF`,
  `MATHEF21`)

**Test set, best regularized model (Lasso):**

| Run | Data prep | Features (raw → model) | Val RMSE | **Test RMSE** | **Test MAE** | Test R² | RMSE avg. over 10 PVs |
|---|---|---|---|---|---|---|---|
| `main` (before, retrained on train+val) | own `data_prep.py` | 292 → 697 | 61.995 | 62.128 | 49.008 | 0.630 | 62.19 |
| **`shared_full`** (train only) | shared `team_prep.py` | 292 → 697 | 61.995 | **62.135** | **49.008** | 0.630 | 62.20 |
| **`shared_school`** (train only) | shared `team_prep.py` | 287 → 578 | 65.875 | **65.978** | **52.104** | 0.583 | 66.02 |
| baseline: predict the train median | – | – | – | 102.52 | 83.30 | – | 102.45 |

All five models in both runs:

| Model | `shared_full` RMSE / MAE | `shared_school` RMSE / MAE | Non-zero coef. (full / school) |
|---|---|---|---|
| OLS | 62.136 / 49.010 | 65.980 / 52.107 | 699 / 578 |
| Ridge | 62.134 / 49.008 | 65.980 / 52.106 | 699 / 578 |
| Lasso (selected) | 62.135 / 49.008 | 65.978 / 52.104 | 677 / 562 |
| ElasticNet | 62.134 / 49.008 | 65.977 / 52.104 | 681 / 567 |
| Lasso_sparse | 62.571 / 49.336 | 66.419 / 52.423 | 409 / 352 |

**What this shows:**
1. **`full` reproduces the old result exactly** (62.13 / 49.01). The shared module uses the same cleaning that this
   model already had (median + missing flags, one-hot codes, sentinels removed). This confirms that the shared prep
   is correct. The accuracy gain from it goes to the *other* models, not this one.
2. **Retraining on train+val is not needed.** Train-only and retrained differ by **0.007 RMSE**, so the agreed
   train-only rule costs nothing.
3. **The `school` feature set costs ~3.8 RMSE points** (62.1 → 66.0, R² 0.63 → 0.58). Removing 5 columns that a
   school cannot change, mainly math self-efficacy and country of birth, loses about 4 points of accuracy.
4. **In `school`, missing-value flags move to the top.** With country of birth gone, the flags take over its role
   as the "which country" signal: `PSYCHSYM`, `STRESAGR`, `LIFESAT`, `ICTSCH` missing. Some country information is
   therefore still in the `school` model.

**Most influential real features (Lasso, flags and category dummies excluded, points per 1 SD):**

| `shared_full` | `shared_school` |
|---|---|
| Math self-efficacy `MATHEFF` +13.8 | Math teacher support `TEACHSUP` −12.6 |
| Math teacher support `TEACHSUP` −10.4 | Class periods per week `ST059Q02JA` +12.5 |
| Class periods per week `ST059Q02JA` +10.0 | Digital resources in ICT lessons `IC173Q04JA` +6.8 |
| Digital resources in ICT lessons `IC173Q04JA` +6.4 | Grade repetition `REPEAT` −5.5 |
| Test effort `EFFORT2` +5.2 | Teacher gives extra help when needed `ST270Q02JA` −5.4 |
| Grade repetition `REPEAT` −5.0 | Test effort `EFFORT2` +4.9 |
| Grade `GRADE` +4.8 | Familiarity with math concepts `FAMCON` +4.8 |

Outputs: `outputs/shared_full/` and `outputs/shared_school/` (same files as the other runs, see
[Output files](#output-files)).

**Team report** (`common/team_report.py`, same as the other team models):
- Every run first calls `sanity_check()`. It confirms the split sizes (429 620 / 92 062 / 92 062) and the baseline
  RMSE (102.521) match the team's, and stops if they don't.
- All five models of both runs are saved to [`outputs/team_results.csv`](outputs/team_results.csv) with
  `save_result()`. The columns are: model, feature set, RMSE, MAE, R², 10-PV averages, validation RMSE,
  hyperparameters and top features. These rows can be added directly to the team's combined results table.
- Team-style figures are in `outputs/shared_full/figures/team/` and `outputs/shared_school/figures/team/`:
  - `model_comparison.png`
  - `Lasso_pred_vs_actual.png`
  - `Lasso_top_features.png` (with codebook descriptions)
  - `Ridge_validation.png` and `Lasso_validation.png The saved models `outputs/models/shared_*.joblib` are the **train-only** pipelines.

**For the slide table** (shared prep, team testing rule): **Regularized regression: RMSE 62.1, MAE 49.0**. In
the school-only version: **RMSE 66.0, MAE 52.1**.

### Validation (tuning) – main run

| model | best hyperparameters | val RMSE | val MAE | val R² | train RMSE | non-zero coefs |
|---|---|---|---|---|---|---|
| mean baseline | – | 101.74 | – | 0 | – | – |
| OLS | – | 62.00 | 48.82 | 0.629 | 62.11 | 697 |
| Ridge | alpha = 562 | 62.00 | 48.82 | 0.629 | 62.11 | 697 |
| **Lasso** | alpha = 0.0051 | **61.995** | **48.817** | 0.629 | 62.11 | 674 |
| ElasticNet | alpha = 0.0045, l1_ratio = 0.9 | 61.996 | 48.818 | 0.629 | 62.11 | 675 |
| Lasso_sparse | alpha = 0.28 | 62.43 | 49.15 | 0.624 | 62.56 | 412 |

### Test – train-only vs retrained (main run)

| model | test RMSE train-only | test RMSE **retrained** | test MAE retrained | test R² | non-zero | RMSE over PV1…PV10 (min–max) | retrain fit time |
|---|---|---|---|---|---|---|---|
| mean baseline | 102.16 | – | 83.48 | 0.000 | – | – | – |
| OLS | 62.136 | 62.130 | 49.010 | 0.6301 | 699 | 62.09–62.27 | 82 s |
| Ridge | 62.134 | 62.128 | 49.008 | 0.6302 | 699 | 62.09–62.27 | 38 s |
| **Lasso** | 62.135 | **62.128** | **49.008** | 0.6302 | 677 | 62.09–62.27 | 39 s |
| ElasticNet | 62.134 | 62.128 | 49.008 | 0.6302 | 681 | 62.09–62.27 | 43 s |
| Lasso_sparse | 62.571 | 62.566 | 49.336 | 0.6249 | 409 | 62.53–62.69 | 39 s |

Retraining on train+validation improves test RMSE by only ~0.006, as expected with this much data.
The model trained on PV1 scores almost the same against every plausible value (62.09–62.27). That supports the
plan's decision to use only PV1. Against the *average* of the 10 PVs the test RMSE is **56.5**, because the average
contains less measurement noise.

### Ablations (test, retrained, best regularized model)

| run | what changed | model features | test RMSE | test MAE | R² |
|---|---|---|---|---|---|
| `main` | all team features | 697 | **62.13** | **49.01** | 0.630 |
| `no_cobn` | without country of birth `COBN_S` | 587 | 64.73 | 51.12 | 0.599 |
| `no_flags` | without missing-value indicators | 409 | 65.02 | 51.29 | 0.595 |

- Country of birth is worth **~2.6 RMSE points**; the missing flags are worth **~2.9 points**.
- Without the flags, school and instruction variables move up the ranking. Top coefficients in
  `no_flags` (ElasticNet): MATHEFF +14.4, CREATSCH (creative school/class environment) +9.6, total class periods +9.1,
  EXPOFA (exposure to formal & applied math tasks) +7.7, ICTAVSCH (ICT availability at school) +7.2, REPEAT −6.2, GRADE +6.0.
  For the "which school factors matter" question, **the `no_flags` coefficients are the easier ones to read**, at a cost
  of ~3 RMSE points.

### Why ~62 and not < 50?
- **The target is noisy.** One student's 10 plausible values have a within-student SD of **26 points**.
  So even a perfect model trained on PV1 has an RMSE floor around 26–29. 50 is reachable in principle,
  but not by a linear model on these features.
- **No overfitting, so the limit is the model and the features.** Train and test RMSE are equal and regularization changes
  nothing. Better accuracy needs non-linear models (the team's EBM / gradient-boosting tracks),
  interactions, or stronger predictors. The team excluded socio-economic status (ESCS, parents' education) and the country
  identifier (CNT) by design ("only features that relate to what happens inside school"); these are normally the
  strongest PISA predictors.

### Most influential features (Lasso, main run)
Coefficients are in **math points per 1 SD of the feature**, holding the other features fixed. Full tables are in
`outputs/<run>/coefficients_<model>.csv`; plots are in `outputs/<run>/figures/top_coefficients_*.png`.

| feature | coef | meaning |
|---|---|---|
| MATHEFF | +13.7 | math self-efficacy (formal & applied math) |
| TEACHSUP | −10.3 | math teacher support (negative once other factors are controlled; one possible reading: teachers give more support to weaker classes) |
| ST059Q02JA | +10.1 | total class periods per week |
| COBN_S = Japan / Taiwan / Hong Kong / Korea / Singapore | +5 … +8 | country of birth (country proxy) |
| COBN_S = Argentina / Peru / Paraguay / Pakistan / Cambodia | −5 … −6 | country of birth (country proxy) |
| ISCEDP = 344 | +6.2 | in an upper-secondary general programme |
| IC173Q04JA | +6.3 | digital resources used in computer-science lessons |
| EFFORT2 | +5.1 | effort the student would have invested |
| REPEAT | −4.9 | has repeated a grade |
| GRADE | +4.8 | grade relative to the country's modal grade |
| BSMJ | +4.6 | expected occupational status |

**Interpretation caveats, important for the team:**
1. **Missing-value flags carry a lot of weight** (e.g. `PSYCHSYM [missing]`, `ICTSCH [missing]`, `LIFESAT [missing]`).
   They mostly encode *which optional questionnaire module the student's country ran*, so they act as country
   proxies, not student behaviour. When `COBN_S` is removed they become even larger (`PSYCHSYM [missing]` +16). The `no_flags` ablation gives a cleaner view.
2. **Correlated features share credit.** WLE indices built from the same items split the effect between them, so
   individual signs (e.g. TEACHSUP) are less stable than overall accuracy. The sparse Lasso and Ridge tables are
   useful cross-checks.
3. These are associations, not causal effects.

## Output files

```
outputs/
  run_history.csv                    every run × model, appended per run (training & retraining stats)
  team_results.csv                   shared team results table (common/team_report.py), one row per model × feature set
  models/<run>_<model>.joblib        fitted sklearn Pipelines (preprocessing + model), retrained on train+val  [git-ignored]
  <run>/
    train_log.txt                    timestamped log of the run
    metrics.json                     everything: split sizes/stats, baselines, best hyperparameters, test results
    tuning_validation.csv            every (model, l1_ratio, alpha) tried: train/val RMSE, val MAE/R², #non-zero
    test_results.csv                 train-only vs retrained test metrics, PV1..PV10 robustness, fit times
    coefficients_<model>.csv         standardized coefficients + codebook description, sorted by |coef|
    test_predictions.csv             test-set truth + predictions of every model  [git-ignored, 9 MB each]
    figures/
      validation_curves.png          RMSE vs alpha (Ridge; Lasso/ElasticNet per l1_ratio)
      lasso_sparsity.png             validation RMSE vs number of features kept
      pred_vs_actual_residuals.png   selected model on the test set
      top_coefficients_<model>.png   25 largest coefficients
      model_comparison.png           test RMSE / MAE per model vs the 50-point target
      team/                          shared_* runs only: the same plots drawn with common/team_report.py
```

Loading a saved model:
```python
import joblib, pandas as pd
model = joblib.load("outputs/models/main_Lasso.joblib")
pred = model.predict(X_new)   # X_new: DataFrame with the same predictor columns as the team CSV (minus PV*, ST330D10WA)
```

## Notes / decisions log
- 2026-11-12: first full version. Target PV1MATH; median imputation + missing flags (row dropping was impossible);
  nominal one-hot for ISCEDP / IMMIG / COBN_S; Likert items kept ordinal-numeric; all columns standardized.
- 2026-11-12: `ST330D10WA` dropped (country-specific text code, mostly sentinels); `COBN_S` code 999999 set to missing.
- 2026-11-12: ablations `no_cobn` and `no_flags` added to separate the country / module-participation effects.
- 2026-11-26: switched to the shared team data prep (`common/team_prep.py`, merged from branch `dataprep`). Final
  numbers now come from the train-only model (team testing rule). Retraining on train+val is kept as an extra check
  in `test_results.csv`. New runs: `shared_full` and `shared_school`.
- 2026-11-26: added the team report. `train.py` now calls `sanity_check()` and `save_result()` (to
  `outputs/team_results.csv`) and draws the team plots (`figures/team/`). Both shared runs were rerun, and the
  results are unchanged.
- 2026-12-13: comparable before/after on the school feature set with the 10-PV metric, as the team asked.
  "Before" = the original pipeline (git 3efa90d) run without the 5 non-school features: 66.01 / 52.09.
  Improved model `train_nonlinear.py` (splines + one-hot answers + interactions): 63.39 / 49.94.
- One student has `PV1MATH = 0` (PV2 = 46, PV3 = 63). Kept as is; it has no visible effect.
- Survey weights (`W_FSTUWT`) and the country / school IDs are not in the team CSV, so the model is unweighted.

## Possible next steps
- Add country (`CNT`) as a fixed effect, or fit per-country models, to separate *within-country* effects from country
  differences. Needs the `CNT` column, which is not in the current CSV.
- Group-level importance (drop a whole block such as ICT, well-being or teacher practices and measure the RMSE
  increase), which is easier to read than ~700 coefficients.
- Use these coefficients as the linear benchmark for the EBM / gradient-boosting comparison.
