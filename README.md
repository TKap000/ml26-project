<<<<<<< HEAD
# Predicting mathematics performance on PISA data

Project in Machine Learning (MTAT.03.227)
=======
# Predicting mathematics performance on PISA data 

Project in Machine Learning (MTAT.03.227)

<<<<<<< HEAD
#### Project members: 
* 1
* 2
* 3
* 4


#### Problem
* Students struggle with math​
* Math is important in many professions and life situations​
* We want to know how to help students struggle less​
* We need to know what impacts success in math​
* PISA dataset is open access and very big, includes math's scores and a variety of background variables​


#### Models
* Linear regression
* Regularized regression
* EBM
* Random forest + SHAP


#

|1|2|3|4|
|-------|-------|-------|-------|
|1|2|3|4|
|1|2|3|4|
|1|2|3|4|

#

=======
## Tree-Based & Boosting Models (Karl Johannes)

### Scripts
* `xgboost_model.py`: Trains and evaluates `XGBRegressor` (`max_depth` in `[4, 6, 8]`, `learning_rate=0.05`, early stopping) on both `full` and `school` feature sets using `common/team_prep.py`.
* `ebm_model.py`: Trains and evaluates `ExplainableBoostingRegressor` (`interactions` in `[0, 10]`, `max_bins=128`) with categorical feature handling on both `full` and `school` feature sets.
* `xgboost_top_features.py`: Plots the top 5 feature importances (`figures/XGBoost_school_top5_features.png`) with decoded PISA variable names.

### Test Results Summary (10-PV Mean)

| Model | Feature Set | Test RMSE (10-PV) | Test MAE (10-PV) | Test R² (`PV1MATH`) |
| :--- | :--- | :---: | :---: | :---: |
| **XGBoost** | `full` | 55.78 | 43.76 | 0.704 |
| **XGBoost** | `school` | **58.49** | **45.93** | **0.673** |
| **EBM** | `full` | 59.00 | 46.45 | 0.667 |
| **EBM** | `school` | 62.56 | 49.33 | 0.625 |
>>>>>>> 0d58a731fa04c1d0b7cfc78b7523508ba4dfb881
>>>>>>> main
