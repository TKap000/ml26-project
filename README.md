<<<<<<< HEAD
# Predicting mathematics performance on PISA data

Project in Machine Learning (MTAT.03.227)
=======
# Predicting mathematics performance on PISA data 

Project in Machine Learning (MTAT.03.227)

<<<<<<< HEAD
#### Project members: 
* 1 Triinu Vaher
* 2 Kaspar Tamm
* 3 Nikolai Grigorjev
* 4 Karl Johannes Artma


#### Problem
* Students struggle with math​
* Math is important in many professions and life situations​
* We want to know how to help students struggle less​
* We need to know what impacts success in math​
* PISA dataset is open access and very big, includes math's scores and a variety of background variables​
  
Objective: predict mathematics scores on PISA 2022 data set, see which variables matter.

#### Data preparation
To ensure that the solution had practical value, features were hand selected to be only those which could be impacted by the school system (features such as income of parent or immigrant status were omitted).

A common data cleaning process was put in place for all the "final" models. For models marked "intermediate", the common data cleaning process had not yet been implemented, however they still use the same data set and evaluation to ensure comparability with the "final" models.

#### Models
To fulfill the objective, several models from different families were built in parallel. These models were:
* Linear regression
* Regularized regression
* EBM
* XGBoost
* Random forest interpreted with SHAP values

#### Evaluation
Out of these final models, the one with the lowest combination of RMSE and MAE was chosen, this was XGBoost.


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
