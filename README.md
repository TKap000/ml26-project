
# Predicting mathematics performance on PISA data

Project in Machine Learning (MTAT.03.227)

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



### Models on school feature set

*Note: `school` (287 features) includes only variables directly actionable within the school environment, whereas `full` (292 features) also includes five non-school student background factors (`COBN_S`, `IMMIG`, `AGE`, `MATHEFF`, `MATHEF21`).*

|                                    |  Test RMSE  | Test MAE  | 
| :--------------------------------: |  :--------: | :-------: | 
| Baseline (predict median of train) |             |           | 
| Linear regression                  | 65.98       | 52.11     |
| Regularized regression             | 63.39       | 49.94     | 
| EBM                                | 62.56       | 49.33     |
| XGBoost                            | 58.49       | 45.93     |
| Random forest + SHAP               | 65.45       | 51.57     |


### The best model: XGBoost

MAE: 45.93
RMSE: 58.49

#### Most important features:
![Alt text description](figures/XGBoost_school_top5_features.png)



#### Link to our dataset:
https://drive.google.com/drive/folders/1tryyepvrvLbNhQMbQSQkRSvzNeSxi6Az?usp=sharing



