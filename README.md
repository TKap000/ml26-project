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


#

|1|2|3|4|
|-------|-------|-------|-------|
|1|2|3|4|
|1|2|3|4|
|1|2|3|4|

#

