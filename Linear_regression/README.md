# Predicting mathematics performance on PISA data

Project in Machine Learning (MTAT.03.227)

## Files

- `Intermediate_Linear_regression.py` contains standalone linear regression workflow. It loads the prepared CSV data, splits the data into training, validation, and test sets, trains the model and reports performance metrics.
- `Final_Linear_regression.py` runs the finalized linear regression workflow using shared data-preparation. It trains and evaluates the model, identifies the top features by coefficient magnitude, saves the results and creates prediction and feature-importance plots.



## Final Linear regression Summary
| Model | Feature Set | Test RMSE | Test MAE | Test R² |
| :--- | :--- | :---: | :---: | :---: |
| **Linear regression** | `full` | 62.14 | 49.01 | 0.630 |
| **Linear regression** | `school` | 65.98 | 52.11 | 0.583 |
