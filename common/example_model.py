"""Full example of the team workflow, using Ridge regression. Copy it and swap in your own model.

    python example_model.py            (needs PISA_CSV or new_output_file_2022.csv in this folder)

Steps: load -> split -> sanity check -> tune on VALIDATION -> score TEST once -> save result + plots.
"""
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.pipeline import make_pipeline

from team_prep import evaluate, load_data, make_encoder, sanity_check, split
from team_report import (plot_model_comparison, plot_pred_vs_actual, plot_top_features,
                         plot_validation_curve, save_result)

MODEL, FEATURE_SET, AUTHOR = "Ridge", "full", "Nikolai"

# 1. data (same for everybody)
X, y, pv = load_data(feature_set=FEATURE_SET)
(X_tr, y_tr, pv_tr), (X_va, y_va, pv_va), (X_te, y_te, pv_te) = split(X, y, pv)
sanity_check(y_tr, y_va, y_te, pv_te)

# 2. tune: fit on TRAIN, compare settings on VALIDATION (never on test)
alphas = [1, 10, 100, 1000, 10000]
val_rmse, train_rmse, models = [], [], []
for a in alphas:
    m = make_pipeline(make_encoder(X_tr, "linear"), Ridge(alpha=a)).fit(X_tr, y_tr)
    val_rmse.append(root_mean_squared_error(y_va, m.predict(X_va)))
    train_rmse.append(root_mean_squared_error(y_tr, m.predict(X_tr)))
    models.append(m)
    print(f"alpha={a:<6} val RMSE={val_rmse[-1]:.3f}")
best = min(range(len(alphas)), key=val_rmse.__getitem__)
model = models[best]

# 3. score the TEST set once, with the best setting
pred = model.predict(X_te)
print("test:", evaluate(pred, pv_te))

# 4. importance: here standardized coefficients; for trees use mean |SHAP| or EBM importances
importance = pd.Series(model[-1].coef_, index=model[0].get_feature_names_out())
top = importance.reindex(importance.abs().sort_values(ascending=False).index)
top_text = ", ".join(f"{f} ({'+' if v > 0 else '-'})" for f, v in top.head(5).items())

# 5. save the result row + figures
save_result(MODEL, FEATURE_SET, pred, pv_te, author=AUTHOR, params=f"alpha={alphas[best]}",
            val_rmse=val_rmse[best], top_features=top_text)
plot_validation_curve(alphas, val_rmse, MODEL, f"figures/{MODEL}_validation.png",
                      param="alpha", train_rmse=train_rmse, log_x=True)
plot_pred_vs_actual(pred, pv_te, MODEL, f"figures/{MODEL}_pred_vs_actual.png")
plot_top_features(importance, MODEL, f"figures/{MODEL}_top_features.png")
plot_model_comparison("team_results.csv", "figures/model_comparison.png", feature_set=FEATURE_SET,
                      baseline_rmse=102.5)
