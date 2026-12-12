
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error

from team_prep import load_data, split, make_encoder, evaluate, sanity_check
from team_report import save_result, plot_pred_vs_actual, plot_top_features

FEATURE_SET = "school"
AUTHOR = "Kaspar"

def main():

    # Load Data
    X, y, pv = load_data(feature_set=FEATURE_SET)

    # 70/15/15 split
    (X_tr, y_tr, pv_tr), (X_va, y_va, pv_va), (X_te, y_te, pv_te) = split(X, y, pv)
    sanity_check(y_tr, y_va, y_te, pv_te)
    print(f"train={len(X_tr)}  val={len(X_va)}  test={len(X_te)}  tunnuseid={X.shape[1]}")

    model = make_pipeline(make_encoder(X, "linear"), LinearRegression())
    model.fit(X_tr, y_tr)

    # Evaluate
    print("train", evaluate(model.predict(X_tr), pv_tr))
    print("val  ", evaluate(model.predict(X_va), pv_va))
    pred_test = model.predict(X_te)
    print("test ", evaluate(pred_test, pv_te))

    # Get top features
    names = model[0].get_feature_names_out()
    coefs = pd.Series(model[-1].coef_, index=names)
    top = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(3)
    top_text = ", ".join(f"{n} ({'+' if v > 0 else '-'})" for n, v in top.items())

    # Save the result to the table and create plots
    val_rmse = root_mean_squared_error(y_va, model.predict(X_va))
    save_result("Linear", FEATURE_SET, pred_test, pv_te, author=AUTHOR, val_rmse=val_rmse, top_features=top_text)
    plot_pred_vs_actual(pred_test, pv_te, "Linear", "figures/linear_pred_vs_actual.png")
    plot_top_features(coefs, "Linear", "figures/linear_top_features.png")


if __name__ == "__main__":
    main()