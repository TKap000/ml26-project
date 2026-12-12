
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.inspection import permutation_importance
import matplotlib.pyplot as plt


SEED = 7
TARGET = "PV1MATH"        
MIN_COVERAGE = 0.80       
SEP = ","                 

# Load data file
data_path = 'new_output_file_2022.csv'
df = pd.read_csv(data_path, sep=SEP)


feature_cols = [c for c in df.columns if not c.startswith("PV")]
feature_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]


coverage = df[feature_cols].notna().mean()
feature_cols = coverage[coverage >= MIN_COVERAGE].index.tolist()


df = df.dropna(subset=[TARGET])
X, y = df[feature_cols], df[TARGET]


# 70 / 15 / 15 split 
X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.30, random_state=SEED, shuffle=True)

X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.50, random_state=SEED, shuffle=True)

print(f"train={len(X_train)}  val={len(X_val)}  test={len(X_test)}  tunnuseid={len(feature_cols)}")


model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearRegression())
model.fit(X_train, y_train)


def report(name, Xs, ys):
    p = model.predict(Xs)
    print(f"{name:5s} R2={r2_score(ys, p):.4f}  "
          f"RMSE={np.sqrt(mean_squared_error(ys, p)):.3f}  "
          f"MAE={mean_absolute_error(ys, p):.3f}")


    
def main():
    report("train", X_train, y_train)
    report("val", X_val, y_val)
    report("test", X_test, y_test)

    # coefs = pd.Series(model[-1].coef_, index=feature_cols)
    # top_coefs = coefs.reindex(coefs.abs().sort_values(ascending=False).index)
    # print("\n TOP 15 kordajate järgi:")
    # print(top_coefs.head(15).round(2))

    # pi = permutation_importance(model, X_val, y_val, n_repeats=5, random_state=SEED, scoring="neg_root_mean_squared_error", n_jobs=-1)
    # imp = pd.Series(pi.importances_mean, index=feature_cols).sort_values(ascending=False)
    # print("\n TOP 15 RMSE kasv:")
    # print(imp.head(15).round(3))

    # top = imp.head(15)[::-1]
    # plt.figure(figsize=(8, 6))
    # plt.barh(top.index, top.values)
    # plt.xlabel("RMSE kasv tunnuse segamisel")
    # plt.title("15 olulisemat tunnust")
    # plt.tight_layout()
    # #plt.savefig("tunnuste_olulisus.png", dpi=150)
    # plt.show()


if __name__ == "__main__":
    main()