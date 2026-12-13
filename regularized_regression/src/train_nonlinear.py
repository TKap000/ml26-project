"""Improved regularized regression: the same Ridge / Lasso / ElasticNet, but with NON-LINEAR inputs.

Why: the plain linear model gives every feature one straight-line effect ("+1 SD -> +x points").
Tree models (XGBoost 58.5 on the school set) show there is a lot of curved / threshold structure
that a straight line cannot capture. Here we keep a linear, regularized and interpretable model,
but let each feature have a curved effect:

  * continuous indices (42 WLE indices / counts, >15 distinct values):
        median imputation + missing flag + cubic B-spline basis (quantile knots)
        -> each index gets its own smooth curve instead of a straight line
  * questionnaire items with few answer options (<=15 distinct values, 244 columns):
        one-hot per answer option, "missing" is its own option
        -> "Never / Sometimes / Often / Always" each get their own effect
  * nominal codes (ISCEDP): one-hot, as before
Lasso / ElasticNet then decide which curve pieces / answer options matter (L1 removes the rest).

Same team rules as every other model (common/team_prep.py):
  shared cleaning + split + sanity check, fit on TRAIN, tune on VALIDATION, score TEST once,
  metrics reported against PV1 and as the mean over the 10 plausible values.

Usage (from regularized_regression/):
    .venv/bin/python src/train_nonlinear.py --feature-set school --tag nonlinear_school
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, Ridge, enet_path
from sklearn.metrics import root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "common"))
import team_prep as tp  # noqa: E402
import team_report as tr  # noqa: E402
import data_prep as dp  # noqa: E402  (codebook descriptions only)

CONT_MIN_UNIQUE = 16          # more distinct values than this -> spline, otherwise one-hot
N_KNOTS, DEGREE = 6, 3        # 6 quantile knots, cubic -> 8 basis columns per index
RIDGE_ALPHAS = np.logspace(0, 6, 25)
L1_RATIOS = [1.0, 0.5]        # Lasso and one ElasticNet mix
N_ALPHAS = 30


def make_nonlinear_encoder(X: pd.DataFrame):
    nominal = [c for c in tp.NOMINAL if c in X.columns]
    rest = [c for c in X.columns if c not in nominal]
    nunique = X[rest].nunique()
    cont = [c for c in rest if nunique[c] >= CONT_MIN_UNIQUE]
    cat = [c for c in rest if nunique[c] < CONT_MIN_UNIQUE] + nominal
    ct = ColumnTransformer(
        [
            ("cont", Pipeline([
                ("imp", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
                ("spl", ColumnTransformer(
                    [("s", SplineTransformer(n_knots=N_KNOTS, degree=DEGREE, knots="quantile",
                                             extrapolation="constant"), list(range(len(cont))))],
                    remainder="passthrough")),      # passthrough = the missing flags
            ]), cont),
            ("cat", Pipeline([
                ("imp", SimpleImputer(strategy="constant", fill_value=-1)),   # missing = own option
                ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=500,
                                      sparse_output=False)),
            ]), cat),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([("ct", ct), ("scale", StandardScaler())]), cont, cat


def output_groups(enc, cont, cat) -> list[str]:
    """Original feature (column) that every model input column comes from."""
    ct = enc.named_steps["ct"]
    groups = []
    # continuous block: spline columns (N_KNOTS + DEGREE - 1 per feature), then missing flags
    imp = ct.named_transformers_["cont"].named_steps["imp"]
    nb = N_KNOTS + DEGREE - 1
    for c in cont:
        groups += [c] * nb
    flagged = [cont[i] for i in imp.indicator_.features_] if imp.indicator_ is not None else []
    groups += flagged
    # categorical block
    ohe = ct.named_transformers_["cat"].named_steps["ohe"]
    for c, cats in zip(cat, ohe.categories_):
        n = len(cats)
        if ohe.infrequent_categories_ is not None:
            inf = ohe.infrequent_categories_[cat.index(c)]
            if inf is not None:
                n = n - len(inf) + 1
        groups += [c] * n
    return groups


def log(msg, fh):
    line = f"[{datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    fh.write(line + "\n"); fh.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature-set", default="school", choices=list(tp.FEATURE_SETS))
    ap.add_argument("--tag", default=None)
    ap.add_argument("--interactions", type=int, default=0,
                    help="add pairwise products of the K features most correlated with the score (train only)")
    args = ap.parse_args()
    tag = args.tag or f"nonlinear_{args.feature_set}"
    out = ROOT / "outputs" / tag
    (out / "figures").mkdir(parents=True, exist_ok=True)
    fh = open(out / "train_log.txt", "w")
    t_start = time.time()

    # ------------------------------------------------------------------ data (team rules)
    X, y, pv = tp.load_data(dp.RAW_CSV, feature_set=args.feature_set)
    (X_tr, y_tr, pv_tr), (X_va, y_va, pv_va), (X_te, y_te, pv_te) = tp.split(X, y, pv)
    tp.sanity_check(y_tr, y_va, y_te, pv_te)
    log(f"feature_set={args.feature_set} raw features={X.shape[1]} | team sanity check OK", fh)

    # ------------------------------------------------------------------ non-linear encoding (train only)
    t0 = time.time()
    enc, cont, cat = make_nonlinear_encoder(X_tr)
    A_tr = enc.fit_transform(X_tr)
    A_va, A_te = enc.transform(X_va), enc.transform(X_te)
    groups = output_groups(enc, cont, cat)
    assert len(groups) == A_tr.shape[1], (len(groups), A_tr.shape)
    if args.interactions:
        # pick the K raw features most correlated with the score, on TRAIN only (no leakage)
        num = [c for c in X_tr.columns if c not in tp.NOMINAL]
        med = X_tr[num].median()
        Ztr = X_tr[num].fillna(med)
        corr = Ztr.corrwith(y_tr).abs().sort_values(ascending=False)
        top = list(corr.index[:args.interactions])
        mu, sd = Ztr[top].mean(), Ztr[top].std().replace(0, 1)
        pairs = [(a, b) for i, a in enumerate(top) for b in top[i + 1:]]

        def inter(Xs):
            Z = ((Xs[top].fillna(med[top]) - mu) / sd).to_numpy()
            return np.column_stack([Z[:, top.index(a)] * Z[:, top.index(b)] for a, b in pairs])
        I_tr = inter(X_tr)
        isc = StandardScaler().fit(I_tr)
        A_tr = np.hstack([A_tr, isc.transform(I_tr)])
        A_va = np.hstack([A_va, isc.transform(inter(X_va))])
        A_te = np.hstack([A_te, isc.transform(inter(X_te))])
        groups += [f"{a} x {b}" for a, b in pairs]
        log(f"interactions: {len(pairs)} pairwise products of top {len(top)} features: {', '.join(top)}", fh)
    log(f"encoding: {len(cont)} spline features, {len(cat)} one-hot features -> "
        f"{A_tr.shape[1]} model columns ({time.time()-t0:.0f}s)", fh)

    ybar = float(y_tr.mean())
    yc = y_tr.to_numpy() - ybar
    G = A_tr.T @ A_tr
    Xy = A_tr.T @ yc
    rows = []

    # ------------------------------------------------------------------ tuning on VALIDATION
    t0 = time.time()
    eye = np.eye(G.shape[0])
    for a in RIDGE_ALPHAS:
        w = np.linalg.solve(G + a * eye, Xy)
        rows.append({"model": "Ridge", "l1_ratio": 0.0, "alpha": a, "n_nonzero": int((np.abs(w) > 1e-10).sum()),
                     "train_rmse": root_mean_squared_error(y_tr, ybar + A_tr @ w),
                     "val_rmse": root_mean_squared_error(y_va, ybar + A_va @ w)})
    log(f"Ridge sweep {time.time()-t0:.0f}s", fh)
    for l1 in L1_RATIOS:
        t0 = time.time()
        alphas, coefs, _ = enet_path(A_tr, yc, l1_ratio=l1, n_alphas=N_ALPHAS, eps=1e-4,
                                     precompute=G, Xy=Xy, max_iter=5000, tol=1e-5)
        name = "Lasso" if l1 == 1.0 else "ElasticNet"
        P_tr, P_va = ybar + A_tr @ coefs, ybar + A_va @ coefs
        for j, a in enumerate(alphas):
            rows.append({"model": name, "l1_ratio": l1, "alpha": a, "n_nonzero": int((coefs[:, j] != 0).sum()),
                         "train_rmse": root_mean_squared_error(y_tr, P_tr[:, j]),
                         "val_rmse": root_mean_squared_error(y_va, P_va[:, j])})
        log(f"{name} path {time.time()-t0:.0f}s", fh)
    tune = pd.DataFrame(rows)
    tune.to_csv(out / "tuning_validation.csv", index=False)
    best = {n: g.loc[g.val_rmse.idxmin()] for n, g in tune.groupby("model")}
    for n, b in best.items():
        log(f"best {n}: alpha={b.alpha:.4g} val RMSE={b.val_rmse:.3f} non-zero={b.n_nonzero}", fh)

    # ------------------------------------------------------------------ final fit on TRAIN, score TEST once
    res_rows, preds, fitted = [], {}, {}
    for n, b in best.items():
        if n == "Ridge":
            m = Ridge(alpha=b.alpha)
        elif n == "Lasso":
            m = Lasso(alpha=b.alpha, precompute=True, max_iter=50000, tol=1e-5)
        else:
            m = ElasticNet(alpha=b.alpha, l1_ratio=b.l1_ratio, precompute=True, max_iter=50000, tol=1e-5)
        m.fit(A_tr, y_tr)
        p = m.predict(A_te)
        preds[n], fitted[n] = p, m
        ev = tp.evaluate(p, pv_te)
        res_rows.append({"model": n, "alpha": b.alpha, "l1_ratio": b.l1_ratio, "val_rmse": b.val_rmse,
                         "train_rmse": root_mean_squared_error(y_tr, m.predict(A_tr)),
                         "n_nonzero": int((np.abs(m.coef_) > 1e-10).sum()), **ev})
        log(f"{n:10s} TEST rmse={ev['rmse']:.3f} mae={ev['mae']:.3f} | 10-PV mean rmse={ev['rmse_pv_mean']:.3f} "
            f"mae={ev['mae_pv_mean']:.3f} r2={ev['r2']:.4f}", fh)
    res = pd.DataFrame(res_rows)
    res.to_csv(out / "test_results.csv", index=False)
    sel = res.loc[res.val_rmse.idxmin(), "model"]          # chosen on VALIDATION, not test
    log(f"selected on validation: {sel}", fh)
    w = fitted[sel].coef_

    # ------------------------------------------------------------------ importance per ORIGINAL feature
    # contribution of feature j for each test student = sum of its columns * weights (in points);
    # importance = spread (SD) of that contribution; direction = correlation with the raw answer value.
    gser = pd.Series(groups)
    cb = dp.load_codebook()
    imp_rows, contrib = [], {}
    for g in gser.unique():
        idx = np.where(gser.values == g)[0]
        c = A_te[:, idx] @ w[idx]
        contrib[g] = c
        if g in X_te.columns:
            raw = pd.to_numeric(X_te[g], errors="coerce")
            ok = raw.notna().to_numpy()
            direction = float(np.corrcoef(raw[ok], c[ok])[0, 1]) if ok.sum() > 10 and np.std(c[ok]) > 0 else 0.0
        else:                       # interaction term: no single direction
            direction = float("nan")
        imp_rows.append({"feature": g, "importance_points": float(np.std(c)), "direction": direction,
                         "n_columns": len(idx), "n_nonzero": int((np.abs(w[idx]) > 1e-10).sum()),
                         "description": cb.get(g, "")})
    imp = pd.DataFrame(imp_rows).sort_values("importance_points", ascending=False)
    imp.to_csv(out / "feature_importance.csv", index=False)

    def top_text(k=6):
        t = imp[imp.importance_points > 0].head(k)
        return ", ".join(f"{r.feature} ({'x' if np.isnan(r.direction) else '+' if r.direction > 0 else '-'})"
                         for r in t.itertuples())

    # ------------------------------------------------------------------ team results + figures
    team_csv = ROOT / "outputs" / "team_results.csv"
    tr.save_result(f"{sel}_nonlinear", args.feature_set, preds[sel], pv_te, author="Nikolai",
                   params=f"alpha={best[sel].alpha:.4g}, splines(n_knots={N_KNOTS}) + one-hot answers"
                          + (f" + {args.interactions}-feature interactions" if args.interactions else ""),
                   val_rmse=best[sel].val_rmse, top_features=top_text(), path=team_csv)
    fig = out / "figures"
    tr.plot_pred_vs_actual(preds[sel], pv_te, f"{sel} (non-linear)", fig / f"{sel}_pred_vs_actual.png")
    signed = pd.Series(imp.importance_points.values * np.sign(np.nan_to_num(imp.direction.values, nan=1.0)),
                       index=imp.feature)
    tr.plot_top_features(signed, f"{sel} (non-linear)", fig / f"{sel}_top_features.png",
                         label="spread of effect on score (points); colour = direction",
                         descriptions={r.feature: r.description for r in imp.itertuples() if r.description})
    g = tune[tune.model == sel]
    tr.plot_validation_curve(g.alpha, g.val_rmse, f"{sel} (non-linear)", fig / f"{sel}_validation.png",
                             param="alpha", train_rmse=g.train_rmse, log_x=True)
    # effect curves of the 6 most important continuous features (shows the non-linear shapes)
    import matplotlib.pyplot as plt
    top_cont = [f for f in imp.feature if f in cont][:6]
    if top_cont:
        fig_, axes = plt.subplots(2, 3, figsize=(12, 6.5))
        for ax, f in zip(axes.ravel(), top_cont):
            raw = pd.to_numeric(X_te[f], errors="coerce").to_numpy()
            ok = ~np.isnan(raw)
            o = np.argsort(raw[ok])
            ax.plot(raw[ok][o], contrib[f][ok][o] - np.median(contrib[f][ok]), color=tr.BLUE)
            ax.axhline(0, color=tr.INK2, linewidth=1)
            ax.set(title=f, xlabel="feature value", ylabel="effect on score (points)")
        for ax in axes.ravel()[len(top_cont):]:
            ax.set_visible(False)
        fig_.suptitle(f"{sel} (non-linear): learned effect curves of the top continuous features")
        tr._save(fig_, fig / "effect_curves.png")

    meta = {"tag": tag, "feature_set": args.feature_set, "timestamp": datetime.now().isoformat(timespec="seconds"),
            "n_model_columns": int(A_tr.shape[1]), "interactions_top_k": args.interactions, "n_spline_features": len(cont), "n_onehot_features": len(cat),
            "selected": sel, "test": res.to_dict("records"), "runtime_seconds": round(time.time() - t_start, 1)}
    (out / "metrics.json").write_text(json.dumps(meta, indent=2, default=float))
    log(f"done in {meta['runtime_seconds']}s -> outputs/{tag}", fh)
    fh.close()


if __name__ == "__main__":
    main()
