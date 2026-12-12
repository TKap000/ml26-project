"""Train, tune and retrain regularized linear regression models on PISA 2022 math scores.

Data cleaning, split, encoding and scoring come from the team module common/team_prep.py,
so the numbers are comparable with the other models (see common/README.md).

Usage (from the regularized_regression/ folder):
    .venv/bin/python src/train.py --tag shared_full                          # shared prep, all features
    .venv/bin/python src/train.py --feature-set school --tag shared_school   # without non-school features
    .venv/bin/python src/train.py                    # main run, all team features
    .venv/bin/python src/train.py --drop COBN_S --tag no_cobn   # ablation without country of birth
    .venv/bin/python src/train.py --no-missing-flags --tag no_flags   # ablation without missing-value flags

Stages
  1. split 70/15/15 (random_state=7, shuffle=True)
  2. baselines: mean predictor, OLS (no penalty)
  3. tune Ridge / Lasso / ElasticNet hyper-parameters on the VALIDATION set
     (preprocessing is fitted on TRAIN only)
  4. evaluate every tuned model on TEST           -> "train-only" stats (final numbers,
     the agreed team protocol: train -> tune on validation -> test once)
  5. RETRAIN each tuned model on TRAIN+VALIDATION (preprocessing re-fitted) and
     evaluate on TEST                              -> "retrained" stats (extra check only)
  6. robustness: score test predictions against all 10 plausible values
  7. save metrics, tuning tables, coefficients, plots, fitted pipelines
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge, enet_path
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import data_prep as dp  # noqa: E402  (codebook / feature descriptions)

import sys  # noqa: E402
sys.path.insert(0, str(dp.ROOT.parent / "common"))
import team_prep as tp  # noqa: E402  (shared team data prep)
import team_report as tr  # noqa: E402  (shared team results table + plots)
from report import plot_top_coefficients  # noqa: E402

# palette (dataviz reference instance, light mode)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2, "font.size": 10, "savefig.dpi": 150,
})

RIDGE_ALPHAS = np.logspace(-1, 6.5, 31)
L1_RATIOS = [1.0, 0.9, 0.7, 0.5, 0.3, 0.1]  # 1.0 == Lasso
N_ALPHAS = 40


def metrics(y, p) -> dict:
    return {"rmse": float(root_mean_squared_error(y, p)), "mae": float(mean_absolute_error(y, p)),
            "r2": float(r2_score(y, p))}


def log(msg: str, fh):
    line = f"[{datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    fh.write(line + "\n")
    fh.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default=dp.TARGET)
    ap.add_argument("--drop", nargs="*", default=[], help="extra feature columns to drop")
    ap.add_argument("--tag", default="main", help="name of this run (output sub-folder)")
    ap.add_argument("--feature-set", default="full", choices=list(tp.FEATURE_SETS),
                    help="team feature set from common/team_prep.py")
    ap.add_argument("--no-missing-flags", action="store_true", help="do not add missing-value indicator columns")
    args = ap.parse_args()

    out = dp.ROOT / "outputs" / args.tag
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (dp.ROOT / "outputs" / "models").mkdir(parents=True, exist_ok=True)
    fh = open(out / "train_log.txt", "w")
    t_start = time.time()
    res: dict = {"run": args.tag, "timestamp": datetime.now().isoformat(timespec="seconds"),
                 "target": args.target, "dropped_extra": args.drop, "feature_set": args.feature_set, "missing_flags": not args.no_missing_flags}

    # ---------------------------------------------------------------- 1. data + split
    X, y, pv = tp.load_data(dp.RAW_CSV, feature_set=args.feature_set, target=args.target)
    X = X.drop(columns=args.drop, errors="ignore")
    (X_tr, y_tr, pv_tr), (X_va, y_va, pv_va), (X_te, y_te, pv_te) = tp.split(X, y, pv)
    res["data"] = {
        "n_rows": len(X), "n_raw_features": X.shape[1],
        "split": {k: {"n": len(v), "target_mean": float(v.mean()), "target_std": float(v.std())}
                  for k, v in [("train", y_tr), ("validation", y_va), ("test", y_te)]},
        "missing_share_overall": float(X.isna().mean().mean()),
    }
    log(f"rows={len(X)} raw features={X.shape[1]} | train={len(X_tr)} val={len(X_va)} test={len(X_te)}", fh)
    if args.target == tp.TARGET:
        tp.sanity_check(y_tr, y_va, y_te, pv_te)  # stops if split / test set differ from the team's
        log("team sanity check OK (split sizes and baseline RMSE match)", fh)

    # ---------------------------------------------------------------- 2. preprocessing (train only)
    t0 = time.time()
    prep = tp.make_encoder(X_tr, "linear", missing_flags=not args.no_missing_flags)
    A_tr = prep.fit_transform(X_tr)
    A_va, A_te = prep.transform(X_va), prep.transform(X_te)
    feat = prep.named_steps["ct"].get_feature_names_out()
    res["data"]["n_model_features"] = int(A_tr.shape[1])
    log(f"preprocessing fit in {time.time()-t0:.1f}s -> {A_tr.shape[1]} model features", fh)

    # Columns are standardised (mean 0 on train), so with centred y every model below is an
    # exact intercept model: y_hat = ybar + A @ w. Gram matrix is reused for all fits.
    ybar = float(y_tr.mean())
    yc = y_tr.to_numpy() - ybar
    G = A_tr.T @ A_tr
    Xy = A_tr.T @ yc

    tuning_rows, val_best = [], {}

    # mean baseline
    res["baseline_mean"] = {"train": metrics(y_tr, np.full(len(y_tr), ybar)),
                            "validation": metrics(y_va, np.full(len(y_va), ybar)),
                            "test": metrics(y_te, np.full(len(y_te), ybar))}
    # OLS (min-norm least squares; indicator columns can be collinear)
    w_ols = np.linalg.lstsq(G, Xy, rcond=None)[0]
    res["baseline_ols"] = {"train": metrics(y_tr, ybar + A_tr @ w_ols),
                           "validation": metrics(y_va, ybar + A_va @ w_ols),
                           "test_trainonly": metrics(y_te, ybar + A_te @ w_ols)}
    log(f"mean baseline val RMSE={res['baseline_mean']['validation']['rmse']:.2f} | "
        f"OLS val RMSE={res['baseline_ols']['validation']['rmse']:.2f}", fh)

    # ---------------------------------------------------------------- 3a. Ridge sweep
    t0 = time.time()
    eye = np.eye(G.shape[0])
    for a in RIDGE_ALPHAS:
        w = np.linalg.solve(G + a * eye, Xy)
        r_tr, r_va = metrics(y_tr, ybar + A_tr @ w), metrics(y_va, ybar + A_va @ w)
        tuning_rows.append({"model": "Ridge", "l1_ratio": 0.0, "alpha": a, "n_nonzero": int((np.abs(w) > 1e-10).sum()),
                            "train_rmse": r_tr["rmse"], "val_rmse": r_va["rmse"], "val_mae": r_va["mae"], "val_r2": r_va["r2"]})
    log(f"Ridge sweep ({len(RIDGE_ALPHAS)} alphas) {time.time()-t0:.1f}s", fh)

    # ---------------------------------------------------------------- 3b. Lasso / ElasticNet paths
    for l1 in L1_RATIOS:
        t0 = time.time()
        alphas, coefs, _ = enet_path(A_tr, yc, l1_ratio=l1, n_alphas=N_ALPHAS, eps=1e-4,
                                     precompute=G, Xy=Xy, max_iter=5000, tol=1e-6)
        name = "Lasso" if l1 == 1.0 else "ElasticNet"
        P_tr, P_va = ybar + A_tr @ coefs, ybar + A_va @ coefs
        for j, a in enumerate(alphas):
            r_tr, r_va = metrics(y_tr, P_tr[:, j]), metrics(y_va, P_va[:, j])
            tuning_rows.append({"model": name, "l1_ratio": l1, "alpha": a, "n_nonzero": int((coefs[:, j] != 0).sum()),
                                "train_rmse": r_tr["rmse"], "val_rmse": r_va["rmse"], "val_mae": r_va["mae"], "val_r2": r_va["r2"]})
        log(f"{name} l1_ratio={l1} path ({len(alphas)} alphas) {time.time()-t0:.1f}s", fh)

    tune = pd.DataFrame(tuning_rows)
    tune.to_csv(out / "tuning_validation.csv", index=False)
    for name, g in tune.groupby("model"):
        b = g.loc[g.val_rmse.idxmin()]
        val_best[name] = {"alpha": float(b.alpha), "l1_ratio": float(b.l1_ratio),
                          "val_rmse": float(b.val_rmse), "val_mae": float(b.val_mae), "val_r2": float(b.val_r2),
                          "train_rmse": float(b.train_rmse), "n_nonzero": int(b.n_nonzero)}
        log(f"best {name}: alpha={b.alpha:.4g} l1_ratio={b.l1_ratio} val RMSE={b.val_rmse:.3f} "
            f"MAE={b.val_mae:.3f} nonzero={b.n_nonzero}", fh)
    res["validation_best"] = val_best

    # sparsest Lasso within 0.5 RMSE point of the best (an interpretable alternative)
    las = tune[tune.model == "Lasso"]
    sp = las[las.val_rmse <= las.val_rmse.min() + 0.5].sort_values("n_nonzero").iloc[0]
    val_best["Lasso_sparse"] = {"alpha": float(sp.alpha), "l1_ratio": 1.0, "val_rmse": float(sp.val_rmse),
                                "val_mae": float(sp.val_mae), "val_r2": float(sp.val_r2),
                                "train_rmse": float(sp.train_rmse), "n_nonzero": int(sp.n_nonzero)}
    log(f"sparse Lasso (<=+0.5 RMSE): alpha={sp.alpha:.4g} nonzero={sp.n_nonzero} val RMSE={sp.val_rmse:.3f}", fh)

    # ---------------------------------------------------------------- 4+5. test: train-only vs retrained
    def make_model(name, hp, n_ratio=1.0):
        if name == "Ridge":
            # sklearn Ridge penalises sum of squares: scale alpha with sample size so the
            # retrained model has the same effective regularisation strength.
            return Ridge(alpha=hp["alpha"] * n_ratio)
        if name.startswith("Lasso"):
            return Lasso(alpha=hp["alpha"], precompute=True, max_iter=5000, tol=1e-6)
        return ElasticNet(alpha=hp["alpha"], l1_ratio=hp["l1_ratio"], precompute=True, max_iter=5000, tol=1e-6)

    X_trva = pd.concat([X_tr, X_va]); y_trva = pd.concat([y_tr, y_va])
    n_ratio = len(X_trva) / len(X_tr)
    final, test_rows, preds = {}, [], {}
    candidates = ["OLS", "Ridge", "Lasso", "ElasticNet", "Lasso_sparse"]
    for name in candidates:
        hp = val_best.get(name, {})
        # train-only model (fitted on the preprocessed train matrix)
        t0 = time.time()
        m1 = LinearRegression() if name == "OLS" else make_model(name, hp)
        m1.fit(A_tr, y_tr)
        p1 = m1.predict(A_te)
        t_fit1 = time.time() - t0
        # retrained on train+validation, full pipeline (preprocessing refit)
        t0 = time.time()
        m2 = Pipeline([("prep", tp.make_encoder(X_trva, "linear", missing_flags=not args.no_missing_flags)),
                       ("model", LinearRegression() if name == "OLS" else make_model(name, hp, n_ratio))])
        m2.fit(X_trva, y_trva)
        p2 = m2.predict(X_te)
        t_fit2 = time.time() - t0
        coef = m2.named_steps["model"].coef_
        shared = tp.evaluate(p1, pv_te)  # team scoring of the FINAL (train-only) model
        row = {"model": name, "alpha": hp.get("alpha"), "l1_ratio": hp.get("l1_ratio"),
               "val_rmse": hp.get("val_rmse", res["baseline_ols"]["validation"]["rmse"]),
               **{f"test_trainonly_{k}": v for k, v in metrics(y_te, p1).items()},
               "test_trainonly_rmse_pv_mean": shared["rmse_pv_mean"],
               "test_trainonly_mae_pv_mean": shared["mae_pv_mean"],
               **{f"test_retrained_{k}": v for k, v in metrics(y_te, p2).items()},
               "train_retrained_rmse": metrics(y_trva, m2.predict(X_trva))["rmse"],
               "n_nonzero_retrained": int((np.abs(coef) > 1e-10).sum()), "n_features": int(coef.size),
               "fit_seconds_trainonly": round(t_fit1, 1), "fit_seconds_retrained": round(t_fit2, 1)}
        # robustness over the 10 plausible values
        pv_rmse = [root_mean_squared_error(pv_te.iloc[:, i], p2) for i in range(10)]
        row["test_retrained_rmse_PV1_10_mean"] = float(np.mean(pv_rmse))
        row["test_retrained_rmse_PV1_10_min"] = float(np.min(pv_rmse))
        row["test_retrained_rmse_PV1_10_max"] = float(np.max(pv_rmse))
        row["test_retrained_rmse_vs_PVavg"] = float(root_mean_squared_error(pv_te.mean(axis=1), p2))
        test_rows.append(row)
        preds[name] = p1
        final[name] = Pipeline([("prep", prep), ("model", m1)])  # train-only = final model
        joblib.dump(final[name], dp.ROOT / "outputs" / "models" / f"{args.tag}_{name}.joblib", compress=3)
        log(f"{name:12s} test RMSE train-only={row['test_trainonly_rmse']:.3f} "
            f"MAE={row['test_trainonly_mae']:.3f} (PV-mean {shared['rmse_pv_mean']:.3f}) | retrained={row['test_retrained_rmse']:.3f} "
            f"MAE={row['test_retrained_mae']:.3f} R2={row['test_retrained_r2']:.4f} nonzero={row['n_nonzero_retrained']}", fh)

    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(out / "test_results.csv", index=False)
    res["test"] = test_rows
    reg = test_df[test_df.model.isin(["Ridge", "Lasso", "ElasticNet"])]
    best_name = reg.loc[reg.val_rmse.idxmin(), "model"]
    res["selected_model"] = best_name
    log(f"selected (lowest validation RMSE among regularized): {best_name}", fh)

    # ---------------------------------------------------------------- coefficients
    cb = dp.load_codebook()
    coef_tables = {}
    for name in ["Ridge", "Lasso", "ElasticNet", "Lasso_sparse"]:
        m = final[name]
        names = m.named_steps["prep"].named_steps["ct"].get_feature_names_out()
        c = pd.DataFrame({"feature": names, "coef_points_per_SD": m.named_steps["model"].coef_})
        c["abs"] = c.coef_points_per_SD.abs()
        c["description"] = [dp.describe_feature(f, cb) for f in c.feature]
        c = c.sort_values("abs", ascending=False).drop(columns="abs")
        c.to_csv(out / f"coefficients_{name}.csv", index=False)
        coef_tables[name] = c
    pd.DataFrame({"y_true_PV1MATH": y_te.to_numpy(), **{f"pred_{k}": v for k, v in preds.items()}},
                 index=y_te.index).to_csv(out / "test_predictions.csv", index_label="row_id")

    # ---------------------------------------------------------------- team results table + team plots
    # feature-set label: plain "full"/"school" for the standard runs, run tag added for ablations
    fs_label = args.feature_set if not (args.drop or args.no_missing_flags) else f"{args.feature_set}-{args.tag}"
    team_csv = dp.ROOT / "outputs" / "team_results.csv"

    def top_text(name, k=5):
        if name not in coef_tables:
            return ""
        c = coef_tables[name]
        c = c[~c.feature.str.startswith(("missingindicator_", *[n + "_" for n in tp.NOMINAL]))]
        return ", ".join(f"{f} ({'+' if v > 0 else '-'})" for f, v in zip(c.feature.head(k), c.coef_points_per_SD.head(k)))

    for row in test_rows:
        name = row["model"]
        params = "" if name == "OLS" else (f"alpha={row['alpha']:.4g}" + ("" if name == "Ridge" else f", l1_ratio={row['l1_ratio']}"))
        tr.save_result(name, fs_label, preds[name], pv_te, author="Nikolai", params=params,
                       val_rmse=row["val_rmse"], top_features=top_text(name), path=team_csv)
    log(f"team results saved -> {team_csv.name} (feature_set={fs_label})", fh)

    team_dir = out / "figures" / "team"
    base_rmse = tp.baseline(y_tr, pv_te)["rmse"]
    tr.plot_model_comparison(team_csv, team_dir / "model_comparison.png", feature_set=fs_label, baseline_rmse=base_rmse)
    tr.plot_pred_vs_actual(preds[best_name], pv_te, best_name, team_dir / f"{best_name}_pred_vs_actual.png")
    bc = coef_tables[best_name]
    tr.plot_top_features(pd.Series(bc.coef_points_per_SD.values, index=bc.feature), best_name,
                         team_dir / f"{best_name}_top_features.png",
                         descriptions={f: d for f, d in zip(bc.feature, bc.description) if isinstance(d, str) and d})
    rg = tune[tune.model == "Ridge"]
    tr.plot_validation_curve(rg.alpha, rg.val_rmse, "Ridge", team_dir / "Ridge_validation.png",
                             param="alpha", train_rmse=rg.train_rmse, log_x=True)
    lg = tune[tune.model == "Lasso"]
    tr.plot_validation_curve(lg.alpha, lg.val_rmse, "Lasso", team_dir / "Lasso_validation.png",
                             param="alpha", train_rmse=lg.train_rmse, log_x=True)
    log(f"team plots -> {team_dir.relative_to(dp.ROOT)}", fh)

    # ---------------------------------------------------------------- figures
    fig_dir = out / "figures"
    # validation curves
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    r = tune[tune.model == "Ridge"]
    ax[0].plot(r.alpha, r.val_rmse, color=BLUE, label="validation")
    ax[0].plot(r.alpha, r.train_rmse, color=ORANGE, label="train", linestyle="--")
    ax[0].axvline(val_best["Ridge"]["alpha"], color=INK2, linewidth=1)
    ax[0].set(xscale="log", xlabel="alpha (Ridge)", ylabel="RMSE (points)", title="Ridge: RMSE vs penalty")
    ax[0].legend(frameon=False)
    cols = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, "#6250d6"]
    for i, l1 in enumerate(L1_RATIOS):
        g = tune[(tune.l1_ratio == l1) & (tune.model != "Ridge")]
        ax[1].plot(g.alpha, g.val_rmse, color=cols[i], label=f"l1_ratio={l1}" + (" (Lasso)" if l1 == 1 else ""))
    ax[1].set(xscale="log", xlabel="alpha (Lasso / ElasticNet)", ylabel="validation RMSE (points)",
              title="Lasso / ElasticNet: validation RMSE vs penalty")
    ax[1].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / "validation_curves.png"); plt.close(fig)

    # lasso sparsity
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(las.n_nonzero, las.val_rmse, color=BLUE, marker="o", markersize=4)
    ax.set(xlabel="number of non-zero coefficients", ylabel="validation RMSE (points)",
           title="Lasso: accuracy vs number of features kept")
    fig.tight_layout(); fig.savefig(fig_dir / "lasso_sparsity.png"); plt.close(fig)

    # predicted vs actual, residuals (selected model)
    p = preds[best_name]; resid = y_te.to_numpy() - p
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    hb = ax[0].hexbin(y_te, p, gridsize=70, cmap="Blues", mincnt=1, bins="log")
    lim = [min(y_te.min(), p.min()), max(y_te.max(), p.max())]
    ax[0].plot(lim, lim, color=INK2, linewidth=1)
    ax[0].set(xlabel="actual PV1MATH", ylabel="predicted", title=f"{best_name} (train-only): test set")
    fig.colorbar(hb, ax=ax[0], label="students (log)")
    ax[1].hist(resid, bins=80, color=BLUE, edgecolor=SURF, linewidth=0.5)
    ax[1].set(xlabel="residual (actual - predicted)", ylabel="students",
              title=f"Residuals: mean {resid.mean():.2f}, sd {resid.std():.1f}")
    fig.tight_layout(); fig.savefig(fig_dir / "pred_vs_actual_residuals.png"); plt.close(fig)

    # top coefficients
    for name in coef_tables:
        plot_top_coefficients(coef_tables[name], name, fig_dir / f"top_coefficients_{name}.png")

    # model comparison
    fig, ax = plt.subplots(figsize=(7, 4))
    names = ["mean"] + list(test_df.model)
    rm = [res["baseline_mean"]["test"]["rmse"]] + list(test_df.test_trainonly_rmse)
    ma = [res["baseline_mean"]["test"]["mae"]] + list(test_df.test_trainonly_mae)
    xx = np.arange(len(names))
    ax.bar(xx - 0.2, rm, 0.38, color=BLUE, label="RMSE")
    ax.bar(xx + 0.2, ma, 0.38, color=ORANGE, label="MAE")
    ax.axhline(50, color=INK2, linewidth=1, linestyle="--"); ax.text(len(names) - 0.5, 51, "target RMSE 50", ha="right", color=INK2)
    ax.set_xticks(xx, names, rotation=20); ax.set(ylabel="points (test set)", title="Test error by model (train-only)")
    ax.legend(frameon=False); ax.grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(fig_dir / "model_comparison.png"); plt.close(fig)

    res["runtime_seconds"] = round(time.time() - t_start, 1)
    (out / "metrics.json").write_text(json.dumps(res, indent=2, default=float))

    # append to the cross-run history
    hist = dp.ROOT / "outputs" / "run_history.csv"
    h = test_df.assign(run=args.tag, timestamp=res["timestamp"], dropped=" ".join(args.drop), missing_flags=not args.no_missing_flags,
                       feature_set=args.feature_set, n_model_features=res["data"]["n_model_features"])
    if hist.exists():  # concat (not raw append) so new columns never misalign old rows
        h = pd.concat([pd.read_csv(hist), h], ignore_index=True)
    h.to_csv(hist, index=False)
    log(f"done in {res['runtime_seconds']}s -> {out}", fh)
    fh.close()


if __name__ == "__main__":
    main()
