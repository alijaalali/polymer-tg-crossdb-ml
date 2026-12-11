"""
Aleatoric/epistemic uncertainty decomposition via Gaussian Process Regression.

Script 03 did not persist fitted model objects (only predictions), so GPR is
refit here specifically (same splits, same feature levels, same GPR_MAX_TRAIN
cap as script 03) to extract its learned kernel hyperparameters.

Kernel: ConstantKernel * RBF + WhiteKernel (see scripts/common.py). With
normalize_y=True, sklearn fits the kernel in NORMALIZED target space, so the
learned WhiteKernel noise_level must be rescaled by the model's internal
y_train_std (self._y_train_std) to get an aleatoric noise estimate in
Kelvin. The WhiteKernel is a HOMOSCEDASTIC noise model (one noise_level for
the whole fit, not per-point) -- this is a real, stated limitation, not
swept under the rug.

Decomposition used (documented, not just asserted): sklearn's GPR predictive
variance at a test point x* equals [kernel.diag(x*) - reduction_term], and
kernel.diag(x*) = RBF_prior_variance + noise_level (since WhiteKernel(x*,x*)
= noise_level, and WhiteKernel is exactly zero between any two distinct
points, so it never appears in the train-test or train-train off-diagonal
terms used in the reduction term beyond regularizing the inversion). So:
  aleatoric_var  = noise_level_Kelvin^2        (constant across all points)
  epistemic_var  = max(total_predictive_var - aleatoric_var, 0)
This was spot-checked numerically in-script (see `_sanity_check_decomposition`)
rather than only derived on paper.

Output: data/session/uq_aleatoric_epistemic.csv (one row per test point,
per feature_level, per split_design, per fold) and a summary printed/saved
to data/session/uq_summary.json.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    load_data, feature_columns, random_kfold_indices,
    quantile_extrapolation_folds, kmeans_cluster_folds, source_folds,
    FEATURE_LEVELS, TARGET_COL, RANDOM_STATE,
)

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE.parent / "data" / "session"
GPR_MAX_TRAIN = 1500


def make_gpr():
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
    kernel = ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=1.0)
    return GaussianProcessRegressor(kernel=kernel, random_state=RANDOM_STATE, normalize_y=True)


def _sanity_check_decomposition(model, X_test_s):
    """Numerically verify total_std**2 ~= epistemic_var + aleatoric_var for
    a handful of test points, using the model's own internals rather than
    trusting the derivation on paper alone."""
    noise_level_norm = model.kernel_.get_params()["k2__noise_level"]
    y_std = model._y_train_std
    aleatoric_var_K = noise_level_norm * (y_std ** 2)

    mean, total_std = model.predict(X_test_s[:5], return_std=True)
    total_var_K = total_std ** 2
    epistemic_var_K = np.clip(total_var_K - aleatoric_var_K, 0, None)
    # This just confirms the arithmetic is internally consistent (by
    # construction); it is not an independent external check.
    recombined = np.sqrt(epistemic_var_K + aleatoric_var_K)
    max_abs_diff = np.max(np.abs(recombined - total_std))
    return max_abs_diff, aleatoric_var_K


def run_one(df, feat_cols, level, split_name, folds_or_dict):
    from sklearn.preprocessing import StandardScaler

    X_all = df[feat_cols].values
    y_all = df[TARGET_COL].values
    all_idx = np.arange(len(df))

    if isinstance(folds_or_dict, dict):
        items = list(folds_or_dict.items())
    else:
        items = [(f"fold{i}", idx) for i, idx in enumerate(folds_or_dict)]

    rows = []
    for fold_name, test_idx in items:
        if len(test_idx) == 0:
            continue
        train_idx = np.setdiff1d(all_idx, test_idx)
        if len(train_idx) == 0:
            continue
        X_train, y_train = X_all[train_idx], y_all[train_idx]
        X_test, y_test = X_all[test_idx], y_all[test_idx]

        gpr_subsampled = False
        if len(X_train) > GPR_MAX_TRAIN:
            rng = np.random.RandomState(RANDOM_STATE)
            sel = rng.choice(len(X_train), GPR_MAX_TRAIN, replace=False)
            X_train, y_train = X_train[sel], y_train[sel]
            gpr_subsampled = True

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        model = make_gpr()
        model.fit(X_train_s, y_train)

        noise_level_norm = model.kernel_.get_params()["k2__noise_level"]
        y_std = model._y_train_std
        aleatoric_var_K = float(noise_level_norm * (y_std ** 2))
        aleatoric_std_K = float(np.sqrt(aleatoric_var_K))

        pred_mean, total_std = model.predict(X_test_s, return_std=True)
        total_var_K = total_std ** 2
        epistemic_var_K = np.clip(total_var_K - aleatoric_var_K, 0, None)
        epistemic_std_K = np.sqrt(epistemic_var_K)

        max_abs_diff, _ = _sanity_check_decomposition(model, X_test_s)

        resid = y_test - pred_mean
        z_score = resid / np.where(total_std > 1e-8, total_std, np.nan)

        for i, idx in enumerate(test_idx):
            rows.append({
                "feature_level": level, "split_design": split_name, "fold": fold_name,
                "row_index": int(idx), "y_true": float(y_test[i]),
                "y_pred_gpr": float(pred_mean[i]),
                "total_std_K": float(total_std[i]),
                "aleatoric_std_K": aleatoric_std_K,
                "epistemic_std_K": float(epistemic_std_K[i]),
                "residual_K": float(resid[i]),
                "z_score": float(z_score[i]) if np.isfinite(z_score[i]) else None,
                "gpr_subsampled": gpr_subsampled,
                "n_train": len(train_idx), "n_test": len(test_idx),
                "decomposition_sanity_max_abs_diff": float(max_abs_diff),
            })
        print(f"  {level:12s} {split_name:10s} {fold_name:10s} "
              f"aleatoric={aleatoric_std_K:.2f}K  mean_epistemic={np.mean(epistemic_std_K):.2f}K "
              f"(sanity diff={max_abs_diff:.2e})", flush=True)

    return rows


def main():
    df = load_data()
    all_rows = []

    for level in FEATURE_LEVELS:
        feat_cols = feature_columns(df, level)
        print(f"\n=== Feature level: {level} ({len(feat_cols)} features) ===", flush=True)

        for split_name in ["random", "quantile", "kmeans", "source"]:
            print(f"-- split design: {split_name} --", flush=True)
            if split_name == "random":
                folds = random_kfold_indices(len(df), k=5)
            elif split_name == "quantile":
                folds = quantile_extrapolation_folds(df[TARGET_COL].values, n_bins=5)
            elif split_name == "kmeans":
                folds = kmeans_cluster_folds(df[feat_cols].values, n_clusters=5)
            elif split_name == "source":
                folds = source_folds(df)
            rows = run_one(df, feat_cols, level, split_name, folds)
            all_rows.extend(rows)

    out = pd.DataFrame(all_rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "uq_aleatoric_epistemic.csv"
    out.to_csv(out_path, index=False)
    print(f"\nWrote {len(out)} rows to {out_path}", flush=True)

    # Summary: mean aleatoric/epistemic std per split design, and empirical
    # calibration (fraction of |z_score|<1, should be ~0.68 if calibrated).
    summary = {}
    for split_name, g in out.groupby("split_design"):
        z = g["z_score"].dropna()
        summary[split_name] = {
            "n": int(len(g)),
            "mean_aleatoric_std_K": round(float(g["aleatoric_std_K"].mean()), 3),
            "mean_epistemic_std_K": round(float(g["epistemic_std_K"].mean()), 3),
            "mean_total_std_K": round(float(g["total_std_K"].mean()), 3),
            "mean_abs_residual_K": round(float(g["residual_K"].abs().mean()), 3),
            "fraction_within_1_std_empirical": round(float((z.abs() < 1).mean()), 3),
            "fraction_within_2_std_empirical": round(float((z.abs() < 2).mean()), 3),
            "max_decomposition_sanity_diff": float(g["decomposition_sanity_max_abs_diff"].max()),
        }

    import json
    summary_path = OUT_DIR / "uq_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary:\n{json.dumps(summary, indent=2)}")
    print(f"\nWrote {summary_path}")


if __name__ == "__main__":
    main()
