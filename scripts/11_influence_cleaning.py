import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, r2_score

from common import load_data, feature_columns, TARGET_COL, RANDOM_STATE, source_folds

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent.parent
SEED = RANDOM_STATE

df = load_data()
feats = feature_columns(df, "combined")
df = df.dropna(subset=[TARGET_COL])
X_all = df[feats].astype(float).fillna(0.0).values
y_all = df[TARGET_COL].astype(float).values
n = len(df)
print(f"Rows: {n}, features: {len(feats)}")

folds = source_folds(df)
print(f"Literature-source groups: {list(folds.keys())}")

# ---------------------------------------------------------------------------
# Cook's distance on the full combined-feature set (diagonal-only leverage,
# never forming the full n x n hat matrix)
# ---------------------------------------------------------------------------

n_components = min(10, X_all.shape[1] - 1, n - 2)
pca = PCA(n_components=n_components, random_state=SEED)
Z = pca.fit_transform(X_all)
lin = LinearRegression().fit(Z, y_all)
resid = y_all - lin.predict(Z)
p = Z.shape[1] + 1
Zd = np.column_stack([np.ones(n), Z])
XtX_inv = np.linalg.pinv(Zd.T @ Zd)
h = np.einsum("ij,jk,ik->i", Zd, XtX_inv, Zd)
h = np.clip(h, 1e-12, 1 - 1e-12)
mse = np.sum(resid ** 2) / (n - p)
cooks_d = (resid ** 2 / (p * mse)) * (h / (1 - h) ** 2)

n_flag = max(1, int(np.ceil(0.01 * n)))
flagged_idx = np.argsort(cooks_d)[::-1][:n_flag]
flagged_set = set(flagged_idx.tolist())
print(f"Flagged top 1%% ({n_flag} of {n}) training points by Cook's distance")

# ---------------------------------------------------------------------------
# Literature-source cross-test: leave-one-source-out, with vs without the
# flagged points, LightGBM-style champion stand-in (RandomForest, matching
# the program's standard champion-model convention for this kind of check)
# ---------------------------------------------------------------------------

results_by_source = {}
for held_out_tag, test_idx in folds.items():
    train_idx = np.array([i for i in range(n) if i not in set(test_idx.tolist())])
    Xtr, ytr = X_all[train_idx], y_all[train_idx]
    Xte, yte = X_all[test_idx], y_all[test_idx]

    model_with = RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=8)
    model_with.fit(Xtr, ytr)
    pred_with = model_with.predict(Xte)
    mae_with = mean_absolute_error(yte, pred_with)
    r2_with = r2_score(yte, pred_with)

    keep_mask = np.array([i not in flagged_set for i in train_idx])
    n_removed = int((~keep_mask).sum())
    model_without = RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=8)
    model_without.fit(Xtr[keep_mask], ytr[keep_mask])
    pred_without = model_without.predict(Xte)
    mae_without = mean_absolute_error(yte, pred_without)
    r2_without = r2_score(yte, pred_without)

    results_by_source[held_out_tag] = dict(
        n_test=int(len(test_idx)), n_removed_from_training=n_removed,
        mae_with_flagged=float(mae_with), r2_with_flagged=float(r2_with),
        mae_without_flagged=float(mae_without), r2_without_flagged=float(r2_without),
    )
    print(f"  held-out source {held_out_tag}: n={len(test_idx)}  "
          f"MAE with={mae_with:.2f} without={mae_without:.2f}  "
          f"R2 with={r2_with:.3f} without={r2_without:.3f}")

mean_mae_with = float(np.mean([v["mae_with_flagged"] for v in results_by_source.values()]))
mean_mae_without = float(np.mean([v["mae_without_flagged"] for v in results_by_source.values()]))
mean_r2_with = float(np.mean([v["r2_with_flagged"] for v in results_by_source.values()]))
mean_r2_without = float(np.mean([v["r2_without_flagged"] for v in results_by_source.values()]))

print(f"\nMean across sources: MAE with={mean_mae_with:.2f} without={mean_mae_without:.2f}  "
      f"R2 with={mean_r2_with:.3f} without={mean_r2_without:.3f}")

out = dict(
    n_total=int(n), n_flagged_top1pct=int(n_flag),
    by_source=results_by_source,
    mean_mae_with_flagged=mean_mae_with, mean_mae_without_flagged=mean_mae_without,
    mean_r2_with_flagged=mean_r2_with, mean_r2_without_flagged=mean_r2_without,
)
out_path = BASE / "data/session/influence_cleaning_results.json"
out_path.parent.mkdir(parents=True, exist_ok=True)
with open(out_path, "w") as f:
    json.dump(out, f, indent=2)
print(f"\nWritten: {out_path}")
