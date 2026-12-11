"""
Core benchmarking run: trains all 14 model families x 4 feature levels x 4
split designs (random 5-fold, Tg-quantile extrapolation, KMeans-cluster
LOCOCV-style, and real post-merge source cross-test) on the curated
PolyMetriX Tg dataset. Every later analysis script (SHAP, UQ, ablation,
learning curves, etc.) reuses the predictions/models this script produces
instead of re-fitting from scratch.

Run modes:
  --quick   : small subsample (n=400), 1 split (random), 3 fast models only.
              A smoke test, not the real result.
  (default) : full run. Intended to be submitted via PBS
              (scripts/03_train_all_models.pbs) rather than run interactively,
              since it trains 14 models across 4 feature levels and 4 split
              designs.

Outputs (under data/session/):
  model_predictions_long.csv  -- one row per (model, feature_level,
                                   split_design, fold, sample), with y_true,
                                   y_pred, and the row's original dataframe
                                   index (for later subgroup/slice joins).
  model_metrics_summary.csv   -- one row per (model, feature_level,
                                   split_design, fold) with the full
                                   standing metric set.
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    load_data, feature_columns, get_model_registry, MODEL_NAMES,
    NEEDS_SCALING, compute_all_metrics, random_kfold_indices,
    quantile_extrapolation_folds, kmeans_cluster_folds, source_folds,
    FEATURE_LEVELS, TARGET_COL, RANDOM_STATE,
)

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE.parent / "data" / "session"

# GPR is O(n^3) -- cap its training-set size per fold, documented honestly
# rather than silently degraded.
GPR_MAX_TRAIN = 1500


def fit_predict(model_name, model_factory, X_train, y_train, X_test):
    from sklearn.preprocessing import StandardScaler

    gpr_subsampled = False
    if model_name == "GPR" and len(X_train) > GPR_MAX_TRAIN:
        rng = np.random.RandomState(RANDOM_STATE)
        sel = rng.choice(len(X_train), GPR_MAX_TRAIN, replace=False)
        X_train = X_train[sel]
        y_train = y_train[sel]
        gpr_subsampled = True

    if model_name in NEEDS_SCALING:
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)
    else:
        X_train_s, X_test_s = X_train, X_test

    model = model_factory()
    model.fit(X_train_s, y_train.ravel() if model_name != "PLS" else y_train.reshape(-1, 1))
    pred = model.predict(X_test_s)
    pred = np.asarray(pred).ravel()
    return pred, model, gpr_subsampled


def run_split_design(df, feat_cols, split_name, folds_or_dict, registry, model_subset, y_train_pool):
    """folds_or_dict: either a list of index arrays (leave-one-fold-out over
    the WHOLE dataset) or a dict {name: indices} (source cross-test, where
    each named group is held out in turn, trained on the union of the rest)."""
    pred_rows = []
    metric_rows = []

    X_all = df[feat_cols].values
    y_all = df[TARGET_COL].values

    if isinstance(folds_or_dict, dict):
        items = list(folds_or_dict.items())
    else:
        items = [(f"fold{i}", idx) for i, idx in enumerate(folds_or_dict)]

    all_idx = np.arange(len(df))

    for fold_name, test_idx in items:
        if len(test_idx) == 0:
            continue
        train_idx = np.setdiff1d(all_idx, test_idx)
        if len(train_idx) == 0:
            continue
        X_train, y_train = X_all[train_idx], y_all[train_idx]
        X_test, y_test = X_all[test_idx], y_all[test_idx]

        for model_name in model_subset:
            factory = registry[model_name]
            t0 = time.time()
            try:
                pred, _, gpr_sub = fit_predict(model_name, factory, X_train, y_train, X_test)
            except Exception as e:  # noqa: BLE001
                print(f"  [SKIP] {model_name} / {split_name} / {fold_name}: {e}")
                continue
            dt = time.time() - t0

            m = compute_all_metrics(y_test, pred, y_train_for_mase=y_train)
            m.update({
                "model": model_name, "split_design": split_name, "fold": fold_name,
                "n_train": len(train_idx), "n_test": len(test_idx),
                "fit_predict_seconds": round(dt, 3),
            })
            metric_rows.append(m)

            for i, idx in enumerate(test_idx):
                pred_rows.append({
                    "row_index": int(idx), "model": model_name,
                    "split_design": split_name, "fold": fold_name,
                    "y_true": float(y_test[i]), "y_pred": float(pred[i]),
                })
            print(f"  {model_name:12s} {split_name:10s} {fold_name:10s} "
                  f"MAE={m['MAE']:.2f} R2={m['R2']:.3f} ({dt:.1f}s)", flush=True)

    return pred_rows, metric_rows


def already_done_combos(metric_path):
    """For --resume: (feature_level, split_design) combos already fully
    written to disk from a prior (possibly killed) run."""
    if not Path(metric_path).exists():
        return set()
    try:
        prior = pd.read_csv(metric_path)
    except Exception:  # noqa: BLE001
        return set()
    if prior.empty:
        return set()
    return set(zip(prior["feature_level"], prior["split_design"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="login-node smoke test only")
    ap.add_argument("--feature-levels", nargs="+", default=None)
    ap.add_argument("--splits", nargs="+", default=None,
                     choices=["random", "quantile", "kmeans", "source"])
    ap.add_argument("--resume", action="store_true",
                     help="skip (feature_level, split_design) combos already "
                          "written to the output CSVs from a prior run")
    args = ap.parse_args()

    df = load_data()
    registry = get_model_registry()

    if args.quick:
        df = df.sample(n=400, random_state=RANDOM_STATE).reset_index(drop=True)
        feature_levels = args.feature_levels or ["combined"]
        splits = args.splits or ["random"]
        model_subset = ["Ridge", "RandomForest", "GBR"]
        print(f"QUICK SMOKE TEST: n={len(df)}, feature_levels={feature_levels}, "
              f"splits={splits}, models={model_subset}", flush=True)
    else:
        feature_levels = args.feature_levels or FEATURE_LEVELS
        splits = args.splits or ["random", "quantile", "kmeans", "source"]
        model_subset = MODEL_NAMES
        print(f"FULL RUN: n={len(df)}, feature_levels={feature_levels}, "
              f"splits={splits}, models={model_subset}", flush=True)
        print("This should be running under PBS, not the login node.", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "_quick" if args.quick else ""
    pred_path = OUT_DIR / f"model_predictions_long{suffix}.csv"
    metric_path = OUT_DIR / f"model_metrics_summary{suffix}.csv"

    done = already_done_combos(metric_path) if args.resume else set()
    if done:
        print(f"RESUME: {len(done)} (feature_level, split_design) combos already done, skipping them.", flush=True)
    elif not args.resume:
        # Fresh run (not resuming): start the output files clean.
        for p in (pred_path, metric_path):
            if Path(p).exists():
                Path(p).unlink()

    pred_header_written = Path(pred_path).exists() and Path(pred_path).stat().st_size > 0
    metric_header_written = Path(metric_path).exists() and Path(metric_path).stat().st_size > 0

    total_pred_rows = 0
    total_metric_rows = 0

    for level in feature_levels:
        feat_cols = feature_columns(df, level)
        print(f"\n=== Feature level: {level} ({len(feat_cols)} features) ===", flush=True)

        for split_name in splits:
            if (level, split_name) in done:
                print(f"-- split design: {split_name} -- SKIPPED (already done)", flush=True)
                continue
            print(f"-- split design: {split_name} --", flush=True)
            if split_name == "random":
                folds = random_kfold_indices(len(df), k=5)
            elif split_name == "quantile":
                folds = quantile_extrapolation_folds(df[TARGET_COL].values, n_bins=5)
            elif split_name == "kmeans":
                folds = kmeans_cluster_folds(df[feat_cols].values, n_clusters=5)
            elif split_name == "source":
                folds = source_folds(df)
            else:
                raise ValueError(split_name)

            pred_rows, metric_rows = run_split_design(
                df, feat_cols, split_name, folds, registry, model_subset,
                y_train_pool=df[TARGET_COL].values,
            )
            for r in pred_rows:
                r["feature_level"] = level
            for r in metric_rows:
                r["feature_level"] = level

            # Checkpoint to disk immediately after each (level, split) combo
            # finishes -- a killed/timed-out job still leaves usable partial
            # results, and --resume can pick up from here.
            if pred_rows:
                pd.DataFrame(pred_rows).to_csv(
                    pred_path, mode="a", index=False, header=not pred_header_written,
                )
                pred_header_written = True
            if metric_rows:
                pd.DataFrame(metric_rows).to_csv(
                    metric_path, mode="a", index=False, header=not metric_header_written,
                )
                metric_header_written = True
            total_pred_rows += len(pred_rows)
            total_metric_rows += len(metric_rows)
            print(f"  [checkpointed {level}/{split_name}: "
                  f"+{len(pred_rows)} pred rows, +{len(metric_rows)} metric rows]", flush=True)

    print(f"\nDone. This run added {total_pred_rows} prediction rows to {pred_path}", flush=True)
    print(f"This run added {total_metric_rows} metric rows to {metric_path}", flush=True)


if __name__ == "__main__":
    main()
