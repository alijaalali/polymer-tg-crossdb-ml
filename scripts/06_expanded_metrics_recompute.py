"""
Recompute the expanded 19-metric set (see common.py's compute_all_metrics
docstring for the included/excluded rationale) directly from the raw
per-row predictions already saved by script 03
(data/session/model_predictions_long.csv, 1.65M rows) -- no retraining
needed, since every model/split/fold/feature_level combination's predictions
are already on disk.

Output: data/session/model_metrics_expanded.csv (one row per
model x feature_level x split_design x fold, with all 19 metrics).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_data, feature_columns, compute_all_metrics, TARGET_COL

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE.parent / "data" / "session"


def main():
    df = load_data()
    n_features_by_level = {lvl: len(feature_columns(df, lvl)) for lvl in
                            ["sidechain", "backbone", "fullpolymer", "combined"]}
    print("n_features by level:", n_features_by_level)

    pred = pd.read_csv(OUT_DIR / "model_predictions_long.csv")
    print(f"Loaded {len(pred)} prediction rows")

    # For MASE/RMSSE's naive-baseline scale, we need each fold's TRAINING
    # target values. script 03 didn't save y_train directly, but we can
    # reconstruct it: for leave-one-fold-out designs, train = all rows of
    # this (feature_level, split_design) NOT in this fold's test set.
    full_y = df[TARGET_COL].values

    rows = []
    # Precompute, once per (feature_level, split_design) combo, the full
    # set of row_index values covered across ALL its folds -- avoids
    # re-filtering the 1.65M-row dataframe inside the innermost loop.
    for (level, split_design), combo_df in pred.groupby(["feature_level", "split_design"]):
        all_combo_rows = combo_df["row_index"].unique()
        for (model, fold), g in combo_df.groupby(["model", "fold"]):
            test_rows = g["row_index"].values
            train_rows = np.setdiff1d(all_combo_rows, test_rows)
            y_train = full_y[train_rows] if len(train_rows) > 0 else None

            m = compute_all_metrics(
                g["y_true"].values, g["y_pred"].values,
                y_train_for_mase=y_train,
                n_features=n_features_by_level[level],
            )
            m.update({"model": model, "feature_level": level,
                      "split_design": split_design, "fold": fold})
            rows.append(m)

    out = pd.DataFrame(rows)
    out_path = OUT_DIR / "model_metrics_expanded.csv"
    out.to_csv(out_path, index=False)
    print(f"Wrote {len(out)} rows to {out_path}")

    # Quick sanity spot-check: MAE/RMSE/R2/MASE/MAD should match script 03's
    # original model_metrics_summary.csv exactly (same predictions, same
    # formulas for those 5), only the 14 new columns are actually new info.
    orig = pd.read_csv(OUT_DIR / "model_metrics_summary.csv")
    merged = out.merge(
        orig[["model", "feature_level", "split_design", "fold", "MAE", "R2"]],
        on=["model", "feature_level", "split_design", "fold"],
        suffixes=("_new", "_orig"),
    )
    mae_diff = (merged["MAE_new"] - merged["MAE_orig"]).abs().max()
    r2_diff = (merged["R2_new"] - merged["R2_orig"]).abs().max()
    print(f"Sanity check vs script 03 original metrics: max MAE diff={mae_diff:.2e}, "
          f"max R2 diff={r2_diff:.2e} (should be ~0)")


if __name__ == "__main__":
    main()
