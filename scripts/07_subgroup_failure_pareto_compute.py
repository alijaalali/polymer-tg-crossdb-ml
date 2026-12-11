"""
Three analyses, all pure reanalysis of data already on disk (script 03's
predictions + metrics) -- no retraining needed:
  (10) Subgroup & slice analysis -- by polymer_class (22 classes) and
       reliability class.
  (11) Error & failure-mode analysis -- deepened beyond script 01's
       within-polymer worst-15 list: worst residuals in the actual
       cross-validated predictions, by split design and polymer class.
  (14) Pareto frontier (accuracy vs. fit cost) -- uses the
       fit_predict_seconds already recorded per fit in script 03.
  (15) Computational complexity & scaling -- fit time vs. n_features and
       vs. n_train, using data already on disk.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE.parent / "data" / "session"


def main():
    pred = pd.read_csv(OUT_DIR / "model_predictions_long.csv")
    metrics = pd.read_csv(OUT_DIR / "model_metrics_expanded.csv")
    orig_metrics = pd.read_csv(OUT_DIR / "model_metrics_summary.csv")
    metrics = metrics.merge(
        orig_metrics[["model", "feature_level", "split_design", "fold", "fit_predict_seconds"]],
        on=["model", "feature_level", "split_design", "fold"], how="left",
    )
    df = pd.read_csv(HERE.parent / "data" / "pilot" / "LAMALAB_CURATED_Tg.csv")

    meta = df[["meta.polymer_class", "meta.reliability"]].reset_index().rename(
        columns={"index": "row_index"}
    )
    pred = pred.merge(meta, on="row_index", how="left")
    pred["abs_resid"] = (pred["y_true"] - pred["y_pred"]).abs()

    result = {}

    # --- (10) Subgroup & slice: by polymer_class, random split, best model ---
    best_model = "LightGBM"
    sub = pred[(pred.split_design == "random") & (pred.feature_level == "combined")
               & (pred.model == best_model)]
    by_class = sub.groupby("meta.polymer_class")["abs_resid"].agg(["mean", "count"]).sort_values("mean", ascending=False)
    by_class = by_class[by_class["count"] >= 10]  # drop classes too thin to trust
    result["subgroup_by_polymer_class_random_split_LightGBM_combined"] = {
        "worst_5": by_class.head(5).round(2).to_dict(orient="index"),
        "best_5": by_class.tail(5).round(2).to_dict(orient="index"),
        "n_classes_with_ge_10_points": int(len(by_class)),
    }

    # By reliability class (random split)
    by_rel = sub.groupby("meta.reliability")["abs_resid"].agg(["mean", "median", "count"])
    result["subgroup_by_reliability_class_random_split_LightGBM_combined"] = \
        by_rel.round(2).to_dict(orient="index")

    # --- (11) Error/failure-mode: worst-20 CV residuals, random split, best model ---
    worst20 = sub.nlargest(20, "abs_resid")[
        ["row_index", "y_true", "y_pred", "abs_resid", "meta.polymer_class", "meta.reliability"]
    ]
    result["worst_20_cv_residuals_random_split_LightGBM_combined"] = worst20.round(2).to_dict(orient="records")

    # Same, but for the quantile (hardest) split, to see if the SAME
    # polymer classes dominate failure there too, or different ones.
    sub_q = pred[(pred.split_design == "quantile") & (pred.feature_level == "combined")
                 & (pred.model == best_model)]
    by_class_q = sub_q.groupby("meta.polymer_class")["abs_resid"].agg(["mean", "count"]).sort_values("mean", ascending=False)
    by_class_q = by_class_q[by_class_q["count"] >= 10]
    result["subgroup_by_polymer_class_quantile_split_LightGBM_combined"] = {
        "worst_5": by_class_q.head(5).round(2).to_dict(orient="index"),
        "best_5": by_class_q.tail(5).round(2).to_dict(orient="index"),
    }

    # --- (14) Pareto frontier: accuracy vs. fit cost ---
    pareto = metrics[(metrics.split_design == "random") & (metrics.feature_level == "combined")]
    pareto_summary = pareto.groupby("model").agg(
        mean_MAE=("MAE", "mean"), mean_fit_seconds=("fit_predict_seconds", "mean")
    ).sort_values("mean_MAE")
    result["pareto_accuracy_vs_cost_random_combined"] = pareto_summary.round(3).to_dict(orient="index")

    # Identify the actual Pareto-optimal set (no other model is both faster
    # AND more accurate)
    pts = pareto_summary.reset_index().sort_values("mean_fit_seconds")
    pareto_optimal = []
    best_mae_so_far = float("inf")
    for _, row in pts.iterrows():
        if row["mean_MAE"] < best_mae_so_far:
            pareto_optimal.append(row["model"])
            best_mae_so_far = row["mean_MAE"]
    result["pareto_optimal_models_fast_to_slow"] = pareto_optimal

    # --- (15) Computational complexity & scaling ---
    scaling = metrics[metrics.split_design == "random"].groupby(
        ["model", "feature_level"]
    ).agg(mean_fit_seconds=("fit_predict_seconds", "mean")).reset_index()
    n_feat_map = {"sidechain": 42, "backbone": 30, "fullpolymer": 28, "combined": 100}
    scaling["n_features"] = scaling["feature_level"].map(n_feat_map)
    # Simple log-log scaling slope per model (time ~ n_features^alpha)
    scaling_slopes = {}
    for model, g in scaling.groupby("model"):
        g = g.sort_values("n_features")
        if (g["mean_fit_seconds"] > 0).all() and len(g) >= 2:
            slope = np.polyfit(np.log(g["n_features"]), np.log(g["mean_fit_seconds"]), 1)[0]
            scaling_slopes[model] = round(float(slope), 2)
    result["fit_time_vs_n_features_loglog_slope"] = scaling_slopes
    result["raw_fit_time_by_model_and_feature_level"] = scaling.round(4).to_dict(orient="records")

    out_path = OUT_DIR / "subgroup_failure_pareto_compute.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"Wrote {out_path}")
    print(json.dumps(result["pareto_optimal_models_fast_to_slow"], indent=2))
    print(json.dumps(result["fit_time_vs_n_features_loglog_slope"], indent=2))


if __name__ == "__main__":
    main()
