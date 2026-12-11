"""
Five additional figures, each carrying information not shown by any
figure already produced, all derived from data/model fits already on
disk -- no new training.

  (1) Sensitivity-method agreement: perturbation sensitivity vs.
      permutation importance, all 100 features -- visualizes the 7/10
      top-feature overlap reported only as a number before.
  (2) Nearest-neighbor distance histogram -- the actual distribution
      behind the near-duplicate-detection percentiles (previously only
      reported as a percentile table, never plotted).
  (3) RandomForest hyperparameter sweep heatmap -- a companion to the
      existing LightGBM heatmap; RandomForest's own grid shows a much
      starker max_depth effect, not visible without its own plot.
  (4) Residual distribution by validation design -- the actual error
      SHAPE (symmetric vs. skewed vs. heavy-tailed), not shown by any
      magnitude-only bar chart.
  (5) Calibration reliability curve -- empirical coverage vs. predicted
      uncertainty decile, more granular than the single aggregate
      coverage-fraction bar already shown.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_data, feature_columns, short_feature_label, RANDOM_STATE

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SESS = HERE.parent / "data" / "session"
FIG = SESS / "figures"


def fig_sensitivity_agreement():
    d = json.load(open(SESS / "phase3_sensitivity.json"))
    sens = d["full_perturbation_sensitivity"]
    perm = d["full_permutation_importance_mean"]
    cols = list(sens.keys())

    sens_rank = pd.Series(sens).rank(ascending=False)
    perm_rank = pd.Series(perm).rank(ascending=False)
    top10 = set(sens_rank[sens_rank <= 10].index) | set(perm_rank[perm_rank <= 10].index)

    fig, ax = plt.subplots(figsize=(6.5, 6))
    colors = ["tab:red" if c in top10 else "tab:gray" for c in cols]
    ax.scatter(sens_rank, perm_rank, c=colors, alpha=0.7, s=25)
    for c in top10:
        ax.annotate(short_feature_label(c), (sens_rank[c], perm_rank[c]),
                    fontsize=6, xytext=(3, 3), textcoords="offset points")
    lims = [0, 101]
    ax.plot(lims, lims, "k--", linewidth=0.8)
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel("Rank by perturbation sensitivity")
    ax.set_ylabel("Rank by permutation importance")
    ax.set_title("Agreement between two independent sensitivity measures\n(red = top-10 by either method; 7 of 10 appear in both)")
    plt.tight_layout()
    fig.savefig(FIG / "SX_sensitivity_agreement.png", bbox_inches="tight")
    plt.close(fig)
    print("sensitivity_agreement done")


def fig_nn_distance_histogram():
    df = load_data()
    feat_cols = feature_columns(df, "combined")
    from sklearn.preprocessing import StandardScaler
    from sklearn.neighbors import NearestNeighbors

    X = df[feat_cols].values
    Xs = StandardScaler().fit_transform(X)
    nn = NearestNeighbors(n_neighbors=2, n_jobs=1).fit(Xs)
    dist, _ = nn.kneighbors(Xs)
    nn_dist = dist[:, 1]
    threshold = np.percentile(nn_dist, 1)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.hist(nn_dist, bins=80, range=(0, np.percentile(nn_dist, 99)), color="tab:blue", alpha=0.8)
    ax.axvline(threshold, color="red", linestyle="--",
               label=f"1st-percentile near-duplicate threshold ({threshold:.3f})")
    ax.set_xlabel("Nearest-neighbor Euclidean distance (standardized combined features)")
    ax.set_ylabel("Count")
    ax.set_title("Distribution of nearest-neighbor distances, all 7,367 polymers")
    ax.legend()
    plt.tight_layout()
    fig.savefig(FIG / "SX_nn_distance_histogram.png", bbox_inches="tight")
    plt.close(fig)
    print("nn_distance_histogram done")


def fig_rf_hyperparameter_sweep():
    d = json.load(open(SESS / "phase3_hyperparameter_sweep.json"))
    df = pd.DataFrame(d["results"])
    rf = df[df.model == "RandomForest"].copy()
    rf["max_depth"] = rf["max_depth"].fillna("unlimited")
    pivot = rf.pivot(index="n_estimators", columns="max_depth", values="MAE")
    pivot = pivot[["8", "16", "unlimited"]] if all(c in pivot.columns for c in ["8", "16", "unlimited"]) else pivot

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(pivot.values, cmap="viridis_r")
    ax.set_xticks(range(len(pivot.columns))); ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index))); ax.set_yticklabels(pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, f"{pivot.values[i,j]:.1f}", ha="center", va="center", color="white")
    ax.set_xlabel("max_depth"); ax.set_ylabel("n_estimators")
    plt.colorbar(im, ax=ax, label="MAE (K)")
    ax.set_title("RandomForest hyperparameter sweep (random split)\nmax_depth=8 costs ~23% MAE vs. unlimited, a much starker\neffect than LightGBM shows for the same grid")
    plt.tight_layout()
    fig.savefig(FIG / "SX_rf_hyperparameter_sweep.png", bbox_inches="tight")
    plt.close(fig)
    print("rf_hyperparameter_sweep done")


def fig_residual_distribution():
    pred = pd.read_csv(SESS / "model_predictions_long.csv")
    sub = pred[(pred.model == "LightGBM") & (pred.feature_level == "combined")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=False)
    for ax, split in zip(axes.flat, ["random", "kmeans", "quantile", "source"]):
        resid = sub[sub.split_design == split]["y_true"] - sub[sub.split_design == split]["y_pred"]
        ax.hist(resid, bins=60, color="tab:blue", alpha=0.8)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(f"{split} (skew={resid.skew():.2f})")
        ax.set_xlabel("Residual, true - predicted (K)")
    fig.suptitle("Residual distribution shape, LightGBM, combined features, by validation design")
    plt.tight_layout()
    fig.savefig(FIG / "SX_residual_distributions.png", bbox_inches="tight")
    plt.close(fig)
    print("residual_distributions done")


def fig_calibration_reliability_curve():
    df = pd.read_csv(SESS / "uq_aleatoric_epistemic.csv")
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for split, g in df.groupby("split_design"):
        g = g.dropna(subset=["z_score"]).copy()
        g["decile"] = pd.qcut(g["total_std_K"], 10, labels=False, duplicates="drop")
        rate = g.groupby("decile").apply(lambda x: (x["z_score"].abs() < 1).mean())
        mean_std = g.groupby("decile")["total_std_K"].mean()
        ax.plot(mean_std, rate, marker="o", label=split)
    ax.axhline(0.68, color="gray", linestyle=":", label="ideal (0.68)")
    ax.set_xlabel("Mean predictive std within decile (K)")
    ax.set_ylabel("Empirical fraction within 1 predictive std")
    ax.set_title("Calibration reliability curve by predictive-uncertainty decile\n(finer-grained than the single aggregate coverage fraction)")
    ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(FIG / "SX_calibration_reliability_curve.png", bbox_inches="tight")
    plt.close(fig)
    print("calibration_reliability_curve done")


if __name__ == "__main__":
    fig_sensitivity_agreement()
    fig_nn_distance_histogram()
    fig_rf_hyperparameter_sweep()
    fig_residual_distribution()
    fig_calibration_reliability_curve()


def fig_leakage_comparison():
    d = json.load(open(SESS / "latent_space_duplicate_analysis.json"))["random_split_leakage_test"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.5))
    labels = ["With leakage", "Excluding leakage"]
    mae = [d["with_duplicates_mean_MAE"], d["without_leaky_near_duplicates_mean_MAE"]]
    r2 = [d["with_duplicates_mean_R2"], d["without_leaky_near_duplicates_mean_R2"]]
    axes[0].bar(labels, mae, color=["tab:blue", "tab:orange"])
    axes[0].set_ylabel("MAE (K)", fontsize=13)
    axes[0].set_ylim(25, 27)
    axes[0].tick_params(axis="both", labelsize=12)
    axes[1].bar(labels, r2, color=["tab:blue", "tab:orange"])
    axes[1].set_ylabel("$R^2$", fontsize=13)
    axes[1].set_ylim(0.88, 0.89)
    axes[1].tick_params(axis="both", labelsize=12)
    fig.suptitle(f"Random-split performance with vs.\\ without the {d['total_excluded_as_leaky_across_folds']} "
                 f"leaky near-duplicate test points ({100*d['fraction_of_all_test_points_excluded']:.2f}% of all test points)\n"
                 "-- near-duplicate leakage does not explain the random-split headline number",
                 fontsize=12)
    plt.tight_layout()
    fig.savefig(FIG / "SX_leakage_comparison.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("leakage_comparison done")


def fig_reliability_subgroup():
    d = json.load(open(SESS / "subgroup_failure_pareto_compute.json"))["subgroup_by_reliability_class_random_split_LightGBM_combined"]
    classes = ["gold", "yellow", "black", "red"]
    means = [d[c]["mean"] for c in classes]
    ns = [d[c]["count"] for c in classes]
    fig, ax = plt.subplots(figsize=(6, 5))
    bars = ax.bar([f"{c}\n(n={n})" for c, n in zip(classes, ns)], means,
                  color=["gold", "goldenrod", "lightgray", "red"], edgecolor="black")
    ax.set_ylabel("Mean |residual| (K)")
    ax.set_title("Random-split error by curator reliability class\n(LightGBM, combined features)")
    plt.tight_layout()
    fig.savefig(FIG / "SX_reliability_subgroup.png", bbox_inches="tight")
    plt.close(fig)
    print("reliability_subgroup done")


def fig_robustness_noise_all_designs():
    """Repeats the main text's noise-injection dose-response (Figure 6,
    random split only) across the other three validation designs, to
    confirm the 'noise alone does not explain cross-source failure'
    result is not specific to the easiest split."""
    d = json.load(open(SESS / "phase3_robustness_noise_all_designs.json"))
    df = pd.DataFrame(d["results"])
    fig, ax = plt.subplots(figsize=(7, 5.5))
    design_labels = {"random": "Random", "quantile": "Property-value extrapolation",
                      "kmeans": "Structural-cluster", "source": "Literature-source"}
    markers = {"random": "o", "quantile": "s", "kmeans": "^", "source": "D"}
    for design, label in design_labels.items():
        g = (df[df.split_design == design]
             .groupby("injected_sigma_K")["MAE"].agg(["mean", "std"]).reset_index())
        ax.errorbar(g["injected_sigma_K"], g["mean"], yerr=g["std"],
                     marker=markers[design], capsize=3, label=label)
    ax.axhspan(65, 215, color="red", alpha=0.12, label="real cross-source MAE range (65-215 K)")
    ax.set_xlabel("Injected synthetic label noise, sigma (K)")
    ax.set_ylabel("Test MAE (K)")
    ax.set_title("Noise-injection dose-response across all four validation designs\n"
                  "noise alone stays far below real cross-source failure under every design")
    ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(FIG / "SX_robustness_noise_all_designs.png", bbox_inches="tight")
    plt.close(fig)
    print("robustness_noise_all_designs done")


if __name__ == "__main__":
    fig_leakage_comparison()
    fig_reliability_subgroup()
    fig_robustness_noise_all_designs()
