"""
Consolidates every analysis run so far (scripts 01-08) into a full set of
draft tables (CSV + Markdown, under data/session/tables/) and figures (PNG,
under data/session/figures/) for the manuscript draft.

Each item below is deliberately chosen to carry UNIQUE information not
shown by any other item -- see the one-line "UNIQUE:" note on each. Items
already produced by earlier scripts (latent_space_tg.png,
latent_space_reliability.png, shap_summary.png) are left as-is, not
regenerated, and are listed here only for completeness of the inventory.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

HERE = Path(__file__).resolve().parent
SESS = HERE.parent / "data" / "session"
TAB = SESS / "tables"
FIG = SESS / "figures"
TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 10, "figure.dpi": 150})


def load_json(name):
    with open(SESS / name) as f:
        return json.load(f)


def save_table(df, name, index=False):
    csv_path = TAB / f"{name}.csv"
    md_path = TAB / f"{name}.md"
    df.to_csv(csv_path, index=index)
    with open(md_path, "w") as f:
        f.write(df.to_markdown(index=index))
    print(f"[table] {name}  ({df.shape[0]} rows)")


def savefig(fig, name):
    path = FIG / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[figure] {name}")


# ============================================================
# TABLE 1: PolyMetriX SI 9x9 cross-test matrix, reanalyzed by
# provenance group (script 02). UNIQUE: only place the shared-parent-
# source vs. genuine-cross-source vs. untraceable-source (C) distinction
# is tabulated with real numbers.
# ============================================================
def table_si_matrix_reanalysis():
    d = load_json("sitest_matrix_reanalysis.json")
    groups = d["group_summaries"]
    rows = []
    for key, g in groups.items():
        rows.append({
            "Group": g["label"], "n_pairs": g["n_pairs"],
            "Mean_MAE_K": g["mean_MAE_K"], "Median_MAE_K": g["median_MAE_K"],
            "Min_MAE_K": g["min_MAE_K"], "Max_MAE_K": g["max_MAE_K"],
        })
    df = pd.DataFrame(rows)
    save_table(df, "T1_polymetrix_SI_matrix_provenance_groups")
    return df


# ============================================================
# TABLE 2: Metrology-literature measurement-reproducibility anchor.
# UNIQUE: the only table of real, external, literature-sourced
# interlaboratory reproducibility numbers (not derived from our own data).
# ============================================================
def table_metrology_anchor():
    rows = [
        {"Technique": "DSC", "Design": "28 labs, 4 polymers (DIN 53765)",
         "Reproducibility": "R = 3-4 degC", "Source": "Affolter et al. 2001"},
        {"Technique": "DSC/DTA", "Design": "23 labs, 7 polymer samples",
         "Reproducibility": "sigma_n <= 3.1 K", "Source": "Nakamura et al. 1988"},
        {"Technique": "DMA", "Design": "ASTM D7028 round robin, before/after correction",
         "Reproducibility": "SD 15.09->7.86 degF (8.4->4.4 K)", "Source": "Opliger 2013"},
        {"Technique": "Multiple (10 apparatus)", "Design": "24 labs, NIST reference material GM 754",
         "Reproducibility": "SD 1.5-1.7 degC (labs), 0.53 degC (within-lab)", "Source": "Garn & Menis 1977"},
        {"Technique": "DSC vs TMA vs DMA", "Design": "same instrument, method-only comparison",
         "Reproducibility": "tens of degC (e.g. 125.8/146.5/156.8 degC, one epoxy)", "Source": "Qin et al. 2025 (quoting Yu et al.)"},
        {"Technique": "DMA vs TMA vs DSC", "Design": "heating-rate-corrected comparison",
         "Reproducibility": "DMA thermal-lag-corrected most reliable", "Source": "Yong et al. 2017"},
    ]
    df = pd.DataFrame(rows)
    save_table(df, "T2_metrology_reproducibility_anchor")
    return df


# ============================================================
# TABLE 3: Main model benchmark -- all 14 models x 4 split designs,
# combined feature level (the headline feature set). UNIQUE: the single
# reference table for "how well does each model do, under each split
# design" -- the paper's primary results table.
# ============================================================
def table_main_benchmark():
    df = pd.read_csv(SESS / "model_metrics_expanded.csv")
    sub = df[df.feature_level == "combined"]
    g = sub.groupby(["model", "split_design"]).agg(
        MAE=("MAE", "mean"), RMSE=("RMSE", "mean"), R2=("R2", "mean"),
        MBE=("MBE", "mean"), WMAPE=("WMAPE", "mean"),
    ).round(3).reset_index()
    pivot_mae = g.pivot(index="model", columns="split_design", values="MAE")
    pivot_mae = pivot_mae[["random", "kmeans", "quantile", "source"]]
    pivot_mae["mean_rank_random_kmeans_source"] = pivot_mae[["random", "kmeans", "source"]].rank().mean(axis=1)
    pivot_mae = pivot_mae.sort_values("mean_rank_random_kmeans_source")
    save_table(pivot_mae.reset_index(), "T3_main_model_benchmark_MAE_by_split")
    return g


# ============================================================
# TABLE 4: Feature-level ablation, all 4 split designs, LightGBM.
# UNIQUE: the only place the source-split feature-richness REVERSAL is
# tabulated alongside the other 3 splits' expected pattern.
# ============================================================
def table_ablation():
    df = pd.read_csv(SESS / "model_metrics_expanded.csv")
    sub = df[df.model == "LightGBM"]
    g = sub.groupby(["feature_level", "split_design"]).agg(
        MAE=("MAE", "mean"), R2=("R2", "mean"), AdjR2=("AdjR2", "mean"),
    ).round(3).reset_index()
    pivot = g.pivot(index="feature_level", columns="split_design", values="MAE")
    pivot = pivot.reindex(["sidechain", "backbone", "fullpolymer", "combined"])
    pivot = pivot[["random", "kmeans", "quantile", "source"]]
    save_table(pivot.reset_index(), "T4_feature_level_ablation_LightGBM_MAE")
    return pivot


# ============================================================
# TABLE 5: Subgroup/slice -- polymer class, random vs quantile split.
# UNIQUE: only place the class-specific failure-mode shift (which classes
# are worst changes between easy and hard splits) is tabulated.
# ============================================================
def table_subgroup_class():
    d = load_json("subgroup_failure_pareto_compute.json")
    rnd = d["subgroup_by_polymer_class_random_split_LightGBM_combined"]
    qtl = d["subgroup_by_polymer_class_quantile_split_LightGBM_combined"]
    rows = []
    for tag, src in [("random_worst", rnd["worst_5"]), ("random_best", rnd["best_5"]),
                     ("quantile_worst", qtl["worst_5"]), ("quantile_best", qtl["best_5"])]:
        for cls, stats in src.items():
            rows.append({"split_and_rank": tag, "polymer_class": cls,
                         "mean_abs_residual_K": stats["mean"], "n": stats.get("count")})
    df = pd.DataFrame(rows)
    save_table(df, "T5_subgroup_polymer_class_random_vs_quantile")
    return df


# ============================================================
# TABLE 6: Bias-variance decomposition (3 models). UNIQUE: only place the
# bias^2/variance split is reported, explaining the model-ranking mechanism.
# ============================================================
def table_bias_variance():
    d = load_json("phase3_bias_variance.json")
    rows = []
    for model, r in d["results"].items():
        rows.append({"model": model, **{k: v for k, v in r.items() if k != "seconds"}})
    df = pd.DataFrame(rows)
    save_table(df, "T6_bias_variance_decomposition")
    return df


# ============================================================
# TABLE 7: Full 19-metric reference readout for the headline config
# (LightGBM, combined features, random split, averaged across folds).
# UNIQUE: the only place every one of the 19 adopted error metrics is
# shown side by side for one real, concrete model/config.
# ============================================================
def table_full_metrics_reference():
    df = pd.read_csv(SESS / "model_metrics_expanded.csv")
    sub = df[(df.model == "LightGBM") & (df.feature_level == "combined")
             & (df.split_design == "random")]
    metric_cols = ["MAE", "RMSE", "MSE", "R2", "AdjR2", "EVS", "MAPE", "SMAPE",
                    "WMAPE", "MASE", "RMSSE", "RAE", "NRMSE", "NMAE", "MSLE",
                    "RMSLE", "MAD", "MaxError", "MBE", "Huber"]
    means = sub[metric_cols].mean().round(4)
    df_out = means.reset_index()
    df_out.columns = ["Metric", "Value_LightGBM_combined_random"]
    save_table(df_out, "T7_full_19_metric_reference_readout")
    return df_out


# ============================================================
# FIGURE 1: Within-polymer Tg disagreement histogram, by reliability
# class. UNIQUE: the empirical measurement/curation-noise floor,
# visualized (numbers already in script 01's JSON, never plotted).
# ============================================================
def fig_within_polymer_disagreement():
    d = load_json("within_polymer_disagreement.json")
    worst = d["worst_15_disagreements"]
    by_rel = d["by_reliability_class"]

    df = pd.read_csv(HERE.parent / "data" / "pilot" / "LAMALAB_CURATED_Tg.csv")
    import ast
    stds = []
    rels = []
    for _, row in df.iterrows():
        try:
            n = float(row["meta.num_of_points"])
        except (TypeError, ValueError):
            continue
        if n and n > 1:
            try:
                s = float(row["meta.std"])
            except (TypeError, ValueError):
                continue
            stds.append(s)
            rels.append(row["meta.reliability"])
    sdf = pd.DataFrame({"std": stds, "reliability": rels})

    fig, ax = plt.subplots(figsize=(7, 5))
    colors = {"gold": "goldenrod", "yellow": "khaki", "red": "red"}
    for rel, c in colors.items():
        vals = sdf[sdf.reliability == rel]["std"]
        if len(vals) == 0:
            continue
        ax.hist(vals, bins=20, range=(0, 60), alpha=0.6, label=f"{rel} (n={len(vals)})", color=c)
    ax.axvline(6, color="black", linestyle="--", label="metrology anchor (~3-6 K)")
    ax.set_xlabel("Within-polymer std across independently reported Tg values (K)")
    ax.set_ylabel("Count")
    ax.set_title("Empirical measurement/curation-noise floor\n(279 polymers with >1 reported Tg value)")
    ax.legend()
    savefig(fig, "F1_within_polymer_disagreement_histogram")


# ============================================================
# FIGURE 2: PolyMetriX SI matrix heatmap, re-rendered with provenance
# grouping annotated. UNIQUE: visualizes the B1/B3/B4-vs-B2 anomaly
# directly (the raw numbers were in script 02's JSON, never plotted).
# ============================================================
def fig_si_matrix_heatmap():
    from scripts_matrix_data import MATRIX, SOURCES  # defined below in this file via exec
    fig, ax = plt.subplots(figsize=(7, 6))
    mat = np.full((len(SOURCES), len(SOURCES)), np.nan)
    for i, a in enumerate(SOURCES):
        for j, b in enumerate(SOURCES):
            if a != b:
                mat[i, j] = MATRIX[a][b]
    im = ax.imshow(mat, cmap="viridis_r")
    ax.set_xticks(range(len(SOURCES))); ax.set_xticklabels(SOURCES, rotation=45)
    ax.set_yticks(range(len(SOURCES))); ax.set_yticklabels(SOURCES)
    for i in range(len(SOURCES)):
        for j in range(len(SOURCES)):
            if not np.isnan(mat[i, j]):
                ax.text(j, i, f"{mat[i,j]:.0f}", ha="center", va="center",
                         color="white" if mat[i, j] > 100 else "black", fontsize=8)
    bicerano = {"B1", "B2", "B3", "B4"}
    for i, a in enumerate(SOURCES):
        if a in bicerano:
            ax.get_xticklabels()[i].set_color("tab:red")
            ax.get_yticklabels()[i].set_color("tab:red")
    plt.colorbar(im, ax=ax, label="Cross-test MAE (K)")
    ax.set_title("PolyMetriX's own published cross-test matrix\n(red labels = declared shared Bicerano-Handbook origin)")
    savefig(fig, "F2_SI_matrix_heatmap_provenance")


# ============================================================
# FIGURE 3: Main model benchmark, 4-panel bar chart (one panel per split
# design). UNIQUE: the only figure showing all 14 models x 4 splits at
# once.
# ============================================================
def fig_main_benchmark():
    df = pd.read_csv(SESS / "model_metrics_expanded.csv")
    sub = df[df.feature_level == "combined"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, split in zip(axes.flat, ["random", "kmeans", "quantile", "source"]):
        g = sub[sub.split_design == split].groupby("model")["MAE"].mean().sort_values()
        colors = ["tab:red" if m in ("OLS", "Ridge", "Lasso", "ElasticNet", "PLS", "MLP") else "tab:blue" for m in g.index]
        ax.barh(g.index, g.values, color=colors)
        ax.set_title(split)
        ax.set_xlabel("Mean MAE (K)")
    fig.suptitle("All 14 models x 4 split designs (combined features)\n(blue = tree ensembles/kernel/instance, red = linear/MLP)")
    plt.tight_layout()
    savefig(fig, "F3_main_benchmark_4panel")


# ============================================================
# FIGURE 4: Feature-level ablation, grouped bar chart, 4 split designs.
# UNIQUE: visualizes the source-split reversal (combined worse than
# fullpolymer-only) directly next to the other 3 splits' expected pattern.
# ============================================================
def fig_ablation():
    df = pd.read_csv(SESS / "model_metrics_expanded.csv")
    sub = df[df.model == "LightGBM"]
    g = sub.groupby(["split_design", "feature_level"])["MAE"].mean().unstack()
    g = g[["sidechain", "backbone", "fullpolymer", "combined"]]
    g = g.reindex(["random", "kmeans", "quantile", "source"])
    fig, ax = plt.subplots(figsize=(9, 5))
    g.plot(kind="bar", ax=ax)
    ax.set_ylabel("MAE (K)")
    ax.set_title("Feature-level ablation (LightGBM) -- note the source-split reversal:\ncombined is WORSE than fullpolymer-only under genuine cross-source extrapolation")
    ax.legend(title="feature level")
    plt.xticks(rotation=0)
    savefig(fig, "F4_feature_level_ablation")


# ============================================================
# FIGURE 5: Learning curves, 2 panels (random, quantile), 3 models.
# UNIQUE: the only figure showing MAE vs. training-set size.
# ============================================================
def fig_learning_curves():
    d = load_json("phase3_learning_curves.json")
    df = pd.DataFrame(d["results"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=False)
    for ax, split in zip(axes, ["random", "quantile"]):
        sub = df[df.split_design == split]
        for model, g in sub.groupby("model"):
            g = g.sort_values("n_train")
            ax.plot(g["n_train"], g["MAE"], marker="o", label=model)
        ax.set_xlabel("Training-set size (n)")
        ax.set_ylabel("MAE (K)")
        ax.set_title(f"{split} split")
        ax.legend()
    fig.suptitle("Learning curves: random split keeps improving, quantile split does not\n(10x data range, same models)")
    plt.tight_layout()
    savefig(fig, "F5_learning_curves")


# ============================================================
# FIGURE 6: UQ aleatoric vs. epistemic magnitude by split design.
# UNIQUE: the uncertainty-decomposition MAGNITUDES (a different piece of
# information from the calibration figure, F7).
# ============================================================
def fig_uq_magnitudes():
    d = load_json("uq_summary.json")
    splits = ["random", "kmeans", "quantile", "source"]
    aleatoric = [d[s]["mean_aleatoric_std_K"] for s in splits]
    epistemic = [d[s]["mean_epistemic_std_K"] for s in splits]
    x = np.arange(len(splits))
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(x - 0.2, aleatoric, width=0.4, label="aleatoric (GPR noise term)")
    ax.bar(x + 0.2, epistemic, width=0.4, label="epistemic (GPR posterior)")
    ax.set_xticks(x); ax.set_xticklabels(splits)
    ax.set_ylabel("Std (K)")
    ax.axhline(5.6, color="black", linestyle="--", label="real metrology/within-polymer anchor (~5.6 K)")
    ax.set_title("GPR aleatoric vs. epistemic uncertainty magnitude by split design\n(note: aleatoric >> real measurement-noise anchor -- see Finding A)")
    ax.legend()
    savefig(fig, "F6_uq_aleatoric_epistemic_magnitudes")


# ============================================================
# FIGURE 7: UQ calibration -- empirical coverage (fraction within 1/2 std)
# by split design. UNIQUE: calibration behavior, distinct from magnitude
# (F6) -- this is what reveals the quantile-split blind spot specifically.
# ============================================================
def fig_uq_calibration():
    d = load_json("uq_summary.json")
    splits = ["random", "kmeans", "source", "quantile"]
    frac1 = [d[s]["fraction_within_1_std_empirical"] for s in splits]
    frac2 = [d[s]["fraction_within_2_std_empirical"] for s in splits]
    x = np.arange(len(splits))
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(x - 0.2, frac1, width=0.4, label="fraction within 1 std (ideal ~0.68)")
    ax.bar(x + 0.2, frac2, width=0.4, label="fraction within 2 std (ideal ~0.95)")
    ax.axhline(0.68, color="gray", linestyle=":", alpha=0.7)
    ax.axhline(0.95, color="gray", linestyle=":", alpha=0.7)
    ax.set_xticks(x); ax.set_xticklabels(splits)
    ax.set_ylabel("Empirical coverage fraction")
    ax.set_title("GPR calibration by split design\nquantile split is badly overconfident (0.51, not 0.68)")
    ax.legend()
    savefig(fig, "F7_uq_calibration")


# ============================================================
# FIGURE 8: Partial dependence plot, top SHAP feature (num_rings).
# UNIQUE: the actual FUNCTIONAL SHAPE of the structure-property
# relationship -- different information from SHAP's importance ranking.
# ============================================================
def fig_pdp():
    d = load_json("phase3_shap.json")
    x = d["pdp_grid_x"]
    y = d["pdp_average_y"]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(x, y, marker=".")
    ax.set_xlabel(d["pdp_top_feature"])
    ax.set_ylabel("Partial dependence on predicted Tg (K)")
    ax.set_title("PDP: predicted Tg vs. ring count (full-polymer level)\n(LightGBM, combined features, random split)")
    savefig(fig, "F8_partial_dependence_num_rings")


# ============================================================
# FIGURE 9: Robustness / noise-injection dose-response curve.
# UNIQUE: the only figure showing how performance degrades with
# calibrated synthetic label noise -- the "ruling out label noise alone"
# evidence, visualized.
# ============================================================
def fig_robustness_noise():
    d = load_json("phase3_robustness_noise.json")
    df = pd.DataFrame(d["results"])
    g = df.groupby("injected_sigma_K")["MAE"].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.errorbar(g["injected_sigma_K"], g["mean"], yerr=g["std"], marker="o", capsize=4)
    ax.axhspan(65, 215, color="red", alpha=0.15, label="real cross-source MAE range (65-215 K)")
    ax.set_xlabel("Injected synthetic label noise, sigma (K)")
    ax.set_ylabel("Test MAE (K)")
    ax.set_title("Dose-response: synthetic label noise alone cannot reach\nthe real cross-source failure scale")
    ax.legend()
    savefig(fig, "F9_robustness_noise_injection")


# ============================================================
# FIGURE 10: Bias-variance decomposition, stacked bar.
# UNIQUE: visualizes bias^2 vs. variance contribution per model directly.
# ============================================================
def fig_bias_variance():
    d = load_json("phase3_bias_variance.json")
    models = list(d["results"].keys())
    bias = [d["results"][m]["bias_squared"] for m in models]
    var = [d["results"][m]["variance"] for m in models]
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.bar(models, bias, label="bias^2")
    ax.bar(models, var, bottom=bias, label="variance")
    ax.set_ylabel("MSE contribution (K^2)")
    ax.set_title("Bias-variance decomposition (25 bootstrap resamples)\nRidge's weakness is bias, not variance")
    ax.legend()
    savefig(fig, "F10_bias_variance_decomposition")


# ============================================================
# FIGURE 11: Hyperparameter-sweep heatmap (LightGBM: n_estimators x
# max_depth). UNIQUE: shows robustness of the result to hyperparameter
# choice -- different information from the single-point default result.
# ============================================================
def fig_hyperparameter_sweep():
    d = load_json("phase3_hyperparameter_sweep.json")
    df = pd.DataFrame(d["results"])
    lgb = df[df.model == "LightGBM"].copy()
    lgb["max_depth"] = lgb["max_depth"].replace(-1, "unlimited")
    pivot = lgb.pivot(index="n_estimators", columns="max_depth", values="MAE")
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(pivot.values, cmap="viridis_r")
    ax.set_xticks(range(len(pivot.columns))); ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index))); ax.set_yticklabels(pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, f"{pivot.values[i,j]:.1f}", ha="center", va="center", color="white")
    ax.set_xlabel("max_depth"); ax.set_ylabel("n_estimators")
    plt.colorbar(im, ax=ax, label="MAE (K)")
    ax.set_title("LightGBM hyperparameter sweep (random split)\ndefaults (300, unlimited) near the optimum")
    savefig(fig, "F11_hyperparameter_sweep_heatmap")


# ============================================================
# FIGURE 12: Subgroup bar chart -- worst/best polymer classes,
# random vs. quantile split side by side. UNIQUE: class-specific
# failure-mode SHIFT between easy and hard regimes.
# ============================================================
def fig_subgroup_class():
    d = load_json("subgroup_failure_pareto_compute.json")
    rnd = d["subgroup_by_polymer_class_random_split_LightGBM_combined"]
    qtl = d["subgroup_by_polymer_class_quantile_split_LightGBM_combined"]
    classes = list(dict.fromkeys(list(rnd["worst_5"]) + list(qtl["worst_5"])))
    rnd_vals = [rnd["worst_5"].get(c, {}).get("mean", np.nan) for c in classes]
    qtl_vals = [qtl["worst_5"].get(c, {}).get("mean", np.nan) for c in classes]
    x = np.arange(len(classes))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - 0.2, rnd_vals, width=0.4, label="random split")
    ax.bar(x + 0.2, qtl_vals, width=0.4, label="quantile split")
    ax.set_xticks(x); ax.set_xticklabels(classes, rotation=30, ha="right")
    ax.set_ylabel("Mean |residual| (K)")
    ax.set_title("Polymer classes among the worst-5, random vs. quantile split\n(different classes dominate each regime)")
    ax.legend()
    plt.tight_layout()
    savefig(fig, "F12_subgroup_class_random_vs_quantile")


# ============================================================
# FIGURE 13: MBE by source group (bias direction). UNIQUE: the only
# figure showing the SIGNED, systematic bias finding (not just magnitude).
# ============================================================
def fig_mbe_by_source():
    df = pd.read_csv(SESS / "model_metrics_expanded.csv")
    src = df[df.split_design == "source"]
    g = src.groupby("fold")["MBE"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["tab:blue" if v < 0 else "tab:red" for v in g.values]
    ax.barh(g.index, g.values, color=colors)
    ax.axvline(0, color="black")
    ax.set_xlabel("Mean Bias Error (K) -- negative = under-predicted, positive = over-predicted")
    ax.set_title("Systematic bias by held-out source group\n(not just noisier -- specific sources run hot/cold in a consistent direction)")
    savefig(fig, "F13_mbe_by_source_group")


# ============================================================
# FIGURE 14: Pareto frontier -- MAE vs. fit time, all 14 models.
# UNIQUE: speed/accuracy trade-off, not shown by any accuracy-only figure.
# ============================================================
def fig_pareto():
    d = load_json("subgroup_failure_pareto_compute.json")
    data = d["pareto_accuracy_vs_cost_random_combined"]
    models = list(data.keys())
    mae = [data[m]["mean_MAE"] for m in models]
    t = [data[m]["mean_fit_seconds"] for m in models]
    optimal = set(d["pareto_optimal_models_fast_to_slow"])
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for m, x, y in zip(models, t, mae):
        c = "tab:red" if m in optimal else "tab:gray"
        ax.scatter(x, y, color=c, s=50)
        ax.annotate(m, (x, y), fontsize=8, xytext=(3, 3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("Mean fit time (s, log scale)")
    ax.set_ylabel("Mean MAE (K)")
    ax.set_title("Pareto frontier: accuracy vs. fit cost\n(red = Pareto-optimal)")
    savefig(fig, "F14_pareto_frontier")


# ============================================================
# FIGURE 15: Compute-scaling -- fit time vs. n_features, log-log, all
# models. UNIQUE: complexity-scaling behavior, distinct from the
# single-point Pareto comparison (F14).
# ============================================================
def fig_compute_scaling():
    d = load_json("subgroup_failure_pareto_compute.json")
    raw = pd.DataFrame(d["raw_fit_time_by_model_and_feature_level"])
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for model, g in raw.groupby("model"):
        g = g.sort_values("n_features")
        ax.plot(g["n_features"], g["mean_fit_seconds"], marker="o", label=model, alpha=0.7)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("n_features (log scale)")
    ax.set_ylabel("Mean fit time (s, log scale)")
    ax.set_title("Computational complexity scaling, all 14 models")
    ax.legend(fontsize=7, ncol=2)
    savefig(fig, "F15_compute_scaling")


# ============================================================
# FIGURE 16: Parity plot (y_true vs. y_pred) with worst-case residuals
# highlighted. UNIQUE: actual prediction-vs-truth geometry and failure
# magnitude/direction -- not shown by any bar-chart-style figure above.
# ============================================================
def fig_parity_worst_case():
    pred = pd.read_csv(SESS / "model_predictions_long.csv")
    sub = pred[(pred.split_design == "random") & (pred.feature_level == "combined")
               & (pred.model == "LightGBM")]
    abs_resid = (sub.y_true - sub.y_pred).abs()
    worst = abs_resid.nlargest(20).index
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.scatter(sub.y_true, sub.y_pred, s=5, alpha=0.3, color="tab:blue")
    ax.scatter(sub.loc[worst, "y_true"], sub.loc[worst, "y_pred"], s=30, color="red", label="worst-20 residuals")
    lims = [sub.y_true.min(), sub.y_true.max()]
    ax.plot(lims, lims, "k--", linewidth=1)
    ax.set_xlabel("True Tg (K)"); ax.set_ylabel("Predicted Tg (K)")
    ax.set_title("Parity plot, LightGBM, combined features, random split")
    ax.legend()
    savefig(fig, "F16_parity_plot_worst_case")


def main():
    # Write the SI-matrix data into a small importable module so the
    # heatmap figure function can reuse scripts/02's matrix without
    # duplicating ~80 numbers by hand a second time.
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "scripts_matrix_data", HERE / "02_sitest_matrix_reanalysis.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.modules["scripts_matrix_data"] = mod

    print("=== Tables ===")
    table_si_matrix_reanalysis()
    table_metrology_anchor()
    table_main_benchmark()
    table_ablation()
    table_subgroup_class()
    table_bias_variance()
    table_full_metrics_reference()

    print("\n=== Figures ===")
    fig_within_polymer_disagreement()
    fig_si_matrix_heatmap()
    fig_main_benchmark()
    fig_ablation()
    fig_learning_curves()
    fig_uq_magnitudes()
    fig_uq_calibration()
    fig_pdp()
    fig_robustness_noise()
    fig_bias_variance()
    fig_hyperparameter_sweep()
    fig_subgroup_class()
    fig_mbe_by_source()
    fig_pareto()
    fig_compute_scaling()
    fig_parity_worst_case()

    print("\nDone. (latent_space_tg.png, latent_space_reliability.png, "
          "shap_summary.png were already produced by earlier scripts and "
          "are not regenerated.)")


if __name__ == "__main__":
    main()
