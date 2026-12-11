"""
Latent-space / near-duplicate detection analysis.

Context: the final curated dataset (7367 rows) has ALREADY been deduplicated
by exact PSMILES (PolyMetriX's own curation funnel, see docs/datasets.md and
the npj paper's Fig. 7 -- 8992 -> 7874 -> 7367). So there are no literal
duplicate PSMILES left to find. The real, still-open question is whether
NEAR-duplicate structures (distinct PSMILES, near-identical descriptor
vectors -- e.g. a chain-length or minor-substituent variant) exist in large
enough numbers to inflate the random-split headline performance by letting
a test point's near-twin sit in the training fold. This directly tests the
Tier-2 "near-duplicate subset" hypothesis from scripts 01-02, independently
of that script's noisier post-merge source-tag analysis.

Steps:
  1. Nearest-neighbor Euclidean distance (standardized combined features)
     for every polymer to its closest OTHER polymer in the dataset.
  2. Quantify how many near-duplicate pairs exist (distance below a
     data-driven threshold) and inspect their Tg/polymer_class agreement.
  3. PCA + UMAP 2D projections, colored by source/reliability/polymer_class,
     for visual inspection.
  4. The real test: re-run the standard random 5-fold CV (LightGBM, the
     best-performing model from script 03) EXCLUDING, from each test fold,
     any point whose nearest neighbor is in that fold's training set within
     the near-duplicate threshold -- compare MAE/R2 with vs. without those
     points to see whether the headline random-split number is partly
     propped up by near-duplicates.

Output: data/session/latent_space_duplicate_analysis.json and two PNG
figures under data/session/figures/.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    load_data, feature_columns, get_model_registry, compute_all_metrics,
    random_kfold_indices, TARGET_COL, RANDOM_STATE,
)

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE.parent / "data" / "session"
FIG_DIR = OUT_DIR / "figures"


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.preprocessing import StandardScaler
    from sklearn.neighbors import NearestNeighbors
    from sklearn.decomposition import PCA

    df = load_data()
    feat_cols = feature_columns(df, "combined")
    X = df[feat_cols].values
    y = df[TARGET_COL].values

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    # --- 1. Nearest-neighbor distances ---------------------------------
    nn = NearestNeighbors(n_neighbors=2, n_jobs=1).fit(Xs)
    dist, idx = nn.kneighbors(Xs)
    nn_dist = dist[:, 1]          # distance to nearest OTHER point
    nn_idx = idx[:, 1]            # index of that nearest other point

    # Data-driven threshold: bottom 1% of nearest-neighbor distances,
    # i.e. the most extreme near-duplicate candidates, not an arbitrary
    # round number.
    threshold = float(np.percentile(nn_dist, 1))
    is_near_dup = nn_dist <= threshold
    n_near_dup = int(is_near_dup.sum())

    # Characterize the near-duplicate pairs: do they agree on Tg and
    # polymer_class (a sanity check -- real near-duplicates should largely
    # agree; if they don't, "near-duplicate in descriptor space" may not
    # mean "chemically near-identical").
    pair_tg_diff = np.abs(y[is_near_dup] - y[nn_idx[is_near_dup]])
    same_class = (
        df["meta.polymer_class"].values[is_near_dup]
        == df["meta.polymer_class"].values[nn_idx[is_near_dup]]
    )

    nn_summary = {
        "nn_distance_percentiles": {
            p: float(np.percentile(nn_dist, p)) for p in [1, 5, 10, 25, 50, 75, 90]
        },
        "near_duplicate_threshold_p1": threshold,
        "n_near_duplicate_points": n_near_dup,
        "fraction_near_duplicate": round(n_near_dup / len(df), 4),
        "near_duplicate_pairs_mean_abs_Tg_diff_K": round(float(pair_tg_diff.mean()), 2),
        "near_duplicate_pairs_median_abs_Tg_diff_K": round(float(np.median(pair_tg_diff)), 2),
        "near_duplicate_pairs_same_polymer_class_fraction": round(float(same_class.mean()), 3),
    }
    print("Nearest-neighbor summary:", json.dumps(nn_summary, indent=2), flush=True)

    # --- 2. PCA + UMAP visualization ------------------------------------
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    Xp = pca.fit_transform(Xs)

    try:
        import umap
        reducer = umap.UMAP(n_components=2, random_state=RANDOM_STATE, n_jobs=1)
        Xu = reducer.fit_transform(Xs)
        have_umap = True
    except Exception as e:  # noqa: BLE001
        print(f"UMAP failed, skipping: {e}", flush=True)
        Xu = None
        have_umap = False

    fig, axes = plt.subplots(1, 2 if have_umap else 1, figsize=(14, 6))
    axes = np.atleast_1d(axes)
    sc0 = axes[0].scatter(Xp[:, 0], Xp[:, 1], c=y, cmap="viridis", s=4, alpha=0.5)
    axes[0].scatter(Xp[is_near_dup, 0], Xp[is_near_dup, 1], c="red", s=10, label="near-duplicate (p1)")
    axes[0].set_title("PCA (combined features), colored by Tg (K)")
    axes[0].legend()
    plt.colorbar(sc0, ax=axes[0], label="Tg (K)")
    if have_umap:
        sc1 = axes[1].scatter(Xu[:, 0], Xu[:, 1], c=y, cmap="viridis", s=4, alpha=0.5)
        axes[1].scatter(Xu[is_near_dup, 0], Xu[is_near_dup, 1], c="red", s=10, label="near-duplicate (p1)")
        axes[1].set_title("UMAP (combined features), colored by Tg (K)")
        axes[1].legend()
        plt.colorbar(sc1, ax=axes[1], label="Tg (K)")
    plt.tight_layout()
    fig_path = FIG_DIR / "latent_space_tg.png"
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"Wrote {fig_path}", flush=True)

    # Second figure: colored by reliability class (gold/yellow/red/black)
    # restricted to points that HAVE a reliability label (the 279-polymer
    # multi-source subset is a small fraction; black = single-source).
    fig2, ax = plt.subplots(figsize=(7, 6))
    rel = df["meta.reliability"].values
    colors = {"gold": "mediumblue", "yellow": "goldenrod", "red": "red", "black": "lightgray"}
    for cls, c in colors.items():
        m = rel == cls
        if m.sum() == 0:
            continue
        ax.scatter(Xp[m, 0], Xp[m, 1], c=c, s=6 if cls != "black" else 2,
                   alpha=0.8 if cls != "black" else 0.2, label=f"{cls} (n={m.sum()})")
    ax.set_title("PCA (combined features), colored by reliability class")
    ax.legend()
    plt.tight_layout()
    fig2_path = FIG_DIR / "latent_space_reliability.png"
    plt.savefig(fig2_path, dpi=150)
    plt.close(fig2)
    print(f"Wrote {fig2_path}", flush=True)

    # --- 3. Does near-duplicate leakage inflate the random-split number? --
    registry = get_model_registry()
    model_name = "LightGBM"  # best-ranked model from script 03
    folds = random_kfold_indices(len(df), k=5)
    all_idx = np.arange(len(df))

    with_dup_metrics, without_dup_metrics = [], []
    for fold_i, test_idx in enumerate(folds):
        train_idx = np.setdiff1d(all_idx, test_idx)
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]

        model = registry[model_name]()
        model.fit(X_train, y_train)
        pred = model.predict(X_test)

        m_with = compute_all_metrics(y_test, pred, y_train_for_mase=y_train)
        with_dup_metrics.append(m_with)

        # Exclude test points whose nearest neighbor (globally) is in the
        # TRAINING set for this fold and within the near-duplicate threshold
        # -- i.e. a near-twin leaked into training.
        nn_in_train = np.isin(nn_idx[test_idx], train_idx)
        leaky = is_near_dup[test_idx] & nn_in_train
        keep = ~leaky
        if keep.sum() > 0:
            m_without = compute_all_metrics(y_test[keep], pred[keep], y_train_for_mase=y_train)
        else:
            m_without = None
        without_dup_metrics.append({
            "n_excluded_as_leaky": int(leaky.sum()),
            "n_kept": int(keep.sum()),
            **({} if m_without is None else m_without),
        })
        print(f"fold{fold_i}: with-dup MAE={m_with['MAE']:.2f} R2={m_with['R2']:.3f} | "
              f"excluded {leaky.sum()}/{len(test_idx)} as near-dup-leaky, "
              f"without-dup MAE={without_dup_metrics[-1].get('MAE', float('nan')):.2f} "
              f"R2={without_dup_metrics[-1].get('R2', float('nan')):.3f}", flush=True)

    leakage_test = {
        "model_used": model_name,
        "with_duplicates_mean_MAE": round(float(np.mean([m["MAE"] for m in with_dup_metrics])), 3),
        "with_duplicates_mean_R2": round(float(np.mean([m["R2"] for m in with_dup_metrics])), 3),
        "without_leaky_near_duplicates_mean_MAE": round(
            float(np.mean([m["MAE"] for m in without_dup_metrics if "MAE" in m])), 3
        ),
        "without_leaky_near_duplicates_mean_R2": round(
            float(np.mean([m["R2"] for m in without_dup_metrics if "R2" in m])), 3
        ),
        "total_excluded_as_leaky_across_folds": int(sum(m["n_excluded_as_leaky"] for m in without_dup_metrics)),
        "fraction_of_all_test_points_excluded": round(
            sum(m["n_excluded_as_leaky"] for m in without_dup_metrics) / len(df), 4
        ),
    }

    result = {
        "nearest_neighbor_summary": nn_summary,
        "random_split_leakage_test": leakage_test,
    }
    out_path = OUT_DIR / "latent_space_duplicate_analysis.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nWrote {out_path}", flush=True)
    print(json.dumps(leakage_test, indent=2))


if __name__ == "__main__":
    main()
