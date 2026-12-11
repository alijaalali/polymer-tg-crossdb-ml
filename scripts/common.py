"""
Shared definitions for the benchmarking pipeline: model registry,
feature-level splits, CV/extrapolation splitters, and the full adopted
error-metric set (MAE, RMSE, R2, MAPE, SMAPE, MSLE, MASE, MAD, plus 11
further metrics -- see compute_all_metrics below). Every later analysis
script imports from here so model definitions and metrics stay identical
across every analysis.
"""
import numpy as np
import pandas as pd

DATA_CSV = "data/pilot/LAMALAB_CURATED_Tg.csv"
TARGET_COL = "labels.Exp_Tg(K)"
RANDOM_STATE = 42


# ----------------------------------------------------------------------
# Feature levels
# ----------------------------------------------------------------------
def load_data(csv_path=DATA_CSV):
    df = pd.read_csv(csv_path)
    return df


def feature_columns(df, level):
    """level in {'sidechain', 'backbone', 'fullpolymer', 'combined'}"""
    prefixes = {
        "sidechain": "sidechainlevel.features.",
        "backbone": "backbonelevel.features.",
        "fullpolymer": "fullpolymerlevel.features.",
    }
    if level == "combined":
        cols = [c for c in df.columns if ".features." in c]
    else:
        p = prefixes[level]
        cols = [c for c in df.columns if c.startswith(p)]
    return cols


FEATURE_LEVELS = ["sidechain", "backbone", "fullpolymer", "combined"]


# ----------------------------------------------------------------------
# Model registry (14 families, real architectural diversity)
# ----------------------------------------------------------------------
def get_model_registry():
    from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.svm import SVR
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
    from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
    from sklearn.neural_network import MLPRegressor
    import xgboost as xgb
    import lightgbm as lgb

    kernel = ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=1.0)

    registry = {
        "OLS": lambda: LinearRegression(),
        "Ridge": lambda: Ridge(alpha=1.0, random_state=RANDOM_STATE),
        "Lasso": lambda: Lasso(alpha=0.1, random_state=RANDOM_STATE, max_iter=5000),
        "ElasticNet": lambda: ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=RANDOM_STATE, max_iter=5000),
        "PLS": lambda: PLSRegression(n_components=10),
        "KNN": lambda: KNeighborsRegressor(n_neighbors=5),
        "SVR": lambda: SVR(kernel="rbf", C=10.0, gamma="scale"),
        "GPR": lambda: GaussianProcessRegressor(kernel=kernel, random_state=RANDOM_STATE, normalize_y=True),
        "RandomForest": lambda: RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=1),
        "ExtraTrees": lambda: ExtraTreesRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=1),
        "GBR": lambda: GradientBoostingRegressor(random_state=RANDOM_STATE),
        "XGBoost": lambda: xgb.XGBRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=1, verbosity=0),
        "LightGBM": lambda: lgb.LGBMRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=1, verbosity=-1),
        "MLP": lambda: MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=2000, random_state=RANDOM_STATE, early_stopping=True),
    }
    return registry


MODEL_NAMES = [
    "OLS", "Ridge", "Lasso", "ElasticNet", "PLS", "KNN", "SVR", "GPR",
    "RandomForest", "ExtraTrees", "GBR", "XGBoost", "LightGBM", "MLP",
]

# Models that are usefully fast + support .feature_importances_ or SHAP
# TreeExplainer cleanly (used by later analysis scripts to skip expensive/
# inapplicable combinations rather than silently failing).
TREE_MODELS = {"RandomForest", "ExtraTrees", "GBR", "XGBoost", "LightGBM"}
NEEDS_SCALING = {"Ridge", "Lasso", "ElasticNet", "PLS", "KNN", "SVR", "GPR", "MLP"}


# ----------------------------------------------------------------------
# Metrics: the full standing 8-metric set (MAE, RMSE, R2, MAPE, SMAPE,
# MSLE, MASE, MAD) PLUS 11 deliberately-chosen additions (not all ~30
# candidates considered -- see HANDOFF.md for the full included/excluded
# rationale): MSE, RMSLE, MaxError, MBE, WMAPE, Huber, RMSSE, RAE, NRMSE,
# NMAE, AdjR2, EVS. Each addition earns its place for THIS dataset/design
# (e.g. AdjR2 matters because feature levels have different dimensionality;
# MBE matters because the source-cross-test trains on very different-sized
# complements; NRMSE/NMAE matter for comparing across source groups with
# different Tg ranges). Explicitly excluded as redundant-for-this-data:
# SSE/RSS/SAE (sum-forms, no new diagnostic info), Log-Cosh (same purpose
# as Huber), Quantile/Pinball loss (needs quantile-regression models, not
# in our registry), MAAPE (solves a near-zero-y instability that cannot
# occur -- Tg is always >130 K), RSE/RRSE/CV(RMSE) (algebraic transforms of
# R2/NRMSE, no new information), TSS/ESS (intermediate decomposition terms,
# not standalone diagnostics), MPE (marginal over MBE+MAPE already covering
# direction and magnitude separately).
# ----------------------------------------------------------------------
def compute_all_metrics(y_true, y_pred, y_train_for_mase=None, n_features=None):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    resid = y_true - y_pred
    n = len(y_true)
    eps = 1e-8

    mae = np.mean(np.abs(resid))
    mse = np.mean(resid ** 2)
    rmse = np.sqrt(mse)
    ss_res = np.sum(resid ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    # Adjusted R2: penalizes dimensionality, meaningful here because the
    # 4 feature levels (sidechain/backbone/fullpolymer/combined) have very
    # different p (number of features) -- plain R2 is not a fair comparison
    # across them on its own.
    if n_features is not None and n - n_features - 1 > 0:
        adj_r2 = 1 - (1 - r2) * (n - 1) / (n - n_features - 1)
    else:
        adj_r2 = float("nan")

    # MAPE / SMAPE (Tg in Kelvin, always positive, so no divide-by-zero risk
    # in practice, but guard anyway)
    mape = np.mean(np.abs(resid) / np.maximum(np.abs(y_true), eps)) * 100
    smape = np.mean(2 * np.abs(resid) / np.maximum(np.abs(y_true) + np.abs(y_pred), eps)) * 100
    wmape = np.sum(np.abs(resid)) / np.maximum(np.sum(np.abs(y_true)), eps) * 100

    # MSLE / RMSLE require non-negative values; Tg in Kelvin is always positive
    msle = np.mean((np.log1p(np.maximum(y_true, 0)) - np.log1p(np.maximum(y_pred, 0))) ** 2)
    rmsle = np.sqrt(msle)

    # MASE / RMSSE: scale by a naive "always predict the training-set mean"
    # baseline. This dataset has no temporal/ordinal structure (polymers are
    # i.i.d. rows, not a time series), so the conventional MASE naive
    # baseline (lag-1 forecast on a true sequence) does not apply here; an
    # earlier version of this function sorted the training target by VALUE
    # and took consecutive differences as the "naive" baseline, which is
    # wrong for i.i.d. data (sorted-adjacent values are nearly identical by
    # construction, making the naive error spuriously tiny and MASE/RMSSE
    # spuriously huge, e.g. MASE~244 instead of the expected O(1) range) --
    # caught during manuscript SI-table assembly and fixed here; the
    # training-mean baseline is the one correct for plain i.i.d. regression.
    if y_train_for_mase is not None and len(y_train_for_mase) > 1:
        yt = np.asarray(y_train_for_mase, dtype=float)
        naive_mae = np.mean(np.abs(yt - np.mean(yt)))
        naive_rmse = np.sqrt(np.mean((yt - np.mean(yt)) ** 2))
    else:
        naive_mae = np.mean(np.abs(y_true - np.mean(y_true)))
        naive_rmse = np.sqrt(np.mean((y_true - np.mean(y_true)) ** 2))
    mase = mae / naive_mae if naive_mae > 0 else float("nan")
    rmsse = rmse / naive_rmse if naive_rmse > 0 else float("nan")

    mad = np.median(np.abs(resid))  # program's standing "MAD" = median absolute error (MedAE)
    max_error = np.max(np.abs(resid))
    mbe = np.mean(resid)  # signed: positive = model under-predicts on average

    # Huber loss (delta=1.0 K is too tight for Tg's ~100K scale; use the
    # robust-statistics convention of delta = 1.345 * MAD as a data-driven
    # choice rather than an arbitrary constant)
    delta = max(1.345 * mad, eps)
    abs_resid = np.abs(resid)
    huber = np.mean(np.where(
        abs_resid <= delta,
        0.5 * resid ** 2,
        delta * (abs_resid - 0.5 * delta),
    ))

    rae = np.sum(np.abs(resid)) / np.maximum(np.sum(np.abs(y_true - np.mean(y_true))), eps)
    y_range = np.max(y_true) - np.min(y_true)
    nrmse = rmse / y_range if y_range > 0 else float("nan")
    nmae = mae / y_range if y_range > 0 else float("nan")

    evs = 1 - np.var(resid) / np.var(y_true) if np.var(y_true) > 0 else float("nan")

    return {
        "MAE": mae, "RMSE": rmse, "R2": r2, "MAPE": mape, "SMAPE": smape,
        "MSLE": msle, "MASE": mase, "MAD": mad, "n": n,
        "MSE": mse, "RMSLE": rmsle, "MaxError": max_error, "MBE": mbe,
        "WMAPE": wmape, "Huber": huber, "RMSSE": rmsse, "RAE": rae,
        "NRMSE": nrmse, "NMAE": nmae, "AdjR2": adj_r2, "EVS": evs,
    }


# ----------------------------------------------------------------------
# Splitters
# ----------------------------------------------------------------------
def random_kfold_indices(n, k=5, seed=RANDOM_STATE):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(n)
    folds = np.array_split(idx, k)
    return folds


def quantile_extrapolation_folds(y, n_bins=5):
    """PolyMetriX-style Tg-quantile split: bin by Tg value, leave-one-bin-out."""
    ranks = pd.Series(y).rank(method="first")
    bins = pd.qcut(ranks, n_bins, labels=False)
    folds = [np.where(bins.values == b)[0] for b in range(n_bins)]
    return folds


def kmeans_cluster_folds(X, n_clusters=5, seed=RANDOM_STATE):
    """LOCOCV-style structural clustering (KMeans on features), leave-one-
    cluster-out. Approximates PolyMetriX's mofdscribe LOCOCV without that
    dependency."""
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    Xs = StandardScaler().fit_transform(X)
    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    labels = km.fit_predict(Xs)
    folds = [np.where(labels == c)[0] for c in range(n_clusters)]
    return folds


SOURCE_TAGS = ["GREA", "Qiu", "Xie", "Schrodinger", "Nguyen", "Uchicago"]


def source_folds(df):
    """Real post-merge source tags (6, per meta.source) -- used for an
    independent, reproducible (not hand-transcribed) cross-source test on
    OUR OWN code, complementing (not replacing) the scripts 01-02 reanalysis
    of PolyMetriX's own published pre-merge numbers."""
    folds = {}
    for tag in SOURCE_TAGS:
        folds[tag] = np.where(df["meta.source"].values == tag)[0]
    return folds


# ----------------------------------------------------------------------
# Short, human-readable feature labels for figures (the raw column names,
# e.g. "fullpolymerlevel.features.num_rings_sum_fullpolymerfeaturizer",
# are PolyMetriX's internal naming and too long/cluttered for a figure
# axis -- this maps them to short, readable labels for plotting only; the
# raw names are still used everywhere else (data, tables).
# ----------------------------------------------------------------------
_LEVEL_TAGS = {
    "sidechainlevel": "side chain",
    "backbonelevel": "backbone",
    "fullpolymerlevel": "full polymer",
}
_SPECIAL_NAMES = {
    "numsidechainfeaturizer": "side-chain count",
    "numbackbonefeaturizer": "backbone atom count",
    "num_diverse_sidechains": "distinct side-chain count",
}


def short_feature_label(col):
    import re
    parts = col.split(".features.")
    level = _LEVEL_TAGS.get(parts[0], parts[0]) if len(parts) == 2 else None
    rest = parts[1] if len(parts) == 2 else col

    if rest in _SPECIAL_NAMES:
        base = _SPECIAL_NAMES[rest]
    else:
        # Strip the featurizer-class token wherever it appears, and the
        # "num_" prefix, but KEEP any sum/mean/max/min aggregation suffix
        # (several distinct features differ only in this suffix, e.g. the
        # sum vs. mean vs. max atom count per side chain -- dropping it
        # would silently collapse different features onto one label).
        base = re.sub(r"(sidechainfeaturizer|backbonefeaturizer|fullpolymerfeaturizer)_?", "", rest)
        base = re.sub(r"^num_", "", base)
        base = base.strip("_").replace("_", " ")
        base = base[0].upper() + base[1:] if base else base

    return f"{base} ({level})" if level else base
