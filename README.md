# Decomposing Generalization Failure in Cross-Database Machine-Learning Prediction of Polymer Glass Transition Temperature

Code and data for the manuscript (Ali Jalali, Amir H. Mohammadi), submitted
to *Digital Discovery* (RSC).

## What this is

We reanalyze a published, openly available polymer glass-transition-temperature
($T_g$) benchmark's own cross-dataset test matrix and show that its lowest
cross-test errors trace to three of four sources sharing one parent
compilation, a pattern the benchmark's own authors noted but never measured.
We then benchmark fourteen model families across four validation designs
(random, structural-cluster, property-value-extrapolation, and
literature-source) with a sixteen-part analysis suite (sensitivity,
feature-level ablation, SHAP/partial-dependence attribution, Gaussian-process
aleatoric/epistemic decomposition, latent-space duplicate detection, learning
curves, calibrated synthetic-noise robustness, source-group bias analysis,
polymer-class subgroup analysis, bias-variance decomposition, hyperparameter
sensitivity, and Pareto/scaling analysis), anchoring every finding against
real interlaboratory measurement-reproducibility literature.

## Data

`data/LAMALAB_CURATED_Tg.csv` -- the curated, CC-BY-licensed $T_g$ dataset
(7,367 polymers, 9 literature sources merged under the `meta.source` column)
built on PolyMetriX featurization (side-chain, backbone, and full-polymer
descriptor levels). No proprietary or restricted data is used.

## Pipeline (run in this numbered order)

| Script | What it does |
|---|---|
| `01_within_polymer_disagreement.py` | Within-polymer $T_g$ disagreement across independently reported measurements (multi-source rows); anchors the measurement/curation-noise floor against external metrology literature. |
| `02_sitest_matrix_reanalysis.py` | Reanalysis of the benchmark's own published cross-test matrix by source-provenance group (shared-parent vs. independent sources). |
| `03_train_all_models.py` | Core benchmarking run: 14 model families x 4 feature levels x 4 validation designs (random, Tg-quantile extrapolation, KMeans-cluster, source cross-test). Submit via `03_train_all_models.pbs`; every later script reuses its predictions instead of refitting. |
| `04_uq_aleatoric_epistemic.py` | Gaussian-process aleatoric/epistemic uncertainty decomposition and calibration, per validation design. Submit via `04_uq_aleatoric_epistemic.pbs`. |
| `05_latent_space_duplicate_detection.py` | Latent-space nearest-neighbor duplicate detection and a leakage-exclusion robustness check. |
| `06_expanded_metrics_recompute.py` | Recomputes the full standing metric set (MAE, RMSE, R-squared, MAPE, SMAPE, MSLE, MASE, MAD) for every model/split/feature-level combination. |
| `07_subgroup_failure_pareto_compute.py` | Polymer-class and curator-reliability-class subgroup error analysis; Pareto/scaling-frontier computation. |
| `08_phase3_batch.py` | Sensitivity, SHAP, learning curves, calibrated noise-injection robustness (all four validation designs), bias-variance decomposition, and hyperparameter sensitivity sweep. Submit via `08_phase3_batch.pbs`. |
| `09_consolidate_figures_tables.py` | Consolidates scripts 01-08 into the manuscript's draft tables and figures. |
| `10_additional_figures.py` | Additional figures surfacing results that were computed earlier but not yet visualized. |

`common.py` holds shared utilities: feature-column selection by level, the
model registry (all 14 families), the full metric set, and the four
validation-design splitters (random, Tg-quantile, KMeans-cluster, source).

## Environment

Python 3.11, with `pandas`, `numpy`, `scikit-learn`, `lightgbm`, `xgboost`,
`shap`, `matplotlib`. No commercial software is used.

## Compute

`03_train_all_models.py`, `04_uq_aleatoric_epistemic.py`, and
`08_phase3_batch.py` are the three real-compute steps; the matching `.pbs`
files show the job configuration used (PBS, 1 node, 4-8 CPUs). All other
scripts run in well under a minute.
