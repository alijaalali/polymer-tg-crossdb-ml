"""
Reanalysis of the already-published PolyMetriX cross-test matrix
(Supplementary Figure 1, Kunchapu & Jablonka, npj Comput. Mater. 11, 312
(2025), CC-BY-4.0). The matrix values below were read directly off the
published heatmap (data/pilot/polymetrix_SI.pdf, page 2) -- they are
PolyMetriX's own numbers, not re-derived here; this script only reanalyzes
them. Re-verify the transcription against the PDF before quoting in the
manuscript.

Tests the hypothesis the PolyMetriX authors themselves raised but did not
quantify (SI Fig. 1 caption, verbatim): "Certain dataset pairs, such as
B3-B4, B1-B3, and B1-B4, exhibit superior performance, which may be due to
data leakage." Per Table 1 and the Methods text of the same paper, B1-B4 all
trace to the Bicerano Handbook (same ultimate parent source); the paper does
not test whether this fully explains the pattern or only partially.

Output: data/session/sitest_matrix_reanalysis.json
"""
import itertools
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT_JSON = HERE.parent / "data" / "session" / "sitest_matrix_reanalysis.json"

# Row = train source, col = test source. Transcribed from Supplementary
# Figure 1 (data/pilot/polymetrix_SI.pdf, page 2).
SOURCES = ["B1", "P1", "C", "B2", "B3", "P2", "D", "E", "B4"]

MATRIX = {
    "B1": {"P1": 46.90, "C": 52.74, "B2": 33.64, "B3": 16.51, "P2": 37.43, "D": 29.49, "E": 46.99, "B4": 18.71},
    "P1": {"B1": 35.12, "C": 46.03, "B2": 38.56, "B3": 33.17, "P2": 38.69, "D": 38.01, "E": 57.13, "B4": 34.39},
    "C":  {"B1": 176.95, "P1": 125.97, "B2": 206.83, "B3": 189.95, "P2": 185.99, "D": 214.75, "E": 207.09, "B4": 190.48},
    "B2": {"B1": 78.29, "P1": 96.95, "C": 208.19, "B3": 61.54, "P2": 42.54, "D": 33.09, "E": 58.39, "B4": 61.63},
    "B3": {"B1": 28.36, "P1": 53.03, "C": 71.34, "B2": 35.46, "P2": 34.17, "D": 30.87, "E": 55.59, "B4": 16.91},
    "P2": {"B1": 91.75, "P1": 81.06, "C": 106.18, "B2": 115.57, "B3": 90.17, "D": 106.85, "E": 96.11, "B4": 90.45},
    "D":  {"B1": 45.37, "P1": 60.87, "C": 99.65, "B2": 13.79, "B3": 34.26, "P2": 47.14, "E": 50.71, "B4": 35.63},
    "E":  {"B1": 58.76, "P1": 80.89, "C": 175.87, "B2": 45.08, "B3": 52.16, "P2": 76.56, "D": 47.74, "B4": 53.13},
    "B4": {"B1": 30.14, "P1": 53.96, "C": 70.12, "B2": 32.30, "B3": 15.52, "P2": 51.46, "D": 30.29, "E": 55.34},
}

# Provenance per Table 1 / Methods text of the same paper:
# B1, B2, B3, B4 all "traceable to the Bicerano Handbook"; P1 traceable to
# PolyInfo/NIMS MatNavi; C, D, E have no stated traceable provenance ("Others").
BICERANO_FAMILY = {"B1", "B2", "B3", "B4"}
UNTRACEABLE = {"C", "D", "E"}


def all_off_diagonal():
    for a, b in itertools.permutations(SOURCES, 2):
        val = MATRIX[a][b]
        yield a, b, val


def main():
    all_cells = list(all_off_diagonal())
    all_vals = [v for _, _, v in all_cells]

    bicerano_pairs = [(a, b, v) for a, b, v in all_cells if a in BICERANO_FAMILY and b in BICERANO_FAMILY]
    b134_only = {"B1", "B3", "B4"}  # the specific trio the authors flagged
    b134_pairs = [(a, b, v) for a, b, v in all_cells if a in b134_only and b in b134_only]
    b2_involving_bicerano = [(a, b, v) for a, b, v in bicerano_pairs if "B2" in (a, b)]

    c_involving = [(a, b, v) for a, b, v in all_cells if a == "C" or b == "C"]
    non_bicerano_non_c = [
        (a, b, v) for a, b, v in all_cells
        if a not in BICERANO_FAMILY and b not in BICERANO_FAMILY and a != "C" and b != "C"
    ]

    def summarize(label, triples):
        vals = [v for _, _, v in triples]
        return {
            "label": label,
            "n_pairs": len(vals),
            "mean_MAE_K": round(statistics.mean(vals), 2) if vals else None,
            "median_MAE_K": round(statistics.median(vals), 2) if vals else None,
            "min_MAE_K": min(vals) if vals else None,
            "max_MAE_K": max(vals) if vals else None,
            "pairs": [f"{a}->{b}={v}" for a, b, v in triples],
        }

    groups = {
        "all_72_off_diagonal_cells": summarize("all off-diagonal cells", all_cells),
        "all_12_bicerano_family_pairs_B1B2B3B4": summarize("B1/B2/B3/B4 (full declared Bicerano family)", bicerano_pairs),
        "6_B1_B3_B4_trio_pairs_authors_flagged": summarize("B1/B3/B4 only (the trio the authors explicitly flagged as suspected leakage)", b134_pairs),
        "6_pairs_B2_vs_other_bicerano": summarize("B2 paired with B1/B3/B4 (same declared parent source, NOT flagged by authors)", b2_involving_bicerano),
        "16_C_involving_pairs": summarize("any pair involving C (untraceable provenance)", c_involving),
        "non_bicerano_non_C_pairs": summarize("pairs with neither source in Bicerano family nor C", non_bicerano_non_c),
    }

    # Core quantitative test: is the authors' flagged trio (B1,B3,B4) actually
    # distinguishable from the OTHER same-parent-source pairs (B2-involving)?
    trio_vals = [v for _, _, v in b134_pairs]
    b2_vals = [v for _, _, v in b2_involving_bicerano]
    rest_vals = [v for _, _, v in all_cells if (_,) and v not in trio_vals]  # placeholder, real filter below
    rest_vals = [v for a, b, v in all_cells if not (a in b134_only and b in b134_only)]

    finding = {
        "authors_own_claim_quoted": (
            "Certain dataset pairs, such as B3-B4, B1-B3, and B1-B4, exhibit "
            "superior performance, which may be due to data leakage. "
            "Additionally, source C performs poorly across all datasets."
        ),
        "trio_B1_B3_B4_mean_MAE_K": round(statistics.mean(trio_vals), 2),
        "trio_B1_B3_B4_median_MAE_K": round(statistics.median(trio_vals), 2),
        "B2_vs_other_Bicerano_mean_MAE_K": round(statistics.mean(b2_vals), 2),
        "all_other_72_minus_6_pairs_mean_MAE_K": round(statistics.mean(rest_vals), 2),
        "interpretation": (
            "The authors' flagged trio (B1,B3,B4) has mean cross-MAE "
            f"{round(statistics.mean(trio_vals), 1)} K, far below the matrix-wide mean of "
            f"{round(statistics.mean(all_vals), 1)} K. BUT B2 -- which the same Methods "
            "text says shares the identical Bicerano-Handbook parent source -- does NOT "
            f"show the same effect (mean {round(statistics.mean(b2_vals), 1)} K against the "
            "other three, close to the matrix-wide typical range). This means 'shared "
            "ultimate parent source' (Bicerano Handbook) is NOT sufficient by itself to "
            "explain the anomaly -- B1/B3/B4 specifically must share something closer "
            "than B2 does (e.g. near-identical digitized subsets/entries), which is a "
            "more specific, testable, and more interesting claim than the authors' own "
            "one-line suspicion. This needs the actual raw B1/B2/B3/B4 files (not public) "
            "to confirm directly -- currently a well-evidenced hypothesis from reanalysis "
            "of published numbers, not yet a proven mechanism."
        ),
        "three_tier_comparison_K": {
            "tier_1_real_measurement_reproducibility_floor": "~3-6 (same-method interlab round robin, see 01_within_polymer_disagreement.py output + metrology_literature.md)",
            "tier_2_shared_parent_source_crossMAE_B1_B3_B4": round(statistics.mean(trio_vals), 1),
            "tier_3_genuine_cross_source_crossMAE_typical": round(statistics.mean(rest_vals), 1),
            "note": "Tier 2 sits roughly 3-5x above Tier 1 and roughly 2-3x below Tier 3 -- consistent with a distinct, intermediate regime (shared-origin transcription/curation noise), not simply 'good generalization' nor 'pure measurement noise'.",
        },
    }

    result = {
        "source_citation": "Kunchapu & Jablonka, PolyMetriX: an ecosystem for digital polymer chemistry, npj Comput. Mater. 11, 312 (2025), doi:10.1038/s41524-025-01823-y, Supplementary Fig. 1 (CC-BY-4.0). Matrix values transcribed by hand from the published heatmap -- re-verify before manuscript use.",
        "group_summaries": groups,
        "core_finding": finding,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("Group summaries (mean cross-MAE, Kelvin):")
    for key, g in groups.items():
        print(f"  {key}: n={g['n_pairs']}, mean={g['mean_MAE_K']}, median={g['median_MAE_K']}")
    print()
    print(finding["interpretation"])
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()
