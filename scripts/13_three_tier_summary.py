"""
Compact side-by-side summary of three magnitude tiers established
separately by earlier scripts in this pipeline: the real, externally
anchored measurement/curation-noise floor (01_within_polymer_disagreement.py),
the shared-provenance duplication tier identified by reanalyzing a
published cross-test matrix (02_sitest_matrix_reanalysis.py), and the
genuine cross-database/chemical distribution-shift tier (03_train_all_models.py,
source-held-out design). These three numbers are each already computed
elsewhere in the pipeline; this script only renders them on one shared
temperature scale so they can be compared directly at a glance.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Numbers as established by the scripts named above (K):
#  - measurement/curation noise floor: roughly 3-6 K
#  - shared-provenance duplication tier: 21.0 K point estimate
#  - genuine cross-source distribution-shift tier: 65-215 K
TIERS = [
    {
        "label": "Measurement noise",
        "cause": "DSC/curation reproducibility",
        "low": 3.0, "high": 6.0, "point": None,
        "color": "#2f855a",
    },
    {
        "label": "Shared data reuse",
        "cause": "shared-provenance duplication",
        "low": None, "high": None, "point": 21.0,
        "color": "#b7791f",
    },
    {
        "label": "Real chemical shift",
        "cause": "genuine cross-database distribution shift",
        "low": 65.0, "high": 215.0, "point": None,
        "color": "#c53030",
    },
]

fig, ax = plt.subplots(figsize=(7.2, 3.6))

y_positions = [2, 1, 0]
bar_height = 0.5

for y, tier in zip(y_positions, TIERS):
    color = tier["color"]
    if tier["point"] is not None:
        # Point estimate: draw as a narrow marker bar rather than a range.
        p = tier["point"]
        half = 1.5
        ax.barh(y, 2 * half, left=p - half, height=bar_height,
                color=color, edgecolor="black", linewidth=1.0, zorder=3)
        value_text = f"{p:.1f} K (point estimate)"
        label_x = p + half + 3
    else:
        low, high = tier["low"], tier["high"]
        ax.barh(y, high - low, left=low, height=bar_height,
                color=color, edgecolor="black", linewidth=1.0, zorder=3)
        value_text = f"{low:.0f}–{high:.0f} K"
        label_x = high + 3

    ax.text(label_x, y, value_text, va="center", ha="left",
            fontsize=10.5, fontweight="bold", color="#1a202c")

ax.set_yticks(y_positions)
ax.set_yticklabels(
    [f"{t['label']}\n({t['cause']})" for t in TIERS],
    fontsize=10.5,
)
ax.set_xlabel("Magnitude (K, mean absolute error)", fontsize=11)
ax.set_xscale("log")
ax.set_xlim(1.5, 500)
ax.set_xticks([2, 5, 10, 20, 50, 100, 200, 500])
ax.set_xticklabels(["2", "5", "10", "20", "50", "100", "200", "500"], fontsize=9.5)
ax.tick_params(axis="y", labelsize=10.5)
ax.set_ylim(-0.6, 2.6)
ax.grid(axis="x", which="both", linestyle=":", linewidth=0.6, color="#a0aec0", zorder=0)
ax.set_axisbelow(True)
for spine in ("top", "right"):
    ax.spines[spine].set_visible(False)

fig.tight_layout()
fig.savefig("figures/F17_three_tier_summary.png", dpi=300, bbox_inches="tight")
print("wrote figures/F17_three_tier_summary.png")
