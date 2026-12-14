import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(16.0, 15.0))
ax.set_xlim(-0.4, 16.0)
ax.set_ylim(-0.4, 15.8)
ax.axis("off")

BLUE = "#2b6cb0"
DARKBLUE = "#2c5282"
GRAY = "#4a5568"
GRAY2 = "#718096"
GREEN = "#2f855a"
RED = "#c53030"
GOLD = "#b7791f"
ARROW_COLOR = "#1a202c"


def box(xy, w, h, text, fc, ec="black", fontsize=16, fontweight="bold",
        textcolor="white", lw=2.2, boxstyle="round,pad=0.25,rounding_size=0.18"):
    x, y = xy
    p = FancyBboxPatch((x, y), w, h, boxstyle=boxstyle, linewidth=lw,
                        edgecolor=ec, facecolor=fc, zorder=3)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, fontweight=fontweight, color=textcolor, zorder=4,
            linespacing=1.5)
    return (x, y, w, h, x + w / 2, y + h / 2)


def arrow(p0, p1, color=ARROW_COLOR, lw=3.2, connectionstyle="arc3,rad=0.0"):
    a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=26,
                         linewidth=lw, color=color, zorder=5,
                         connectionstyle=connectionstyle,
                         shrinkA=2, shrinkB=2)
    ax.add_patch(a)


# ---- Row 1: dataset ----
y1 = 13.9
h1 = 1.5
_, _, w1, hh1, cx1, cy1 = box((2.6, y1), 10.8, h1,
    "CuratedGlassTempDataset (PolyMetriX):\n7,367 polymers, 100 structural descriptors",
    BLUE, fontsize=16.5)

# ---- Row 2: two parallel tracks ----
y2 = 11.55
h2b = 1.6
W2, G2 = 7.15, 1.1
_, _, w2, h2, cx2, cy2 = box((0.3, y2), W2, h2b,
    "Reanalysis of PolyMetriX's own\npublished pre-merge cross-test matrix\n(9 source datasets)",
    GRAY2, fontsize=14.5)
_, _, w3, h3, cx3, cy3 = box((0.3 + W2 + G2, y2), W2, h2b,
    "14-model benchmark, 4 validation\ndesigns (random, cluster,\nproperty-extrapolation, literature-source)",
    GRAY2, fontsize=14.5)

arrow((cx1 - 1.5, cy1 - h1 / 2), (cx2, cy2 + h2b / 2), connectionstyle="arc3,rad=0.12")
arrow((cx1 + 1.5, cy1 - h1 / 2), (cx3, cy3 + h2b / 2), connectionstyle="arc3,rad=-0.12")

# ---- Row 3: results of each track ----
y3 = 9.2
h3b = 1.65
_, _, w4, h4, cx4, cy4 = box((0.3, y3), W2, h3b,
    "3 of 4 'shared Bicerano parent'\nsources show the anomaly;\nthe 4th does not (21~K tier)",
    GREEN, fontsize=14.5)
_, _, w5, h5, cx5, cy5 = box((0.3 + W2 + G2, y3), W2, h3b,
    "In-distribution R²=0.73–0.84 drops\nhard under literature-source and\nproperty-extrapolation designs",
    RED, fontsize=14.5)

arrow((cx2, cy2 - h2b / 2), (cx4, cy4 + h3b / 2))
arrow((cx3, cy3 - h2b / 2), (cx5, cy5 + h3b / 2))

# ---- Converge to three-tier decomposition ----
y4 = 6.85
h4b = 1.55
_, _, w6, h6, cx6, cy6 = box((2.2, y4), 11.6, h4b,
    "Three quantitatively distinct tiers: measurement noise (3–6~K)\n≪ shared-provenance duplication (21~K) ≪ genuine cross-source shift (65–215~K)",
    GOLD, fontsize=14.5)

arrow((cx4, cy4 - h3b / 2), (cx6 - 2.2, cy6 + h4b / 2), connectionstyle="arc3,rad=0.1")
arrow((cx5, cy5 - h3b / 2), (cx6 + 2.2, cy6 + h4b / 2), connectionstyle="arc3,rad=-0.1")

# ---- Row 5: mechanism checks ----
y5 = 4.55
h5b = 1.45
_, _, w7, h7, cx7, cy7 = box((2.2, y5), 11.6, h5b,
    "Epistemic uncertainty is blind to property-value extrapolation;\nnoise injection rules out label noise as the cause of the 65–215~K tier",
    GRAY, fontsize=14.5)

arrow((cx6, cy6 - h4b / 2), (cx7, cy7 + h5b / 2))

# ---- Bottom row: three corroborating-robustness-check boxes ----
y6 = 0.3
h6b = 1.9
W3, G3 = 4.5, 0.9
_, _, w8, h8, cx8, cy8 = box((0.3, y6), W3, h6b,
    "Learning curves confirm\nthis is not a\ndata-scarcity problem",
    DARKBLUE, fontsize=14)
_, _, w9, h9, cx9, cy9 = box((0.3 + W3 + G3, y6), W3, h6b,
    "Feature richness helps\nrandom splits but hurts\ngenuine cross-source extrapolation",
    DARKBLUE, fontsize=14)
_, _, w10, h10, cx10, cy10 = box((0.3 + 2 * (W3 + G3), y6), W3, h6b,
    "Removing influential training\npoints does not narrow\nthe cross-source gap",
    DARKBLUE, fontsize=14)

arrow((cx7 - 2.8, cy7 - h5b / 2), (cx8, cy8 + h6b / 2), connectionstyle="arc3,rad=0.15")
arrow((cx7, cy7 - h5b / 2), (cx9, cy9 + h6b / 2))
arrow((cx7 + 2.8, cy7 - h5b / 2), (cx10, cy10 + h6b / 2), connectionstyle="arc3,rad=-0.15")

fig.tight_layout()
fig.savefig("figures/schematic_overview.png", dpi=220, bbox_inches="tight")
print("wrote figures/schematic_overview.png")
