"""
Analyze the 279 PolyMetriX-curated polymers that have >1 independently
reported Tg value (meta.tg_values), compare the empirical within-polymer
disagreement to literature interlaboratory reproducibility limits.

Input: data/pilot/LAMALAB_CURATED_Tg.csv (Zenodo record 15210035,
Kunchapu & Jablonka, npj Comput. Mater. 11, 312 (2025), CC-BY-4.0).
Output: data/session/within_polymer_disagreement.json
"""
import ast
import csv
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_CSV = HERE.parent / "data" / "pilot" / "LAMALAB_CURATED_Tg.csv"
OUT_JSON = HERE.parent / "data" / "session" / "within_polymer_disagreement.json"


def load_rows():
    with open(DATA_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)


def parse_float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def main():
    rows = load_rows()
    total = len(rows)

    multi = []
    for row in rows:
        n = parse_float(row.get("meta.num_of_points", ""))
        std = parse_float(row.get("meta.std", ""))
        if n is None or n <= 1:
            continue
        try:
            values = ast.literal_eval(row.get("meta.tg_values", "[]"))
        except (ValueError, SyntaxError):
            values = None
        multi.append(
            {
                "polymer": row.get("meta.polymer", ""),
                "psmiles": row.get("PSMILES", ""),
                "n_points": int(n),
                "std": std,
                "range": parse_float(row.get("meta.tg_range", "")),
                "values": values,
                "reliability": row.get("meta.reliability", ""),
                "polymer_class": row.get("meta.polymer_class", ""),
                "median_tg": parse_float(row.get("labels.Exp_Tg(K)", "")),
            }
        )

    stds = [r["std"] for r in multi if r["std"] is not None]
    stds_sorted = sorted(stds)

    def pct(p):
        if not stds_sorted:
            return None
        idx = min(len(stds_sorted) - 1, int(p * len(stds_sorted)))
        return stds_sorted[idx]

    by_reliability = {}
    for rel in sorted(set(r["reliability"] for r in multi)):
        group = [r["std"] for r in multi if r["reliability"] == rel and r["std"] is not None]
        if not group:
            continue
        by_reliability[rel] = {
            "n": len(group),
            "median_std_K": round(statistics.median(group), 3),
            "mean_std_K": round(statistics.mean(group), 3),
        }

    by_npoints = {}
    for npts in sorted(set(r["n_points"] for r in multi)):
        group = [r["std"] for r in multi if r["n_points"] == npts and r["std"] is not None]
        if not group:
            continue
        by_npoints[npts] = {
            "n": len(group),
            "median_std_K": round(statistics.median(group), 3),
        }

    # Flag the worst-disagreement cases for manual inspection (Phase 3 candidate list)
    worst = sorted(
        [r for r in multi if r["std"] is not None],
        key=lambda r: -r["std"],
    )[:15]

    result = {
        "total_rows_in_curated_dataset": total,
        "n_polymers_with_multiple_reported_values": len(multi),
        "within_polymer_std_K": {
            "n": len(stds),
            "median": round(statistics.median(stds), 3) if stds else None,
            "mean": round(statistics.mean(stds), 3) if stds else None,
            "p50": pct(0.5),
            "p75": pct(0.75),
            "p90": pct(0.90),
            "p95": pct(0.95),
            "max": max(stds) if stds else None,
        },
        "by_reliability_class": by_reliability,
        "by_num_reported_points": by_npoints,
        "worst_15_disagreements": [
            {
                "polymer": r["polymer"],
                "psmiles": r["psmiles"][:60],
                "n_points": r["n_points"],
                "std_K": round(r["std"], 2),
                "values": r["values"],
                "reliability": r["reliability"],
            }
            for r in worst
        ],
        "metrology_literature_anchor_K": {
            "DSC_interlab_good_practice_reproducibility_R": "3-4 (Affolter et al. 2001, n=28 labs)",
            "DSC_DTA_interlab_sigma_n": "<=3.1 (Nakamura et al. 1988, n=23 labs)",
            "DMA_interlab_ASTM_D7028_SD": "7.86-15.09 F = 4.4-8.4 K (Opliger 2013, before/after correction)",
            "cross_method_same_instrument_disagreement": "tens of K (Qin et al. 2025; e.g. 125.81/146.47/156.76 degC by DSC/TMA/DMA for one epoxy, from Yu et al., quoted in Qin 2025)",
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"Total rows: {total}")
    print(f"Polymers with >1 reported Tg value: {len(multi)}")
    print(f"Within-polymer std (K): median={result['within_polymer_std_K']['median']}, "
          f"mean={result['within_polymer_std_K']['mean']}, p90={result['within_polymer_std_K']['p90']}")
    print("By reliability class:")
    for k, v in by_reliability.items():
        print(f"  {k}: n={v['n']}, median_std={v['median_std_K']} K, mean_std={v['mean_std_K']} K")
    print(f"Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
