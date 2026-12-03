"""Chorismate mutase: matched comparisons with GLOBAL F tails.

Original analysis (CM_Full_Data/cm_free_energy/analyze.py): lower/higher F = bottom/top
third of F *within* each cell (generating model x target divergence x quantile bin of the
matched coordinate). A "lower-F" design can then still have a high F in absolute terms.

Here: lower/higher F = bottom/top `tail` fraction of F over ALL Netti designs (one global
cutoff, bmDCA scorer). Lower- and higher-F designs are then matched one-to-one on the
matched coordinate (S_loc = CDE, or E) within the same stratum (generating model x target
divergence), by minimum-cost assignment with a caliper of `caliper_sd` standard
deviations of the matched coordinate. Activity is never used for selection or matching.

Outputs (next to this script):
  cm_global_tails_pairs.tsv      all pairs of every variant
  cm_global_tails_summary.tsv    active fractions, paired difference with bootstrap CI,
                                 exact McNemar p, and how often the lower-F member lies
                                 above the median F of all designs (old vs new criterion)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import binomtest

CM = Path(__file__).resolve().parents[1] / "chorismate_mutase/results"
OUT = Path(__file__).resolve().parent
SCORER = "bmDCA"
SEED = 20261024


def wilson(k, n, z=1.959963984540054):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    d = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - d, c + d


def match_global(df, coord, tail=1 / 3, caliper_sd=0.2, strata="group"):
    key = f"{coord}_{SCORER}"
    f = df[f"F_{SCORER}"]
    lo_cut, hi_cut = f.quantile(tail), f.quantile(1 - tail)
    sd = df[key].std(ddof=1)
    caliper = caliper_sd * sd
    rows = []
    groups = df.groupby(strata, sort=True) if strata else [("all", df)]
    for stratum, cell in groups:
        low = cell[cell[f"F_{SCORER}"] <= lo_cut].sort_values("id")
        high = cell[cell[f"F_{SCORER}"] >= hi_cut].sort_values("id")
        if len(low) == 0 or len(high) == 0:
            continue
        dist = np.abs(low[key].to_numpy()[:, None] - high[key].to_numpy()[None, :])
        cost = np.where(dist <= caliper, dist, 1e6)
        ii, jj = linear_sum_assignment(cost)
        for i, j in zip(ii, jj):
            if dist[i, j] > caliper:
                continue
            a, b = low.iloc[i], high.iloc[j]
            rows.append(dict(coordinate=coord, stratum=stratum, low_id=a.id, high_id=b.id,
                             low_active=int(a.active), high_active=int(b.active),
                             low_E=a[f"E_{SCORER}"], high_E=b[f"E_{SCORER}"],
                             low_CDE=a[f"CDE_{SCORER}"], high_CDE=b[f"CDE_{SCORER}"],
                             low_F=a[f"F_{SCORER}"], high_F=b[f"F_{SCORER}"],
                             coordinate_difference=dist[i, j], caliper=caliper))
    return pd.DataFrame(rows)


def summarize(p, median_F, rng):
    n = len(p)
    kl, kh = int(p.low_active.sum()), int(p.high_active.sum())
    d = p.low_active.to_numpy() - p.high_active.to_numpy()
    boot = [d[rng.integers(0, n, n)].mean() for _ in range(10000)]
    b, c = int((d == 1).sum()), int((d == -1).sum())
    return dict(n_pairs=n, low_active=kl, high_active=kh,
                low_fraction=kl / n, high_fraction=kh / n,
                low_ci=wilson(kl, n), high_ci=wilson(kh, n),
                difference=d.mean(), difference_ci=tuple(np.quantile(boot, [.025, .975])),
                mcnemar_p=binomtest(b, b + c, .5).pvalue if b + c else np.nan,
                frac_low_above_median_F=float((p.low_F > median_F).mean()),
                frac_high_below_median_F=float((p.high_F < median_F).mean()),
                mean_F_gap=float((p.high_F - p.low_F).mean()),
                mean_abs_match_distance=float(p.coordinate_difference.mean()))


def main():
    seqs = pd.read_csv(CM / "scored_sequences.tsv", sep="\t", keep_default_na=False)
    netti = seqs[seqs.paper.eq("Netti_et_al_2026")].copy()
    for c in ("E", "CDE", "F"):
        netti[f"{c}_{SCORER}"] = netti[f"{c}_{SCORER}"].astype(float)
    netti["active"] = netti.active.astype(int)
    median_F = netti[f"F_{SCORER}"].median()
    rng = np.random.default_rng(SEED)

    rows, allpairs = [], []
    # reference: the original within-cell analysis
    old = pd.read_csv(CM / "matched_pairs.tsv", sep="\t")
    old = old[old.cohort.eq("Netti_DCA") & old.scorer.eq(SCORER)]
    for coord in ("CDE", "E"):
        rows.append(dict(criterion="within-cell thirds (original)", tail=1 / 3, caliper_sd=.1,
                         coordinate=coord, **summarize(old[old.coordinate.eq(coord)], median_F, rng)))
    netti["divergence"] = netti.group.str.extract(r"(\d+-\d+%)", expand=False)
    for strata, label in (("group", "generator x divergence"), ("divergence", "divergence only"),
                          (None, "no strata")):
        for tail in (1 / 3, 1 / 4):
            for cal in (.1, .2):
                for coord in ("CDE", "E"):
                    p = match_global(netti, coord, tail, cal, strata)
                    p["tail"], p["caliper_sd"], p["strata"] = tail, cal, label
                    allpairs.append(p)
                    rows.append(dict(criterion=f"global tails | {label}", tail=tail,
                                     caliper_sd=cal, coordinate=coord,
                                     **summarize(p, median_F, rng)))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "cm_global_tails_summary.tsv", sep="\t", index=False)
    pd.concat(allpairs).to_csv(OUT / "cm_global_tails_pairs.tsv", sep="\t", index=False)
    show = res[["criterion", "tail", "caliper_sd", "coordinate", "n_pairs", "low_fraction",
                "high_fraction", "difference", "difference_ci", "mcnemar_p",
                "frac_low_above_median_F", "frac_high_below_median_F", "mean_F_gap"]].copy()
    show["tail"] = show["tail"].round(2)
    show["difference_ci"] = show.difference_ci.map(lambda t: f"[{t[0]:.3f},{t[1]:.3f}]")
    pd.set_option("display.width", 250)
    print(show.to_string(index=False, float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
