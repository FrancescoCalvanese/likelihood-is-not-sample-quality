"""Single-column chorismate-mutase figures (Fig. 3 analogue with measured activity).

One figure per matching coordinate:
  Figures/cm_activity_matchedS.pdf  (matched S_loc, main text)
  Figures/cm_activity_matchedE.pdf  (matched E, appendix)

A: Netti 2026 designs in the (S_loc, E) plane under the bmDCA scorer, with the
   natural-reference band and representative matched pairs (lower F: green star,
   higher F: red diamond), joined by a segment. Representatives are chosen by
   evenly spaced ranks of the matched coordinate, without consulting activity.
B: Fraction of experimentally active designs among ALL matched pairs, with 95%
   Wilson intervals.

Run:  <CM venv python> cm_activity_figure.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, PercentFormatter
import numpy as np
import pandas as pd

CM = Path(__file__).resolve().parents[1] / "chorismate_mutase/results"
OUT = Path(__file__).resolve().parents[1] / "Figures"
SCORER = "bmDCA"
GREEN, RED, GREY, INK = "#21a627", "#e52329", "#b4bfcf", "#26364b"
N_REP = 7
MIN_SEP = 7.0  # nats; drop illustrative pairs whose markers would overlap


CLUSTERS = ((0, 90), (90, 122), (122, 200))   # S_loc ranges of the three design clusters
PER_CLUSTER = 3
XR, YR = 112.0, 150.0                           # axis spans, to measure overlaps in plot units
WINDOW = 5.0     # nats: designs within +-WINDOW of the matched coordinate are "comparable"
LOCAL_TAIL = 1 / 3


def local_F_percentile(designs, coord):
    """Percentile of each design's F among designs with similar matched coordinate."""
    x = designs[f"{coord}_{SCORER}"].to_numpy()
    f = designs[f"F_{SCORER}"].to_numpy()
    pct = np.empty(len(x))
    for i in range(len(x)):
        near = np.abs(x - x[i]) <= WINDOW
        pct[i] = (f[near] < f[i]).mean()
    return pd.Series(pct, index=designs["id"].to_numpy())


def locally_clear(pairs, designs, coord):
    """Keep pairs whose lower-F member is in the local bottom third of F and whose
    higher-F member is in the local top third (among designs within +-WINDOW)."""
    pct = local_F_percentile(designs, coord)
    lo = pairs.low_id.map(pct)
    hi = pairs.high_id.map(pct)
    return pairs[(lo <= LOCAL_TAIL) & (hi >= 1 - LOCAL_TAIL)]


def representatives(pairs, min_sep=MIN_SEP, min_gap=0.07):
    """Three tidy pairs per cluster, chosen without consulting activity.

    Candidates: pairs whose members are clearly separated in the non-matched
    coordinate. Targets: evenly spaced quantiles of the matched coordinate inside
    each cluster. For each target, take the closest candidate whose markers stay
    at least `min_gap` (fraction of the axes) away from all markers already shown.
    """
    c = pairs.coordinate.iloc[0]
    other = "E" if c == "CDE" else "CDE"
    pairs = pairs[(pairs[f"low_{other}"] - pairs[f"high_{other}"]).abs() >= min_sep].copy()
    pairs["mid"] = (pairs[f"low_{c}"] + pairs[f"high_{c}"]) / 2
    pairs["mid_S"] = (pairs.low_CDE + pairs.high_CDE) / 2
    chosen, pts = [], []

    def far(r):
        new = [(r.low_CDE / XR, r.low_E / YR), (r.high_CDE / XR, r.high_E / YR)]
        return all(np.hypot(a - x, b - y) >= min_gap for a, b in new for x, y in pts)

    for lo, hi in CLUSTERS:
        cand = pairs[(pairs.mid_S >= lo) & (pairs.mid_S < hi)].sort_values(["mid", "low_id", "high_id"])
        if cand.empty:
            continue
        for q in np.linspace(.2, .8, PER_CLUSTER):
            target = cand.mid.quantile(q)
            for _, r in cand.iloc[np.argsort(np.abs(cand.mid.values - target))].iterrows():
                if far(r):
                    chosen.append(r)
                    pts += [(r.low_CDE / XR, r.low_E / YR), (r.high_CDE / XR, r.high_E / YR)]
                    break
    return pd.DataFrame(chosen)


def make(coord, stem, designs, pairs, stats, fit):
    style = {"font.family": "DejaVu Sans", "font.size": 6, "axes.labelsize": 6.2,
             "axes.linewidth": .6, "xtick.labelsize": 5.8, "ytick.labelsize": 5.8,
             "xtick.major.width": .5, "ytick.major.width": .5, "xtick.major.size": 2.5,
             "ytick.major.size": 2.5, "legend.fontsize": 5.8, "pdf.fonttype": 42,
             "ps.fonttype": 42}
    label = r"$S_{\rm loc}$" if coord == "CDE" else r"$E$"
    with plt.rc_context(style):
        fig = plt.figure(figsize=(3.35, 2.15))
        gs = fig.add_gridspec(1, 2, width_ratios=[1.9, 1], left=.14, right=.99,
                              bottom=.2, top=.83, wspace=.42)
        ax, bar = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

        # ---- A: band + representative matched pairs
        ax.scatter(designs[f"CDE_{SCORER}"], designs[f"E_{SCORER}"], s=1.2, c=GREY,
                   alpha=.45, lw=0, rasterized=True, zorder=1)
        ax.set(xlim=(50, 162), ylim=(-432, -282))
        xx = np.array(ax.get_xlim())
        ax.plot(xx, fit.lambda_ * xx + fit.intercept, color=INK, lw=.8, ls="--", zorder=2)
        rep = representatives(locally_clear(pairs[pairs.coordinate.eq(coord)], designs, coord))
        ax.scatter(rep.low_CDE, rep.low_E, s=30, marker="*", color=GREEN,
                   edgecolors="white", linewidths=.25, zorder=5)
        ax.scatter(rep.high_CDE, rep.high_E, s=13, marker="D", color=RED,
                   edgecolors="white", linewidths=.25, zorder=5)
        ax.set_xlabel(r"$S_{\rm loc}$ = CDE (nats)", labelpad=1.5)
        ax.set_ylabel(r"$E$ = Potts energy (nats)", labelpad=1.5)
        ax.xaxis.set_major_locator(MultipleLocator(25))
        ax.yaxis.set_major_locator(MultipleLocator(40))
        handles = [
            Line2D([], [], ls="none", marker="o", ms=2.5, color=GREY, label="Assayed designs"),
            Line2D([], [], ls="--", lw=.8, color=INK, label="Natural fit"),
            Line2D([], [], ls="none", marker="*", ms=5.5, color=GREEN, mec="white", mew=.25,
                   label=r"Lower $F$"),
            Line2D([], [], ls="none", marker="D", ms=2.8, color=RED, mec="white", mew=.25,
                   label=r"Higher $F$"),
        ]
        fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False,
                   bbox_to_anchor=(.53, 1.0), handlelength=1.4, handletextpad=.35,
                   columnspacing=.9)

        # ---- B: active fractions over all matched pairs
        s = stats.loc[coord]
        for x0, side, color, name in ((0, "low", GREEN, r"Lower $F$"),
                                      (1, "high", RED, r"Higher $F$")):
            f = s[f"{side}_fraction"]
            lo, hi = s[f"{side}_ci_lower"], s[f"{side}_ci_upper"]
            bar.bar(x0, f, width=.62, color=color, alpha=.9, lw=0)
            bar.errorbar(x0, f, yerr=[[f - lo], [hi - f]], fmt="none", ecolor=INK,
                         elinewidth=.6, capsize=1.8, capthick=.6)
            bar.text(x0, hi + .012, f"{100 * f:.1f}%", ha="center", va="bottom", fontsize=5.8)
        bar.set_xticks([0, 1], ["Lower\n$F$", "Higher\n$F$"])
        bar.tick_params(axis="x", length=0, pad=2, labelsize=5.8)
        bar.set_xlabel(f"{int(s.n_pairs)} pairs", labelpad=2)
        bar.set_title(f"Matched {label}", fontsize=6.2, pad=3)
        bar.set_xlim(-.6, 1.6)
        bar.set_ylim(0, .34)
        bar.yaxis.set_major_locator(MultipleLocator(.1))
        bar.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        bar.set_ylabel("Fraction active", labelpad=1.5)
        bar.grid(axis="y", lw=.4, color="#e3e7ee", zorder=0)
        bar.set_axisbelow(True)
        for a in (ax, bar):
            a.spines[["top", "right"]].set_visible(False)
        for a, letter, dx in ((ax, "A", -0.2), (bar, "B", -0.45)):
            a.text(dx, 1.02, letter, transform=a.transAxes, fontsize=10, fontweight="bold",
                   ha="right", va="bottom")
        fig.savefig(OUT / f"{stem}.pdf", dpi=600)
        fig.savefig(OUT / f"{stem}.png", dpi=300)
        plt.close(fig)


def main():
    seqs = pd.read_csv(CM / "scored_sequences.tsv", sep="\t")
    designs = seqs[seqs.paper.eq("Netti_et_al_2026")]
    pairs = pd.read_csv(CM / "matched_pairs.tsv", sep="\t")
    pairs = pairs[pairs.cohort.eq("Netti_DCA") & pairs.scorer.eq(SCORER)]
    stats = pd.read_csv(CM / "matched_summary.tsv", sep="\t")
    stats = stats[stats.cohort.eq("Netti_DCA") & stats.scorer.eq(SCORER)].set_index("coordinate")
    fit = pd.read_csv(CM / "natural_band_fits.tsv", sep="\t").set_index("scorer").loc[SCORER]
    OUT.mkdir(exist_ok=True)
    make("CDE", "cm_activity_matchedS", designs, pairs, stats, fit)
    make("E", "cm_activity_matchedE", designs, pairs, stats, fit)


if __name__ == "__main__":
    main()
