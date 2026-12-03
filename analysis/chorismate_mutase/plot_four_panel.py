"""Paper-style 2×2 adaptation of Figures 3 and 9 for a chosen DCA scorer."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
GREEN, RED = "#21a627", "#e52329"


def representative_pairs(pairs, n=16):
    """Evenly spaced ranks of the matched coordinate; activity is never consulted."""
    coordinate = pairs.coordinate.iloc[0]
    ordered = pairs.assign(
        midpoint=(pairs[f"low_{coordinate}"] + pairs[f"high_{coordinate}"]) / 2
    ).sort_values(["midpoint", "low_id", "high_id"])
    positions = np.round(np.linspace(0, len(ordered)-1, min(n, len(ordered)))).astype(int)
    return ordered.iloc[positions].copy()


def main(scorer="bmDCA", output_dir=None):
    output_dir = Path(output_dir) if output_dir is not None else ROOT / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"fig3_fig9_cm_{scorer}_four_panel"
    data = pd.read_csv(ROOT / "results/scored_sequences.tsv", sep="\t")
    designs = data[data.paper.eq("Netti_et_al_2026")]
    all_pairs = pd.read_csv(ROOT / "results/matched_pairs.tsv", sep="\t")
    all_pairs = all_pairs[all_pairs.cohort.eq("Netti_DCA") & all_pairs.scorer.eq(scorer)]
    stats = pd.read_csv(ROOT / "results/matched_summary.tsv", sep="\t")
    stats = stats[stats.cohort.eq("Netti_DCA") & stats.scorer.eq(scorer)].set_index("coordinate")
    fit = pd.read_csv(ROOT / "results/natural_band_fits.tsv", sep="\t").set_index("scorer").loc[scorer]
    entropy, energy = designs[f"CDE_{scorer}"], designs[f"E_{scorer}"]
    if scorer == "bmDCA":
        xlim, ylim = (40, 163), (-443, -285)
    else:
        dx, dy = float(entropy.max()-entropy.min()), float(energy.max()-energy.min())
        xlim = (np.floor((entropy.min()-.04*dx)/10)*10, np.ceil((entropy.max()+.04*dx)/10)*10)
        ylim = (np.floor((energy.min()-.04*dy)/20)*20, np.ceil((energy.max()+.04*dy)/20)*20)

    style = {"font.family": "DejaVu Sans", "font.size": 10,
             "axes.labelsize": 11, "axes.titlesize": 12, "axes.linewidth": .7,
             "axes.spines.top": True, "axes.spines.right": True,
             "xtick.labelsize": 9, "ytick.labelsize": 9,
             "xtick.major.width": .6, "ytick.major.width": .6,
             "pdf.fonttype": 42, "ps.fonttype": 42}
    representatives, bar_rows = [], []
    with plt.rc_context(style):
        fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.6),
                                 gridspec_kw={"width_ratios": [1.65, 1]})
        fig.subplots_adjust(left=.085, right=.985, top=.94, bottom=.14,
                            wspace=.29, hspace=.43)
        for row, coordinate in enumerate(("CDE", "E")):
            ax, bar = axes[row]
            pairs = all_pairs[all_pairs.coordinate.eq(coordinate)]
            picks = representative_pairs(pairs)
            picks["display_pair"] = np.arange(1, len(picks)+1)
            representatives.append(picks)
            s = stats.loc[coordinate]

            ax.scatter(entropy, energy, s=4, c="#acb8ca",
                       alpha=.30, linewidths=0, rasterized=True, label="Generated samples", zorder=1)
            ax.set(xlim=xlim, ylim=ylim)
            xx = np.array(ax.get_xlim())
            ax.plot(xx, fit.lambda_*xx + fit.intercept, color="#26364b", lw=1,
                    ls="--", label=r"Natural reference: $E=\lambda S_{\rm loc}+C$", zorder=2)

            ax.scatter(picks.low_CDE, picks.low_E, s=74, color=GREEN, marker="*",
                       edgecolors="white", linewidths=.35, label="Lower free energy", zorder=5)
            ax.scatter(picks.high_CDE, picks.high_E, s=29, color=RED, marker="D",
                       edgecolors="white", linewidths=.35, label="Higher free energy", zorder=5)
            ax.set_xlabel(r"$S_{\rm loc}=\mathrm{CDE}$ (nats)")
            ax.set_ylabel(r"$E$ = Potts energy (nats)")
            ax.set_title(r"Matched $S_{\rm loc}$" if row == 0 else r"Matched $E$", pad=9)
            ax.xaxis.set_major_locator(MultipleLocator(20))
            ax.yaxis.set_major_locator(MultipleLocator(40))
            ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#d5d5d5",
                      framealpha=.94, fontsize=7.6, handlelength=1.7, borderpad=.55,
                      labelspacing=.38, markerscale=.8)

            for position, (side, color) in enumerate((("low", GREEN), ("high", RED))):
                fraction = float(s[f"{side}_fraction"])
                count = int(s[f"{side}_active"])
                total = int(s.n_pairs)
                ci_low, ci_high = float(s[f"{side}_ci_lower"]), float(s[f"{side}_ci_upper"])
                # Saved counts must reproduce the exact rates in both panels.
                assert count == int(pairs[f"{side}_active"].sum())
                assert total == len(pairs)
                np.testing.assert_allclose(fraction, count/total)
                bar.bar(position, fraction, width=.57, color=color, alpha=.84,
                        edgecolor=color, linewidth=.7, zorder=3)
                bar.errorbar(position, fraction,
                             yerr=[[fraction-ci_low], [ci_high-fraction]],
                             fmt="none", ecolor="#25313e", lw=1, capsize=4, capthick=1, zorder=4)
                bar.text(position, ci_high+.016, f"{100*fraction:.1f}%\n{count}/{total}",
                         ha="center", va="bottom", fontsize=10, linespacing=1.4)
                bar_rows.append(dict(coordinate=coordinate, arm=side, active=count,
                                     n=total, fraction=fraction, ci_low=ci_low, ci_high=ci_high))
            bar.set(xlim=(-.65, 1.65), ylim=(0, .40), ylabel="Active fraction")
            bar.set_xticks([0, 1], [r"Lower $F$", r"Higher $F$"])
            bar.yaxis.set_major_locator(MultipleLocator(.1))
            bar.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            bar.grid(axis="y", color="#dce0e5", lw=.6, alpha=.75, zorder=0)
            bar.spines[["top", "right"]].set_visible(False)
            bar.set_title(f"{len(pairs)} matched pairs", pad=9)

        for label, ax in zip("ABCD", axes.flat):
            ax.text(-.10 if ax in axes[:, 0] else -.16, 1.065, label,
                    transform=ax.transAxes, fontsize=16, fontweight="bold", va="bottom")
        fig.text(.5, .06, f"Chorismate mutase · {scorer} scoring · designs from all four generating models",
                 ha="center", fontsize=9)
        fig.text(.5, .035, "Left: 16 representative matched pairs per row.  Right: all matched pairs; error bars: 95% Wilson intervals.",
                 ha="center", fontsize=8, color="#46505d")
        for ext in ("png", "pdf", "svg"):
            fig.savefig(output_dir / f"{stem}.{ext}", dpi=300,
                        facecolor="white", bbox_inches="tight", pad_inches=.1)
        plt.close(fig)

    pd.concat(representatives).to_csv(ROOT / "results" / f"{stem}_displayed_pairs.tsv", sep="\t", index=False)
    pd.DataFrame(bar_rows).to_csv(ROOT / "results" / f"{stem}_bars.tsv", sep="\t", index=False)
    s_cde, s_e = stats.loc["CDE"], stats.loc["E"]
    caption = f"""Chorismate mutase design functionality at matched local entropy and matched energy.
(A,C) Netti 2026 designs scored with the published {scorer} model in the energy–CDE
plane. The dashed line is the natural-reference OLS fit E = λ S_loc + C, with
S_loc the sum of site-conditional entropies in nats and F = E − λ S_loc.
Green stars and red diamonds show lower-F and higher-F members of 16 representative
matched pairs, chosen by evenly spaced ranks of the matched-coordinate midpoint
without consulting activity. Matching is approximate, using
the existing 0.10-SD caliper within generating-model and divergence-interval strata.
(B) Active fractions among all {int(s_cde.n_pairs)} CDE-matched pairs:
{int(s_cde.low_active)}/{int(s_cde.n_pairs)} ({100*s_cde.low_fraction:.1f}%) for lower F
and {int(s_cde.high_active)}/{int(s_cde.n_pairs)} ({100*s_cde.high_fraction:.1f}%) for higher F.
(D) Fractions among all {int(s_e.n_pairs)} energy-matched pairs:
{int(s_e.low_active)}/{int(s_e.n_pairs)} ({100*s_e.low_fraction:.1f}%) and
{int(s_e.high_active)}/{int(s_e.n_pairs)} ({100*s_e.high_fraction:.1f}%), respectively.
Bar errors are pointwise 95% Wilson
intervals. Displayed representative pairs illustrate the matching geometry; the
bar denominators include every matched pair in the corresponding comparison.
"""
    (output_dir / f"{stem}_caption.txt").write_text(caption)
    print(output_dir / f"{stem}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scorer", choices=("bmDCA", "meDCA"), default="bmDCA")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    main(scorer=args.scorer, output_dir=args.output_dir)
