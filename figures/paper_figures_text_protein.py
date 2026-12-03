"""Redraw the TinyLlama figure (Fig5_text.pdf) and the beta-lactamase band
(protein_band_v2.pdf) at the true column width, with readable fonts.

Same data and content as the submitted figures:
  - TinyLlama: replication package caches (3 prompts, truncated sampling), lambda
    fitted on uncorrupted continuations; corrupted = two-word swaps of the low-S prompt.
  - Proteins: replication package caches (5,725 natural sequences, random mutants of
    three WT seeds at distance k = 1..20); band fitted on natural sequences.

Run:  <CM venv python> -I paper_figures_text_protein.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parents[1] / "Figures"
COLW = 3.35  # inches, AAAI column width

STYLE = {"font.family": "DejaVu Sans", "font.size": 6.8, "axes.labelsize": 7.2,
         "axes.linewidth": .6, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
         "xtick.major.width": .5, "ytick.major.width": .5, "xtick.major.size": 2.5,
         "ytick.major.size": 2.5, "legend.fontsize": 6.3, "pdf.fonttype": 42,
         "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}


def letter(ax, s, dx=-0.13, dy=1.02):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9.5, fontweight="bold",
            ha="right", va="bottom")


# --------------------------------------------------------------------------- text
def text_figure():
    sys.path.insert(0, str(ROOT / "replication/tinyllama"))
    import tinyllama_analysis as ta
    paths = ta.PackagePaths()
    nat, summ = ta.fit_energy_entropy(ta.load_natural_scores(paths))
    lam, c0 = summ["lambda"], summ["intercept"]
    _, cor, _ = ta.load_corrupted_scores(paths, nat, lam)
    low = cor[cor.prompt_group.eq("low_S")]

    groups = (("low_S", "#ff4f00", r"low $S$:", "The months of the year are:"),
              ("medium_S", "#2e8b2e", r"medium $S$:", "The Pythagorean theorem implies that"),
              ("high_S", "#4169e1", r"high $S$:", "In a distant future"))
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(COLW, 3.45))
        gs = fig.add_gridspec(2, 2, height_ratios=[1.45, 1], left=.125, right=.965,
                              bottom=.1, top=.935, hspace=.45, wspace=.3)
        ax = fig.add_subplot(gs[0, :])
        pos = ax.get_position()                    # narrower panel A, centred
        shrink = .16
        ax.set_position([pos.x0 + shrink / 2 * pos.width + .03, pos.y0,
                         pos.width * (1 - shrink), pos.height])
        for g, col, _, _ in groups:
            d = nat[nat.prompt_group.eq(g)]
            ax.scatter(d.S_per_token, d.E_per_token, s=7, color=col, alpha=.85,
                       edgecolors="white", linewidths=.2, zorder=3)
        xs = np.array([nat.S_per_token.min() - .05, nat.S_per_token.max() + .05])
        ax.plot(xs, lam * xs + c0, color="#222222", ls="--", lw=.8, zorder=2)
        ax.set_xlim(.55, 3.0)
        ax.set_ylim(.28, 3.35)                       # headroom for the legend
        ax.set_xlabel(r"$S_{\rm loc}$ = mean token-emission entropy (nats)", labelpad=1.5)
        ax.set_ylabel(r"$E$ = mean $-\log p$ (nats)", labelpad=1.5)
        ax.grid(lw=.35, color="#e6e6e6", zorder=0)
        hs = [Line2D([], [], ls="none", marker="o", ms=3.4, color=col, mec="white", mew=.2,
                     label=f"{tag} “{p}”") for _, col, tag, p in groups]
        hs.append(Line2D([], [], ls="--", lw=.8, color="#222222",
                         label=rf"fit: $E=\lambda S_{{\rm loc}}+C$, $\lambda={lam:.2f}$"))
        ax.legend(handles=hs, loc="upper left", frameon=False, handletextpad=.3,
                  labelspacing=.25, borderaxespad=.2)
        letter(ax, "A", dx=-.075, dy=1.0)

        for k, (col_nat, col_cor, xl) in enumerate((
                (nat.E_per_token, low.E_per_token, r"$E$ (nats)"),
                (nat.E_per_token - lam * nat.S_per_token,
                 low.E_per_token - lam * low.S_per_token, r"$F=E-\lambda S_{\rm loc}$"))):
            h = fig.add_subplot(gs[1, k])
            allv = np.r_[col_nat, col_cor]
            bins = np.linspace(allv.min(), allv.max(), 24)
            h.hist(col_nat, bins=bins, density=True, histtype="stepfilled", color="#9a9a9a",
                   alpha=.55, edgecolor="#777777", lw=.5, label="All generations")
            h.hist(col_cor, bins=bins, density=True, histtype="stepfilled", color="#f4845f",
                   alpha=.5, edgecolor="#f4845f", lw=.5, label=r"Corrupted, low-$S$")
            h.axvline(np.mean(col_nat), ymax=.72, color="#666666", ls="--", lw=.7)
            h.axvline(np.mean(col_cor), ymax=.72, color="#f4845f", ls="--", lw=.7)
            top = h.get_ylim()[1]
            h.set_ylim(0, top * 1.38)                # headroom for the legend
            h.set_xlabel(xl, labelpad=1.5)
            h.set_yticks([])
            if k == 0:
                h.set_ylabel("Density", labelpad=2)
                h.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none",
                         framealpha=1, fancybox=False, fontsize=6, handlelength=1.1,
                         handletextpad=.3, labelspacing=.2, borderaxespad=.1)
            letter(h, "BC"[k], dx=-.09)
        fig.savefig(OUT / "Fig5_text.pdf", dpi=600)
        fig.savefig(OUT / "Fig5_text.png", dpi=300)
        plt.close(fig)


# --------------------------------------------------------------------------- proteins
def protein_figure():
    base = ROOT / "replication/beta_lactamase_dca"
    nat = pd.read_csv(base / "model_and_cached_files/natural_sequence_scores.csv")
    mut = pd.read_csv(base / "model_and_cached_files/random_mutant_scores.csv")
    band = pd.read_csv(base / "results/energy_entropy_band_summary.csv").iloc[0]
    seeds = (mut.groupby("seed_target", as_index=False).seed_id.first()
             .merge(nat[["id", "E", "CDE"]], left_on="seed_id", right_on="id"))
    cmap = LinearSegmentedColormap.from_list("bgy", ["#2f6fb5", "#2a9d8f", "#57b847", "#f2d43d"])
    star_cols = ("#d62728", "#2ca02c", "#1f77b4")
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(COLW, 2.25))
        gs = fig.add_gridspec(1, 2, width_ratios=[1, .035], left=.13, right=.88,
                              bottom=.16, top=.97, wspace=.04)
        ax, cax = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
        ax.scatter(nat.CDE, nat.E, s=3, color="#8c8c8c", alpha=.22, lw=0, rasterized=True,
                   zorder=1)
        o = mut.sort_values("mutation_distance", ascending=False)
        pts = ax.scatter(o.CDE, o.E, c=o.mutation_distance, cmap=cmap, vmin=1, vmax=20, s=5,
                         alpha=.75, lw=0, rasterized=True, zorder=2)
        xs = np.linspace(nat.CDE.min(), nat.CDE.max(), 50)
        ax.plot(xs, band["lambda"] * xs + band["intercept"], color="#222222", ls="--", lw=.8,
                zorder=3)
        for (_, s), col in zip(seeds.sort_values("seed_target").iterrows(), star_cols):
            ax.scatter(s.CDE, s.E, marker="*", s=70, color=col, edgecolors="black",
                       linewidths=.5, zorder=5)
        ax.set_xlim(175, 360)
        ax.set_ylim(90, 560)                         # headroom for the legend
        ax.set_xlabel(r"$S_{\rm loc}$ = CDE (nats)", labelpad=1.5)
        ax.set_ylabel(r"$E$ = DCA energy", labelpad=1.5)
        ax.grid(lw=.35, color="#e6e6e6", zorder=0)
        hs = [Line2D([], [], ls="none", marker="o", ms=2.8, color="#8c8c8c", alpha=.6,
                     mew=0, label="Natural sequences"),
              Line2D([], [], ls="--", lw=.8, color="#222222",
                     label=r"Natural fit: $E=\lambda S_{\rm loc}+C$"),
              Line2D([], [], ls="none", marker="o", ms=2.8, color="#57b847", mew=0,
                     label="Random mutants")]
        for (_, s), col in zip(seeds.sort_values("seed_target").iterrows(), star_cols):
            hs.append(Line2D([], [], ls="none", marker="*", ms=6, color=col, mec="black",
                             mew=.5, label=f"WT seed, $E\\approx{int(s.seed_target)}$"))
        ax.legend(handles=hs, loc="upper left", frameon=False, ncol=2, handletextpad=.3,
                  labelspacing=.25, columnspacing=.8, borderaxespad=.2)
        cb = fig.colorbar(pts, cax=cax, ticks=[1, 5, 10, 15, 20])
        cb.set_label("Mutational distance from WT, $k$", labelpad=2)
        cb.outline.set_linewidth(.5)
        cax.tick_params(labelsize=6.3, width=.5, length=2)
        fig.savefig(OUT / "protein_band_v2.pdf", dpi=600)
        fig.savefig(OUT / "protein_band_v2.png", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    text_figure()
    protein_figure()
