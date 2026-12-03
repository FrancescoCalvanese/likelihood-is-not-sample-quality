"""New Fig. 5: TinyLlama under plain ancestral sampling (T=1, no top-k/top-p), 60 prompts.

A: every continuation in the (S_loc, E) plane, coloured by prompt-entropy group;
   prompt means as large markers; the line E = S_loc is the parameter-free
   prediction (lambda = 1, C = 0), not a fit.
B, C: E and F = E - S_loc (lambda = 1, no fit) for all uncorrupted continuations
   (pooled over the 60 prompts) and for two-word-swapped continuations of the
   low-entropy prompts. AUROCs are printed in the panels.

Data: analysis/text_ancestral_sampling/tinyllama_many_prompts_scores.csv
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

DATA = (Path(__file__).resolve().parents[1] / "analysis/text_ancestral_sampling"
        / "tinyllama_many_prompts_scores.csv")
OUT = Path(__file__).resolve().parent / "output"
COL = {"low": "#ff4f00", "medium": "#2e8b2e", "high": "#4169e1"}  # as in the original Fig. 5
CORR = "#f4845f"


def main():
    d = pd.read_csv(DATA)
    d = d[d.sampler.eq("ancestral")]
    means = d.groupby(["prompt_index", "group"], as_index=False)[["S_exact", "E_exact"]].mean()

    nat_E, nat_F = d.E_nat, d.E_nat - d.S_nat
    low = d[d.group.eq("low")].dropna(subset=["E_cor"])
    cor_E, cor_F = low.E_cor, low.E_cor - low.S_cor
    y = np.r_[np.zeros(len(nat_E)), np.ones(len(cor_E))]
    auc_E = roc_auc_score(y, np.r_[nat_E, cor_E])
    auc_F = roc_auc_score(y, np.r_[nat_F, cor_F])
    print(f"AUROC E {auc_E:.3f}  F(lambda=1) {auc_F:.3f}  n_nat={len(nat_E)} n_cor={len(cor_E)}")
    slope, icpt = np.polyfit(means.S_exact, means.E_exact, 1)
    print(f"prompt-mean OLS slope {slope:.3f} intercept {icpt:.3f}")

    style = {"font.family": "DejaVu Sans", "font.size": 7, "axes.labelsize": 7.5,
             "axes.linewidth": .6, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
             "xtick.major.width": .5, "ytick.major.width": .5, "xtick.major.size": 2.5,
             "ytick.major.size": 2.5, "legend.fontsize": 6.5, "pdf.fonttype": 42}
    with plt.rc_context(style):
        fig = plt.figure(figsize=(3.35, 3.25))
        gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1], left=.13, right=.985,
                              bottom=.1, top=.945, hspace=.45, wspace=.32)
        ax = fig.add_subplot(gs[0, :])
        for g in ("low", "medium", "high"):
            s = d[d.group.eq(g)]
            ax.scatter(s.S_exact, s.E_exact, s=2.5, color=COL[g], alpha=.25, lw=0,
                       rasterized=True, zorder=1)
            m = means[means.group.eq(g)]
            ax.scatter(m.S_exact, m.E_exact, s=16, color=COL[g], edgecolors="black",
                       linewidths=.4, zorder=3)
        lim = np.array([0, 4.2])
        ax.plot(lim, lim, color="#222222", lw=.9, ls="--", zorder=2)
        ax.set(xlim=(0, 4.2), ylim=(0, 4.6))
        ax.set_xlabel(r"$S_{\rm loc}$ = mean next-token entropy (nats)", labelpad=1.5)
        ax.set_ylabel(r"$E$ = mean surprisal (nats)", labelpad=1.5)
        hs = [Line2D([], [], ls="none", marker="o", ms=4, color=COL[g], mec="black", mew=.4,
                     label=f"{g} $S$ prompts") for g in ("low", "medium", "high")]
        hs += [Line2D([], [], ls="none", marker="o", ms=2.5, color="#999999", alpha=.6,
                      mew=0, label="single continuations"),
               Line2D([], [], ls="--", lw=.9, color="#222222",
                      label=r"$E=S_{\rm loc}$ (prediction, no fit)")]
        ax.legend(handles=hs, loc="upper left", frameon=False, handletextpad=.3,
                  labelspacing=.25, borderaxespad=.2)
        ax.text(.98, .04, f"60 prompts, 3,150 continuations\nprompt means: slope {slope:.2f}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=6.3, color="#444444")

        for k, (nat, cor, xl, auc) in enumerate((
                (nat_E, cor_E, r"$E$", auc_E),
                (nat_F, cor_F, r"$F=E-S_{\rm loc}$  ($\lambda=1$)", auc_F))):
            h = fig.add_subplot(gs[1, k])
            bins = np.linspace(np.percentile(np.r_[nat, cor], .5), np.percentile(np.r_[nat, cor], 99.5), 32)
            h.hist(nat, bins=bins, density=True, color="#9a9a9a", alpha=.55, histtype="stepfilled",
                   edgecolor="#777777", lw=.5, label="All clean")
            h.hist(cor, bins=bins, density=True, color=CORR, alpha=.5, histtype="stepfilled",
                   edgecolor=CORR, lw=.5, label="Swapped, low-$S$")
            h.axvline(nat.mean(), color="#666666", ls="--", lw=.7)
            h.axvline(cor.mean(), color=CORR, ls="--", lw=.7)
            h.set_xlabel(xl, labelpad=1.5)
            h.set_yticks([])
            h.text(.97, .95, f"AUROC {auc:.2f}", transform=h.transAxes, ha="right", va="top",
                   fontsize=6.5)
            if k == 0:
                h.set_ylabel("Density", labelpad=2)
                h.legend(loc="upper left", frameon=False, fontsize=5.8, handlelength=1,
                         bbox_to_anchor=(-.02, .88), handletextpad=.3, labelspacing=.2)
        axes = fig.axes
        for a, letter in zip((axes[0], axes[1], axes[2]), "ABC"):
            a.spines[["top", "right"]].set_visible(False)
            a.text(-.1 if a is axes[0] else -.14, 1.04, letter, transform=a.transAxes,
                   fontsize=9, fontweight="bold", ha="right", va="bottom")
        fig.savefig(OUT / "Fig5_ancestral.pdf", dpi=600)
        fig.savefig(OUT / "Fig5_ancestral.png", dpi=300)


if __name__ == "__main__":
    main()
