"""Fig. 3 / Fig. 9 analogues with the model-based DDPM local entropy.

Band E = lambda S_model + C fitted on the 4,096 CIFAR-10 training images; F
applied to the 2,048 paper generations.  In each of 16 bins of the matching
variable (S_model or E; 2nd-98th percentile of the generations) we pick the
minimum- and maximum-F generation.  We also show the 16 globally lowest- and
highest-F generations, and the same for raw E.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "replication/cifar10_ddpm"
sys.path.insert(0, str(ROOT))
from aaai_analysis_utils import image_grid, select_extreme_f_by_bins  # noqa: E402

z = np.load(HERE / "ddpm_model_entropy_scores.npz")
lam, ic = np.polyfit(z["cifar__S_model"], z["cifar__E"], 1)
E, S = z["generated__E"], z["generated__S_model"]
F = E - lam * S - ic
imgs = torch.load(ROOT / "data/generated_cifar10/images.pt", weights_only=True)
print(f"band on CIFAR-10 training images: lambda = {lam:.3f}, r = {np.corrcoef(z['cifar__S_model'], z['cifar__E'])[0, 1]:.3f}")


def matched_figure(match, name, stem):
    edges = np.quantile(match, np.linspace(0.02, 0.98, 17))
    lo, hi, _ = select_extreme_f_by_bins(match, F, edges)
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 4.1), dpi=150, gridspec_kw={"width_ratios": [1.25, 1, 1]})
    ax[0].scatter(z["cifar__S_model"], z["cifar__E"], s=4, alpha=0.12, color="0.75", label="CIFAR-10 train", rasterized=True)
    ax[0].scatter(S, E, s=6, alpha=0.25, color="#9CA3AF", label="generated", rasterized=True)
    xs = np.linspace(S.min(), S.max(), 10)
    ax[0].plot(xs, lam * xs + ic, "k--", lw=1.2, label=f"band (λ={lam:.2f})")
    ax[0].scatter(S[lo], E[lo], marker="*", s=105, color="#2CA02C", edgecolor="white", label="lower F")
    ax[0].scatter(S[hi], E[hi], marker="D", s=42, color="#D1495B", edgecolor="white", label="upper F")
    ax[0].set_xlabel(r"$S_{model}=\sum_t \mathrm{tr\,Cov}[\epsilon|x_t]$")
    ax[0].set_ylabel(r"$E=\sum_t\|\epsilon-\epsilon_\theta\|^2$")
    ax[0].set_title(f"Generated samples, matched {name}")
    ax[0].legend(fontsize=7)
    ax[1].imshow(image_grid(imgs, lo, columns=4)); ax[1].set_title("Lower F")
    ax[2].imshow(image_grid(imgs, hi, columns=4)); ax[2].set_title("Upper F")
    for a in ax[1:]:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(HERE / f"{stem}.png", dpi=150)
    fig.savefig(HERE / f"{stem}.pdf")


matched_figure(S, "model entropy", "grid_matched_S_model")
matched_figure(E, "energy", "grid_matched_E")

fig, ax = plt.subplots(1, 4, figsize=(14, 4), dpi=150)
for a, (title, idx) in zip(ax, (("16 lowest F (best)", np.argsort(F)[:16]),
                                ("16 highest F (worst)", np.argsort(F)[-16:][::-1]),
                                ("16 lowest E", np.argsort(E)[:16]),
                                ("16 highest E", np.argsort(E)[-16:][::-1]))):
    a.imshow(image_grid(imgs, idx, columns=4))
    a.set_title(title)
    a.axis("off")
fig.tight_layout()
fig.savefig(HERE / "grid_global_best_worst.png", dpi=150)
fig.savefig(HERE / "grid_global_best_worst.pdf")
