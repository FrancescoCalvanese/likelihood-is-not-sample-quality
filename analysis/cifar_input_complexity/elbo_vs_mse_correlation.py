"""Correlation between the per-image DDPM variational bound (NLL bits) and the
paper's epsilon-MSE energy proxy, on CIFAR-10, SVHN and generated images."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "replication/cifar10_ddpm"
sc = np.load(HERE / "cifar_svhn_generated_scores.npz")
ten = np.load(ROOT / "data/mse_10_runs/scores_10_runs_64_steps.npz")

sets = {
    "CIFAR-10 (train ref.)": (sc["cifar__NLL"], sc["cifar__E_mse"], ten["E_train"]),
    "Generated": (sc["generated__NLL"], sc["generated__E_mse"], ten["E_gen"]),
    "SVHN": (sc["svhn__NLL"], sc["svhn__E_mse"], None),
}
pooled = [np.concatenate([v[i] for v in sets.values()]) for i in (0, 1)]
rows = []
for name, (nll, mse, mse10) in list(sets.items()) + [("Pooled (all three)", (*pooled, None))]:
    row = {"set": name, "n": len(nll),
           "Pearson r (ELBO, MSE 1 run)": pearsonr(nll, mse).statistic,
           "Spearman rho (ELBO, MSE 1 run)": spearmanr(nll, mse).statistic}
    if mse10 is not None:
        row["Pearson r (ELBO, MSE mean of 10 runs)"] = pearsonr(nll, mse10).statistic
        row["Spearman rho (ELBO, MSE mean of 10 runs)"] = spearmanr(nll, mse10).statistic
    rows.append(row)
table = pd.DataFrame(rows)
table.to_csv(HERE / "elbo_vs_mse_correlation.csv", index=False)
pd.set_option("display.width", 200)
print(table.round(3).to_string())

fig, ax = plt.subplots(figsize=(5.2, 4.2))
for (name, (nll, mse, _)), c in zip(sets.items(), ["0.35", "#e64b35", "#3b6fd8"]):
    ax.scatter(mse, nll / 3072, s=3, alpha=0.3, color=c, rasterized=True,
               label=f"{name}: r={pearsonr(nll, mse).statistic:.2f}")
ax.set_xlabel(r"$\varepsilon$-MSE energy $E$ (paper, 1 run)")
ax.set_ylabel("variational bound, bits/dim")
ax.legend(fontsize=7, markerscale=4)
fig.tight_layout()
fig.savefig(HERE / "elbo_vs_mse_correlation.pdf")
fig.savefig(HERE / "elbo_vs_mse_correlation.png", dpi=160)
