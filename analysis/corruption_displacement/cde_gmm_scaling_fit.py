"""Fit of the GMM CDE-fluctuation scaling, restricted to the regime where the
boundary layer is sampled (expected boundary points n * Phi(-Delta/2) >= 10)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
N = 40000
t = pd.read_csv(HERE / "cde_gmm_scaling.csv")
t["expected boundary points"] = N * norm.cdf(-t["Delta"] / 2)
ok = (t["expected boundary points"] >= 10) & (t["Delta"] >= 3)
y = np.log(t["ratio"] * np.sqrt(t["d"] / 2) / t["Delta"] ** 1.5)
slope, logC = np.polyfit(t.loc[ok, "Delta"] ** 2, y[ok], 1)
C = np.exp(np.mean(y[ok] + t.loc[ok, "Delta"] ** 2 / 16))
t["predicted ratio (C fitted, slope -1/16)"] = C * t["prediction shape"]
t.drop(columns=["predicted ratio"]).to_csv(HERE / "cde_gmm_scaling.csv", index=False)
print(t[["d", "Delta", "ratio", "predicted ratio (C fitted, slope -1/16)", "expected boundary points"]]
      .to_string(float_format=lambda v: f"{v:.3g}"))
print(f"fit on sampled regime (Delta 3..8): slope vs Delta^2 = {slope:.4f} (theory -0.0625); C = {C:.3f}")

fig, ax = plt.subplots(figsize=(5, 3.8))
for d, c in ((10, "C0"), (50, "C3")):
    s = t[t["d"] == d]
    ax.semilogy(s["Delta"], s["ratio"], "o", color=c, label=f"exact CDE, d={d}")
    ax.semilogy(s["Delta"], s["predicted ratio (C fitted, slope -1/16)"], "-", color=c, lw=1)
ax.axvspan(8.5, 12.5, color="0.9", zorder=0)
ax.text(8.7, 2e-9, "boundary layer\nundersampled\n(n=40k)", fontsize=7)
ax.set_xlabel(r"component separation $\Delta$ (Mahalanobis)")
ax.set_ylabel(r"SD$_M$(CDE) / SD$_M$(E)")
ax.set_title(r"lines: $C\,\Delta^{3/2}e^{-\Delta^2/16}/\sqrt{d/2}$", fontsize=9)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(HERE / "cde_gmm_scaling.pdf")
fig.savefig(HERE / "cde_gmm_scaling.png", dpi=160)
