"""Scaling of within-macrostate CDE fluctuations in a Gaussian mixture.

Two isotropic unit-variance components in d dimensions, equal weights, means
separated by a Mahalanobis distance Delta (spread over all coordinates).
For x_i | x_-i the mixture conditional is (1-eps) N(mu_ki, 1) + eps N(mu_ji, 1),
eps = leave-one-out responsibility.  CDE(x) = sum_i h(x_i | x_-i) is computed
exactly (Gauss-Hermite quadrature per component).  Macrostate = MAP component.

Prediction:  SD_M(CDE) / SD_M(E) ~ C * Delta^(3/2) * exp(-Delta^2 / 16) / sqrt(d/2).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
T_GH, W_GH = np.polynomial.hermite.hermgauss(60)


def mix1d_entropy(logw, means):
    """Entropy of sum_k w_k N(m_k, 1); logw, means: (n, K)."""
    nodes = means[:, :, None] + np.sqrt(2) * T_GH[None, None, :]           # (n, K, G)
    lp = logsumexp(logw[:, None, None, :] - 0.5 * (nodes[..., None] - means[:, None, None, :]) ** 2
                   - 0.5 * np.log(2 * np.pi), axis=-1)                       # (n, K, G)
    ek = -(lp * W_GH).sum(-1) / np.sqrt(np.pi)                             # E_k[-log p]
    return (np.exp(logw) * ek).sum(1)


def run(d, delta, n=40000, seed=0):
    rng = np.random.default_rng(seed)
    mu = np.zeros((2, d)); mu[1] = delta / np.sqrt(d)
    lab = rng.integers(0, 2, n)
    x = mu[lab] + rng.normal(size=(n, d))
    ll = -0.5 * ((x[:, None, :] - mu[None]) ** 2).sum(-1)                  # (n, 2), constants cancel
    logp = logsumexp(ll + np.log(0.5), 1) - 0.5 * d * np.log(2 * np.pi)
    E = -logp
    cde = np.zeros(n)
    site_ll = -0.5 * (x[:, None, :] - mu[None]) ** 2                       # (n, 2, d)
    for i in range(d):
        loo = ll - site_ll[:, :, i]
        logw = loo - logsumexp(loo, 1, keepdims=True)
        cde += mix1d_entropy(logw, np.repeat(mu[None, :, i], n, 0))
    m = (ll[:, 1] > ll[:, 0]).astype(int)                                  # MAP macrostate
    sd_s = np.mean([cde[m == k].std() for k in (0, 1)])
    sd_e = np.mean([E[m == k].std() for k in (0, 1)])
    return sd_s, sd_e


rows = []
for d in (10, 50):
    for delta in np.arange(2, 13, 1.0):
        sd_s, sd_e = run(d, delta)
        rows.append({"d": d, "Delta": delta, "SD_M(CDE)": sd_s, "SD_M(E)": sd_e, "ratio": sd_s / sd_e,
                     "prediction shape": delta**1.5 * np.exp(-delta**2 / 16) / np.sqrt(d / 2)})
t = pd.DataFrame(rows)
fit = t[t["Delta"] >= 4]
C = np.exp(np.mean(np.log(fit["ratio"] / fit["prediction shape"])))
t["predicted ratio"] = C * t["prediction shape"]
slope = np.polyfit(fit["Delta"] ** 2, np.log(fit["ratio"] / fit["Delta"] ** 1.5), 1)[0]
t.to_csv(HERE / "cde_gmm_scaling.csv", index=False)
pd.set_option("display.width", 200)
print(t.to_string(float_format=lambda v: f"{v:.3g}"))
print(f"C = {C:.3f};  fitted slope of log(ratio/Delta^1.5) vs Delta^2: {slope:.4f}  (theory -1/16 = -0.0625)")

fig, ax = plt.subplots(figsize=(5, 3.8))
for d, c in ((10, "C0"), (50, "C3")):
    s = t[t["d"] == d]
    ax.semilogy(s["Delta"], s["ratio"], "o", color=c, label=f"exact CDE, d={d}")
    ax.semilogy(s["Delta"], s["predicted ratio"], "-", color=c, lw=1)
ax.set_xlabel(r"separation $\Delta$ (Mahalanobis)")
ax.set_ylabel(r"SD$_M$(CDE) / SD$_M$(E)")
ax.set_title(r"lines: $C\,\Delta^{3/2}e^{-\Delta^2/16}/\sqrt{d/2}$", fontsize=9)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(HERE / "cde_gmm_scaling.pdf")
fig.savefig(HERE / "cde_gmm_scaling.png", dpi=160)
