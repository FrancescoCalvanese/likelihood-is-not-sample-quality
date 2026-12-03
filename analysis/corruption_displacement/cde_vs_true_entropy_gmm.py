"""Correlation between the pointwise CDE and the true macrostate entropy S_M
(entropy of the MAP Gaussian component) in the 5-component, 10-d GMMs of
analysis 07.  Exact mixture conditionals, Gauss-Hermite quadrature."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gmm_tempered_populations"))
from gmm_tempered_populations import K_TRUE, Mixture, make_truth, sample_mixture  # noqa: E402

T_GH, W_GH = np.polynomial.hermite.hermgauss(60)


def mix1d_entropy(logw, means, sds):
    nodes = means[:, :, None] + np.sqrt(2) * sds[:, :, None] * T_GH
    z = (nodes[..., None] - means[:, None, None, :]) / sds[:, None, None, :]
    lp = logsumexp(logw[:, None, None, :] - 0.5 * z**2 - np.log(sds[:, None, None, :] * np.sqrt(2 * np.pi)), -1)
    return (np.exp(logw) * (-(lp * W_GH).sum(-1) / np.sqrt(np.pi))).sum(1)


def cde(model, x):
    n, d = x.shape
    out = np.zeros(n)
    for i in range(d):
        rest = [j for j in range(d) if j != i]
        lw, mu, sd = [], [], []
        for k in range(model.K):
            P = model.prec[k]
            C = model.cov[k][np.ix_(rest, rest)]
            diff = x[:, rest] - model.mu[k, rest]
            lw.append(np.log(model.w[k]) - 0.5 * (np.einsum("ni,ij,nj->n", diff, np.linalg.inv(C), diff)
                                                  + np.linalg.slogdet(C)[1]))
            mu.append(model.mu[k, i] - diff @ P[i, rest] / P[i, i])
            sd.append(np.full(n, 1 / np.sqrt(P[i, i])))
        lw = np.array(lw).T
        out += mix1d_entropy(lw - logsumexp(lw, 1, keepdims=True), np.array(mu).T, np.array(sd).T)
    return out


rows = []
for name, radius, seed in (("separated", 15.0, 1), ("overlapping", 3.0, 3)):
    rng = np.random.default_rng(seed)
    w, m, c = make_truth(rng, radius, np.full(K_TRUE, 1 / K_TRUE))
    model = Mixture(w, m, c)
    x, _ = sample_mixture(rng, w, m, c, 3000)
    s_m = model.entropy[model.responsibilities(x).argmax(1)]
    s = cde(model, x)
    rows.append({"GMM": name, "r(CDE, S_M)": np.corrcoef(s, s_m)[0, 1],
                 "slope (CDE vs S_M)": np.polyfit(s_m, s, 1)[0]})
out = pd.DataFrame(rows)
out.to_csv(HERE / "cde_vs_true_entropy_gmm.csv", index=False)
print(out.round(3).to_string())
