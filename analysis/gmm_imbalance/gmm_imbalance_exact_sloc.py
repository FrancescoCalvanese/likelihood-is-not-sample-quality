"""GMM imbalance test with three definitions of S_loc.

Same setup as analysis/gmm_imbalance, but S_loc is computed in three ways:

  cde_component : sum_i 1/2 log(2 pi e / Lambda_k,ii) of the MAP component
                  (what the paper currently uses; exact only inside a separated component)
  cde_mixture   : sum_i h(X_i | x_-i) under the FULL mixture, i.e. the exact
                  context-dependent entropy of the model, by quadrature
  H_component   : 1/2 log det(2 pi e Sigma_k) of the MAP component, i.e. the exact
                  macrostate entropy S_M

Reported: fitted lambda and pooled corruption-detection AUROC for E, for F with each
S_loc, and for the oracle macrostate-centred score E - <E>_M.

Run:  <CM venv python> -I gmm_imbalance_exact_sloc.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import rankdata

RA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RA / "gmm_tempered_populations"))
from gmm_tempered_populations import K_TRUE, Mixture, make_truth, sample_mixture  # noqa: E402

D = 10
N = 4000
SEEDS = 3
RATIOS = (1, 3, 10, 30, 100)
GRID = 801


def auroc(neg, pos):
    r = rankdata(np.r_[neg, pos])
    return (r[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos))


def cde_mixture(model, x, chunk=400):
    """sum_i h(X_i | x_-i) for the full Gaussian mixture, by quadrature."""
    n, d = x.shape
    out = np.zeros(n)
    inv_rest = []
    for i in range(d):
        rest = [j for j in range(d) if j != i]
        inv_rest.append([(np.linalg.inv(model.cov[k][np.ix_(rest, rest)]),
                          np.linalg.slogdet(model.cov[k][np.ix_(rest, rest)])[1])
                         for k in range(model.K)])
    for i in range(d):
        rest = [j for j in range(d) if j != i]
        for s0 in range(0, n, chunk):
            xs = x[s0:s0 + chunk]
            m = len(xs)
            logw = np.empty((model.K, m))
            means = np.empty((model.K, m))
            sds = np.empty(model.K)
            for k in range(model.K):
                P = model.prec[k]
                ic, sld = inv_rest[i][k]
                diff = xs[:, rest] - model.mu[k, rest]
                maha = np.einsum("ni,ij,nj->n", diff, ic, diff)
                logw[k] = np.log(model.w[k]) - 0.5 * (maha + sld)
                means[k] = model.mu[k, i] - (diff @ P[i, rest]) / P[i, i]
                sds[k] = 1 / np.sqrt(P[i, i])
            logw -= logsumexp(logw, axis=0)
            lo = (means - 6 * sds[:, None]).min(0)
            hi = (means + 6 * sds[:, None]).max(0)
            g = lo + (hi - lo) * np.linspace(0, 1, GRID)[:, None]          # GRID x m
            z = (g[None, :, :] - means[:, None, :]) / sds[:, None, None]    # K x GRID x m
            logp = logsumexp(logw[:, None, :] - 0.5 * z ** 2
                             - np.log(sds[:, None, None] * np.sqrt(2 * np.pi)), axis=0)
            p = np.exp(logp)
            out[s0:s0 + m] += -np.trapezoid(p * logp, g, axis=0)
    return out


rows = []
for ratio in RATIOS:
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed)
        w = np.geomspace(ratio, 1, K_TRUE)
        w = w / w.sum()
        _, mu, cov = make_truth(rng, 15.0, w)
        model = Mixture(w, mu, cov)
        cde_k = 0.5 * np.log(2 * np.pi * np.e / np.einsum("kii->ki", model.prec)).sum(1)
        H_k = np.array([0.5 * np.linalg.slogdet(2 * np.pi * np.e * c)[1] for c in model.cov])

        x, _ = sample_mixture(rng, w, mu, cov, N)
        xc = x + rng.normal(size=x.shape)                 # unit-variance corruption
        sc = {}
        for tag, pts in (("nat", x), ("cor", xc)):
            k = model.responsibilities(pts).argmax(1)
            sc[tag] = dict(E=-model.logp(pts), k=k, cde_component=cde_k[k],
                           H_component=H_k[k], cde_mixture=cde_mixture(model, pts))
        n_, c_ = sc["nat"], sc["cor"]
        mean_k = pd.Series(n_["E"]).groupby(n_["k"]).mean()
        row = {"ratio": ratio, "seed": seed, "AUROC E": auroc(n_["E"], c_["E"]),
               "AUROC oracle": auroc(n_["E"] - mean_k[n_["k"]].values,
                                     c_["E"] - mean_k.reindex(c_["k"]).values)}
        for key in ("cde_component", "cde_mixture", "H_component"):
            lam = np.polyfit(n_[key], n_["E"], 1)[0]
            row[f"lambda {key}"] = lam
            row[f"AUROC F {key}"] = auroc(n_["E"] - lam * n_[key], c_["E"] - lam * c_[key])
        # how well each proxy tracks the true macrostate entropy, on uncorrupted samples
        row["r(cde_mixture, H_M)"] = np.corrcoef(n_["cde_mixture"], n_["H_component"])[0, 1]
        row["r(cde_component, H_M)"] = np.corrcoef(n_["cde_component"], n_["H_component"])[0, 1]
        rows.append(row)
        print("done ratio", ratio, "seed", seed, flush=True)

t = pd.DataFrame(rows)
out = Path(__file__).resolve().parent
t.to_csv(out / "gmm_imbalance_exact_sloc.csv", index=False)
summary = t.groupby("ratio").mean(numeric_only=True).drop(columns="seed")
summary.to_csv(out / "gmm_imbalance_exact_sloc_summary.csv")
pd.set_option("display.width", 250)
print(summary.round(3).to_string())
