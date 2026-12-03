"""Falsifiable prediction of macrostate populations under tempering: GMM.

Data are drawn from a ground-truth d-dimensional Gaussian mixture whose
components have equal (or unequal) weights but different entropies.  A GMM is
then *fitted* to the data (K chosen by BIC); everything below concerns the
fitted model p.

At T = 1 we draw samples, compute E = -log p(x) and the pointwise Laplace
local entropy S_loc(x) = 1/2 log det(2 pi e H(x)^-1), H = -grad^2 log p, fit
the band E = lambda S_loc + C, and record per-macrostate means.  From these
T = 1 quantities only, Eq. (10) predicts the macrostate populations of
p_T ∝ p^(1/T):

  P1 (Eq. 10, band-based):   log pi_k(T) = -<E>_k / T + lambda <S_loc>_k + c
  P2 (Eq. 10, energies only): log pi_k(T) = log pi_k(1) - (1/T - 1) <E>_k + c
  P0 (no entropy effect):    pi_k(T) = pi_k(1)

The observed populations at T are computed exactly (self-normalised
importance sampling with tempered-component proposals; ESS reported).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import ortho_group
from sklearn.mixture import GaussianMixture

HERE = Path(__file__).resolve().parent
TEMPS = [1.5, 1.25, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
D = 10
K_TRUE = 5
SCALES = np.array([0.7, 0.85, 1.0, 1.15, 1.3])


def make_truth(rng, radius, weights):
    means = rng.normal(size=(K_TRUE, D))
    means *= radius / np.linalg.norm(means, axis=1, keepdims=True)
    covs = []
    for s in SCALES:
        rot = ortho_group.rvs(D, random_state=rng)
        eig = s**2 * np.exp(rng.uniform(-0.4, 0.4, D))
        covs.append(rot @ np.diag(eig) @ rot.T)
    return np.asarray(weights), means, np.asarray(covs)


def sample_mixture(rng, weights, means, covs, n):
    labels = rng.choice(len(weights), n, p=weights)
    chol = np.linalg.cholesky(covs)
    z = rng.normal(size=(n, D))
    return means[labels] + np.einsum("nij,nj->ni", chol[labels], z), labels


class Mixture:
    def __init__(self, weights, means, covs):
        self.w, self.mu, self.cov = weights, means, covs
        self.prec = np.linalg.inv(covs)
        self.logdet = np.linalg.slogdet(covs)[1]
        self.K = len(weights)
        self.entropy = 0.5 * (D * np.log(2 * np.pi * np.e) + self.logdet)

    def comp_logpdf(self, x):
        diff = x[:, None, :] - self.mu[None]
        maha = np.einsum("nki,kij,nkj->nk", diff, self.prec, diff)
        return -0.5 * (maha + self.logdet[None] + D * np.log(2 * np.pi))

    def logp(self, x):
        return logsumexp(np.log(self.w)[None] + self.comp_logpdf(x), axis=1)

    def responsibilities(self, x):
        a = np.log(self.w)[None] + self.comp_logpdf(x)
        return np.exp(a - logsumexp(a, axis=1, keepdims=True))

    def laplace_entropy(self, x):
        """1/2 log det(2 pi e H^-1), H = -Hessian of log p (exact for a GMM)."""
        r = self.responsibilities(x)
        diff = x[:, None, :] - self.mu[None]
        g = -np.einsum("kij,nkj->nki", self.prec, diff)          # grad log N_k
        gbar = np.einsum("nk,nki->ni", r, g)
        hess = (np.einsum("nk,kij->nij", r, -self.prec)
                + np.einsum("nk,nki,nkj->nij", r, g, g)
                - np.einsum("ni,nj->nij", gbar, gbar))
        eig = np.linalg.eigvalsh(-hess)
        eig = np.clip(eig, 1e-6, None)
        return 0.5 * (D * np.log(2 * np.pi * np.e) - np.log(eig).sum(1))


def tempered_populations(model, beta, rng, n=200_000):
    """Exact macrostate populations of p^beta via SNIS."""
    logw = beta * np.log(model.w) + 0.5 * (1 - beta) * model.logdet
    w = np.exp(logw - logsumexp(logw))
    proposal = Mixture(w, model.mu, model.cov / beta)
    x, _ = sample_mixture(rng, w, model.mu, model.cov / beta, n)
    log_iw = beta * model.logp(x) - proposal.logp(x)
    iw = np.exp(log_iw - log_iw.max())
    iw /= iw.sum()
    labels = model.responsibilities(x).argmax(1)
    pops = np.bincount(labels, weights=iw, minlength=model.K)
    return pops, 1.0 / np.sum(iw**2)


def run_setting(name, radius, weights, seed):
    rng = np.random.default_rng(seed)
    truth = make_truth(rng, radius, weights)
    data, _ = sample_mixture(rng, *truth, 20_000)
    bics = {}
    fits = {}
    for k in range(1, 10):
        gm = GaussianMixture(k, covariance_type="full", n_init=3, random_state=seed).fit(data)
        bics[k], fits[k] = gm.bic(data), gm
    k_best = min(bics, key=bics.get)
    gm = fits[k_best]
    model = Mixture(gm.weights_, gm.means_, gm.covariances_)

    x1, _ = sample_mixture(rng, model.w, model.mu, model.cov, 20_000)
    energy = -model.logp(x1)
    s_loc = model.laplace_entropy(x1)
    label = model.responsibilities(x1).argmax(1)
    lam, intercept = np.polyfit(s_loc, energy, 1)
    r = np.corrcoef(s_loc, energy)[0, 1]
    pi1 = np.bincount(label, minlength=model.K) / len(label)
    e_k = np.array([energy[label == k].mean() for k in range(model.K)])
    s_k = np.array([s_loc[label == k].mean() for k in range(model.K)])
    within_sd = np.array([s_loc[label == k].std() for k in range(model.K)])

    rows = []
    for T in TEMPS:
        beta = 1 / T
        obs, ess = tempered_populations(model, beta, rng)
        p1 = -beta * e_k + lam * s_k
        p2 = np.log(pi1) - (beta - 1) * e_k
        preds = {"P0 (no shift)": pi1,
                 "P1 Eq.10 band (E_k, lambda S_k)": np.exp(p1 - logsumexp(p1)),
                 "P2 Eq.10 energies only": np.exp(p2 - logsumexp(p2))}
        for k in range(model.K):
            row = {"setting": name, "T": T, "macrostate": k,
                   "H(q_k)": model.entropy[k], "weight": model.w[k],
                   "observed": obs[k], "ESS": ess}
            row.update({p: v[k] for p, v in preds.items()})
            rows.append(row)
    pops = pd.DataFrame(rows)
    summary = {
        "setting": name, "radius": radius, "true K": K_TRUE, "BIC K": k_best,
        "band r": r, "band lambda": lam, "band intercept": intercept,
        "log K": np.log(model.K),
        "max within-macrostate sd of S_loc": within_sd.max(),
        "range of macrostate entropies": np.ptp(model.entropy),
    }
    for pred in ("P0 (no shift)", "P1 Eq.10 band (E_k, lambda S_k)", "P2 Eq.10 energies only"):
        tv = pops.groupby("T").apply(lambda g: 0.5 * np.abs(g[pred] - g["observed"]).sum(),
                                     include_groups=False)
        summary[f"max TV {pred}"] = tv.max()
        summary[f"TV at T=0.5 {pred}"] = tv.loc[0.5]
    return pops, summary, (s_loc, energy, label, lam, intercept, model)


def main():
    settings = [
        ("separated, balanced", 15.0, np.full(K_TRUE, 1 / K_TRUE), 1),
        ("separated, unbalanced", 15.0, np.array([0.30, 0.25, 0.20, 0.15, 0.10]), 2),
        ("overlapping, balanced", 3.0, np.full(K_TRUE, 1 / K_TRUE), 3),
    ]
    all_pops, summaries, extras = [], [], {}
    for name, radius, weights, seed in settings:
        pops, summary, extra = run_setting(name, radius, weights, seed)
        all_pops.append(pops)
        summaries.append(summary)
        extras[name] = (pops, extra)
    pops = pd.concat(all_pops)
    summary = pd.DataFrame(summaries)
    pops.to_csv(HERE / "gmm_tempered_populations.csv", index=False)
    summary.to_csv(HERE / "gmm_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(summary.round(4).T.to_string())

    fig, axes = plt.subplots(2, len(settings), figsize=(4.2 * len(settings), 7.4))
    for col, (name, (pops_s, (s_loc, energy, label, lam, ic, model))) in enumerate(extras.items()):
        ax = axes[0, col]
        idx = np.random.default_rng(0).choice(len(energy), 4000, replace=False)
        ax.scatter(s_loc[idx], energy[idx], c=label[idx], s=3, cmap="tab10", rasterized=True)
        xs = np.linspace(s_loc.min(), s_loc.max(), 10)
        ax.plot(xs, lam * xs + ic, "k--", lw=1)
        ax.plot(xs, xs + np.log(model.K), color="red", lw=0.8, alpha=0.7)
        ax.set_title(f"{name}\nfit λ={lam:.3f} (black); λ=1, C=log K (red)", fontsize=9)
        ax.set_xlabel(r"$S_{loc}$ (Laplace)")
        ax.set_ylabel(r"$E=-\log p$")
        ax = axes[1, col]
        colors = plt.cm.tab10(np.arange(model.K))
        for k in range(model.K):
            g = pops_s[pops_s["macrostate"] == k].sort_values("T")
            ax.plot(g["T"], g["observed"], "o", color=colors[k], ms=5)
            ax.plot(g["T"], g["P2 Eq.10 energies only"], "-", color=colors[k], lw=1.2)
            ax.plot(g["T"], g["P1 Eq.10 band (E_k, lambda S_k)"], "--", color=colors[k], lw=0.8)
            ax.plot(g["T"], g["P0 (no shift)"], ":", color=colors[k], lw=0.8)
        ax.set_xlabel("sampling temperature T")
        ax.set_ylabel("macrostate population")
        ax.set_title("dots exact; solid Eq.10 (T=1 energies); dashed Eq.10 (band); dotted no shift", fontsize=7)
    fig.tight_layout()
    fig.savefig(HERE / "gmm_tempered_populations.pdf")
    fig.savefig(HERE / "gmm_tempered_populations.png", dpi=160)


if __name__ == "__main__":
    main()
