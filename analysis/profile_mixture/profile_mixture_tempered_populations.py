"""Falsifiable prediction of macrostate populations under tempering:
mixture of profile (independent-site) models on the beta-lactamase MSA.

1. K-means on one-hot sequences (K = 2..20) selects the number of profiles
   (silhouette maximum; inertia elbow reported).
2. A K-component mixture of profile models is fitted by EM (K-means init).
   Macrostate k = profile component k.  For a separated mixture of profiles
   the context-dependent entropy CDE(x) = sum_i H(x_i | x_-i) is exactly the
   component entropy H(q_k) = sum_i H(q_ki): Eq. (9) with lambda = 1 then
   coincides with the exact macrostate score (Eq. 8).
3. At T = 1: exact samples, E = -log p, CDE, band fit.
4. Predictions of macrostate populations of p^(1/T) from T = 1 data only:
     P0  no shift
     P1  Eq. 10 band:          -<E>_k / T + lambda <CDE>_k
     P2  Eq. 10 energies only: log pi_k(1) - (1/T - 1) <E>_k
     P3  P2 + second cumulant: + (1/T - 1)^2 Var_k(E) / 2
   compared with exact populations (SNIS with tempered-profile proposals).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.special import logsumexp
from scipy.stats import kendalltau
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1] / "replication/beta_lactamase_dca"
TOKENS = "-ACDEFGHIKLMNPQRSTVWY"
Q = 21
PSEUDOCOUNT = 0.02
TEMPS = [1.5, 1.25, 1.1, 1.05, 1.02, 1.0, 0.98, 0.95, 0.92, 0.9, 0.85, 0.8, 0.7, 0.5]
torch.set_default_dtype(torch.float64)


def read_alignment():
    seqs, cur = [], []
    for line in open(PKG / "natural_sequence_alignment/B1_beta_lactamase_training_alignment.fasta"):
        line = line.strip()
        if line.startswith(">"):
            if cur:
                seqs.append("".join(cur).upper())
            cur = []
        elif line:
            cur.append(line)
    seqs.append("".join(cur).upper())
    index = {t: i for i, t in enumerate(TOKENS)}
    return np.array([[index[c] for c in s] for s in seqs if set(s) <= set(TOKENS)])


def one_hot(x):
    n, length = x.shape
    out = np.zeros((n, length * Q), dtype=np.float32)
    out[np.arange(n)[:, None], np.arange(length) * Q + x] = 1
    return out


class ProfileMixture:
    def __init__(self, log_pi, log_q):
        self.log_pi = torch.as_tensor(log_pi)   # (K,)
        self.log_q = torch.as_tensor(log_q)     # (K, L, Q)
        self.K, self.L, _ = self.log_q.shape
        q = self.log_q.exp()
        self.site_entropy = -(q * self.log_q).sum(-1)       # (K, L)
        self.entropy = self.site_entropy.sum(-1)            # H(q_k)

    def comp_loglik(self, x):
        x = torch.as_tensor(x)
        return self.log_q[:, torch.arange(self.L)[None, :], x]   # (K, N, L)

    def joint(self, x, batch=5000):
        return torch.cat([self.log_pi[:, None] + self.comp_loglik(x[s:s + batch]).sum(-1)
                          for s in range(0, len(x), batch)], 1)  # (K, N)

    def logp(self, x):
        return torch.logsumexp(self.joint(x), 0)

    def responsibilities(self, x):
        j = self.joint(x)
        return (j - torch.logsumexp(j, 0, keepdim=True)).exp()

    def cde(self, x, batch=500):
        """sum_i H(p(x_i | x_-i)) for the mixture, exactly."""
        out = []
        for s in range(0, len(x), batch):
            xb = torch.as_tensor(x[s:s + batch])
            site = self.comp_loglik(xb)                                  # (K, N, L)
            total = self.log_pi[:, None] + site.sum(-1)                  # (K, N)
            loo = total[:, :, None] - site                               # (K, N, L)
            r = (loo - torch.logsumexp(loo, 0, keepdim=True)).exp()      # (K, N, L)
            cond = torch.einsum("knl,klb->nlb", r, self.log_q.exp())
            out.append(-(cond * torch.log(cond.clamp_min(1e-300))).sum((-1, -2)))
        return torch.cat(out).numpy()

    def sample(self, n, rng, beta=1.0, comp_weights=None):
        logq = beta * self.log_q
        logq = logq - torch.logsumexp(logq, -1, keepdim=True)
        w = np.exp(self.log_pi.numpy()) if comp_weights is None else comp_weights
        labels = rng.choice(self.K, n, p=w / w.sum())
        cum = logq.exp().cumsum(-1).numpy()
        u = rng.random((n, self.L, 1))
        x = (u > cum[labels]).sum(-1).clip(max=Q - 1)
        return x, labels, logq


def fit_em(x, labels0, K, n_iter=200):
    n, length = x.shape
    oh = one_hot(x).reshape(n, length, Q).astype(np.float64)
    resp = np.eye(K)[labels0]
    prev = -np.inf
    for it in range(n_iter):
        nk = resp.sum(0)
        counts = np.einsum("nk,nlb->klb", resp, oh)
        freq = counts / nk[:, None, None]
        q = (1 - PSEUDOCOUNT) * freq + PSEUDOCOUNT / Q
        log_pi, log_q = np.log(nk / n), np.log(q)
        model = ProfileMixture(log_pi, log_q)
        joint = model.joint(x).numpy()
        ll = logsumexp(joint, 0).sum()
        resp = np.exp(joint - logsumexp(joint, 0, keepdims=True)).T
        if ll - prev < 1e-6 * abs(ll):
            break
        prev = ll
    return model, ll, it


def analyse(x, labels0, K, tag, rng, sel=None):
    model, ll, iters = fit_em(x, labels0, K)
    pi = np.exp(model.log_pi.numpy())
    resp_nat = model.responsibilities(x).numpy()
    print(f"\n=== K={K}: EM {iters} it; logL={ll:.1f}; weights={np.round(pi, 3)}")
    print("component entropies H(q_k):", np.round(model.entropy.numpy(), 1))
    print("naturals with max responsibility > 0.99: %.3f" % (resp_nat.max(0) > 0.99).mean())

    # T = 1 samples and band
    x1, _, _ = model.sample(20_000, rng)
    e1 = -model.logp(x1).numpy()
    s1 = model.cde(x1)
    lab1 = model.responsibilities(x1).numpy().argmax(0)
    lam, ic = np.polyfit(s1, e1, 1)
    r = np.corrcoef(s1, e1)[0, 1]
    e_nat, s_nat = -model.logp(x).numpy(), model.cde(x)
    lam_nat, _ = np.polyfit(s_nat, e_nat, 1)
    r_nat = np.corrcoef(s_nat, e_nat)[0, 1]
    pi1 = np.bincount(lab1, minlength=K) / len(lab1)
    e_k = np.array([e1[lab1 == k].mean() for k in range(K)])
    v_k = np.array([e1[lab1 == k].var() for k in range(K)])
    s_k = np.array([s1[lab1 == k].mean() for k in range(K)])
    sd_s_k = np.array([s1[lab1 == k].std() for k in range(K)])

    # intra-macrostate ordering: E vs F = E - lambda CDE
    f1 = e1 - lam * s1
    taus = [kendalltau(e1[lab1 == k], f1[lab1 == k]).statistic for k in range(K)]
    pd.DataFrame({
        "component": range(K), "weight": pi, "H(q_k)": model.entropy.numpy(),
        "mean E (T=1)": e_k, "var E (T=1)": v_k, "mean CDE (T=1)": s_k,
        "sd CDE within component": sd_s_k, "E_k - H_k": e_k - model.entropy.numpy(),
        "-log pi_k": -np.log(pi), "Kendall tau(E,F) within component": taus,
    }).to_csv(HERE / f"profile_components_{tag}.csv", index=False)

    # tempered populations
    rows = []
    for T in TEMPS:
        beta = 1 / T
        logz = torch.logsumexp(beta * model.log_q, -1).sum(-1).numpy()
        logw = beta * model.log_pi.numpy() + logz
        w = np.exp(logw - logsumexp(logw))
        xs, _, logq_beta = model.sample(50_000, rng, beta=beta, comp_weights=w)
        prop = ProfileMixture(np.log(w), logq_beta.numpy())
        log_iw = beta * model.logp(xs).numpy() - prop.logp(xs).numpy()
        iw = np.exp(log_iw - log_iw.max())
        iw /= iw.sum()
        lab = model.responsibilities(xs).numpy().argmax(0)
        obs = np.bincount(lab, weights=iw, minlength=K)
        ess = 1 / np.sum(iw**2)
        preds = {
            "P0 no shift": np.log(pi1),
            "P1 Eq.10 band": -beta * e_k + lam * s_k,
            "P2 Eq.10 energies only": np.log(pi1) - (beta - 1) * e_k,
            "P3 Eq.10 + 2nd cumulant": np.log(pi1) - (beta - 1) * e_k + 0.5 * (beta - 1) ** 2 * v_k,
        }
        for k in range(K):
            row = {"T": T, "component": k, "observed": obs[k], "ESS": ess}
            for name, lp in preds.items():
                row[name] = np.exp(lp - logsumexp(lp))[k]
            rows.append(row)
    pops = pd.DataFrame(rows)
    pops.to_csv(HERE / f"profile_tempered_populations_{tag}.csv", index=False)
    names = ["P0 no shift", "P1 Eq.10 band", "P2 Eq.10 energies only", "P3 Eq.10 + 2nd cumulant"]
    tv = pops.groupby("T").apply(
        lambda g: pd.Series({p: 0.5 * np.abs(g[p] - g["observed"]).sum() for p in names}
                            | {"ESS": g["ESS"].iloc[0]}),
        include_groups=False)
    tv.to_csv(HERE / f"profile_tv_distance_{tag}.csv")
    print("TV distance predicted vs exact\n" + tv.round(4).to_string())
    summary = {
        "K": K, "band r (samples)": r, "band lambda (samples)": lam, "band intercept (samples)": ic,
        "band r (naturals)": r_nat, "band lambda (naturals)": lam_nat,
        "max sd CDE within component": sd_s_k.max(),
        "min Kendall tau(E,F) within component": min(taus),
        "entropy range (nats)": np.ptp(model.entropy.numpy()),
        "frac naturals hard-assigned": (resp_nat.max(0) > 0.99).mean(),
    }
    for p in names:
        summary[f"max TV {p}"] = tv[p].max()
        summary[f"mean TV {p}"] = tv[p].mean()

    if sel is not None:
        fig, axes = plt.subplots(1, 4, figsize=(17, 3.9))
        axes[0].plot(sel["K"], sel["silhouette"], "o-")
        axes[0].axvline(K, color="r", ls="--")
        axes[0].set_xlabel("K (K-means)")
        axes[0].set_ylabel("silhouette")
        ax2 = axes[0].twinx()
        ax2.plot(sel["K"], sel["inertia"], "s:", color="0.5", ms=3)
        ax2.set_ylabel("inertia", color="0.5")
        idx = rng.choice(len(e1), 5000, replace=False)
        axes[1].scatter(s1[idx], e1[idx], c=lab1[idx], cmap="tab20", s=3, rasterized=True)
        xs_ = np.linspace(s1.min(), s1.max(), 10)
        axes[1].plot(xs_, lam * xs_ + ic, "k--", lw=1)
        axes[1].set_title(f"model samples T=1: r={r:.3f}, λ={lam:.3f}", fontsize=9)
        axes[1].set_xlabel("CDE (nats)")
        axes[1].set_ylabel(r"$E=-\log p$ (nats)")
        axes[2].scatter(s_nat, e_nat, c=resp_nat.argmax(0), cmap="tab20", s=3, rasterized=True)
        axes[2].set_title(f"natural sequences: r={r_nat:.3f}, λ={lam_nat:.3f}", fontsize=9)
        axes[2].set_xlabel("CDE (nats)")
        colors = plt.cm.tab20(np.arange(K) % 20)
        for k in range(K):
            g = pops[pops["component"] == k].sort_values("T")
            axes[3].plot(g["T"], g["observed"], "o", color=colors[k], ms=4)
            axes[3].plot(g["T"], g["P3 Eq.10 + 2nd cumulant"], "-", color=colors[k], lw=1.2)
        axes[3].set_yscale("log")
        axes[3].set_ylim(1e-3, 1.2)
        axes[3].set_xlabel("sampling temperature T")
        axes[3].set_ylabel("component population")
        axes[3].set_title(f"K={K}: dots exact; lines Eq.10 + 2nd cumulant", fontsize=8)
        fig.tight_layout()
        fig.savefig(HERE / "profile_mixture_tempered_populations.pdf")
        fig.savefig(HERE / "profile_mixture_tempered_populations.png", dpi=160)
    return summary


def main():
    rng = np.random.default_rng(0)
    x = read_alignment()
    oh = one_hot(x)
    print(f"alignment: {x.shape[0]} sequences, L={x.shape[1]}")

    # number of profiles from K-means: global silhouette maximum; the
    # silhouette is fairly flat, so K = 3 and 10 are robustness checks
    sel_rows, labels = [], {}
    for k in range(2, 21):
        km = KMeans(k, n_init=10, random_state=0).fit(oh)
        labels[k] = km.labels_
        sil = silhouette_score(oh, km.labels_, sample_size=4000, random_state=0)
        sel_rows.append({"K": k, "inertia": km.inertia_, "silhouette": sil})
    sel = pd.DataFrame(sel_rows)
    sel.to_csv(HERE / "kmeans_model_selection.csv", index=False)
    sil = sel["silhouette"].to_numpy()
    local_max = [int(sel["K"][i]) for i in range(1, len(sil) - 1) if sil[i] > sil[i - 1] and sil[i] > sil[i + 1]]
    k_global = int(sel.loc[sel["silhouette"].idxmax(), "K"])
    k_main = k_global
    print(sel.round(4).to_string())
    print("silhouette local maxima:", local_max, "global:", k_global, "-> main K =", k_main)

    summaries = [analyse(x, labels[k_main], k_main, f"K{k_main}", rng, sel=sel)]
    for k in sorted({3, 10} - {k_main}):
        summaries.append(analyse(x, labels[k], k, f"K{k}", rng))
    summary = pd.DataFrame(summaries)
    summary.to_csv(HERE / "profile_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(summary.round(4).T.to_string())


if __name__ == "__main__":
    main()
