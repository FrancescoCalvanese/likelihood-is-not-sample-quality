"""How much does the CDE vary inside a macrostate, compared with the energy?

1. GMM (analysis 07 settings): the continuous CDE  sum_i h(x_i | x_-i), computed
   exactly for the *mixture* conditional (a 1-D Gaussian mixture per site,
   entropy by quadrature), for separated and overlapping components.
2. Real models: within-macrostate SD of lambda*S_loc vs SD of E.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.cluster import KMeans

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "analysis/gmm_tempered_populations"))
from gmm_tempered_populations import K_TRUE, Mixture, make_truth, sample_mixture  # noqa: E402

GRID = np.linspace(-12, 12, 1601)


def cde_mixture(model, x):
    """sum_i h(x_i | x_-i) for a Gaussian mixture, exact conditional mixtures."""
    n, d = x.shape
    out = np.zeros(n)
    for i in range(d):
        rest = [j for j in range(d) if j != i]
        logw, means, sds = [], [], []
        for k in range(model.K):
            P = model.prec[k]
            cov_rest = model.cov[k][np.ix_(rest, rest)]
            diff = x[:, rest] - model.mu[k, rest]
            maha = np.einsum("ni,ij,nj->n", diff, np.linalg.inv(cov_rest), diff)
            logw.append(np.log(model.w[k]) - 0.5 * (maha + np.linalg.slogdet(cov_rest)[1]))
            means.append(model.mu[k, i] - (diff @ P[i, rest]) / P[i, i])
            sds.append(np.full(n, 1 / np.sqrt(P[i, i])))
        logw = np.array(logw); logw -= logsumexp(logw, 0)
        means, sds = np.array(means), np.array(sds)
        for s in range(n):
            g = means[:, s].mean() + GRID * sds[:, s].max() / 2
            logp = logsumexp(logw[:, s, None] - 0.5 * ((g - means[:, s, None]) / sds[:, s, None]) ** 2
                             - np.log(sds[:, s, None] * np.sqrt(2 * np.pi)), 0)
            p = np.exp(logp)
            out[s] += -np.trapezoid(p * logp, g)
    return out


rows = []
for name, radius, seed in (("GMM separated", 15.0, 1), ("GMM overlapping", 3.0, 3)):
    rng = np.random.default_rng(seed)
    w, mu, cov = make_truth(rng, radius, np.full(K_TRUE, 1 / K_TRUE))
    model = Mixture(w, mu, cov)
    x, _ = sample_mixture(rng, w, mu, cov, 1500)
    lab = model.responsibilities(x).argmax(1)
    e, s = -model.logp(x), cde_mixture(model, x)
    sd_s = np.mean([s[lab == k].std() for k in range(model.K)])
    sd_e = np.mean([e[lab == k].std() for k in range(model.K)])
    rows.append({"system": name, "macrostates": "mixture components", "mean within SD(S_loc)": sd_s,
                 "mean within SD(E)": sd_e, "ratio SD(lambda S)/SD(E), lambda=1": sd_s / sd_e,
                 "between-macrostate range of S_loc": np.ptp([s[lab == k].mean() for k in range(model.K)])})

nat = pd.read_csv(ROOT / "replication/beta_lactamase_dca/model_and_cached_files/natural_sequence_scores.csv")
lam = np.polyfit(nat["CDE"], nat["E"], 1)[0]
tok = "-ACDEFGHIKLMNPQRSTVWY"; idx = {t: i for i, t in enumerate(tok)}
arr = np.array([[idx[c] for c in q] for q in nat["seq"]])
oh = np.zeros((len(arr), arr.shape[1] * 21), np.float32)
oh[np.arange(len(arr))[:, None], np.arange(arr.shape[1]) * 21 + arr] = 1
for K in (10, 50):
    lab = KMeans(K, n_init=10, random_state=0).fit_predict(oh)
    g = nat.assign(lab=lab).groupby("lab")
    sd_s, sd_e = (lam * g["CDE"].std()).mean(), g["E"].std().mean()
    rows.append({"system": "Potts/DCA natural sequences", "macrostates": f"K-means clusters K={K}",
                 "mean within SD(S_loc)": g["CDE"].std().mean(), "mean within SD(E)": sd_e,
                 "ratio SD(lambda S)/SD(E), lambda=1": sd_s / sd_e,
                 "between-macrostate range of S_loc": np.ptp(g["CDE"].mean())})
mut = pd.read_csv(ROOT / "replication/beta_lactamase_dca/model_and_cached_files/random_mutant_scores.csv")
g = mut.groupby("seed_target")
rows.append({"system": "Potts/DCA random mutants", "macrostates": "WT families",
             "mean within SD(S_loc)": g["CDE"].std().mean(), "mean within SD(E)": g["E"].std().mean(),
             "ratio SD(lambda S)/SD(E), lambda=1": (lam * g["CDE"].std()).mean() / g["E"].std().mean(),
             "between-macrostate range of S_loc": np.ptp(g["CDE"].mean())})
text = pd.read_csv(ROOT / "analysis/text_ancestral_sampling/tinyllama_many_prompts_scores.csv")
t = text[text["sampler"] == "ancestral"]; g = t.groupby("prompt")
rows.append({"system": "TinyLlama ancestral", "macrostates": "prompts",
             "mean within SD(S_loc)": g["S_exact"].std().mean(), "mean within SD(E)": g["E_exact"].std().mean(),
             "ratio SD(lambda S)/SD(E), lambda=1": (1.0 * g["S_exact"].std()).mean() / g["E_exact"].std().mean(),
             "between-macrostate range of S_loc": np.ptp(g["S_exact"].mean())})
out = pd.DataFrame(rows)
out.to_csv(HERE / "cde_within_macrostate.csv", index=False)
pd.set_option("display.width", 250)
print(out.round(3).to_string())
