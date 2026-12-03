"""Does F = E - lambda*CDE stay effective when macrostates are unbalanced?

5 separated 10-d Gaussian components with different entropies (analysis 07
geometry). Weights range from balanced to a max/min ratio of 100, with the
broadest components the rarest (the worst case: imbalance and entropy offsets
add up). Natural samples vs corrupted samples (random perturbation of fixed
size, delta = 1.0 per dimension); CDE = sum_i 1/2 log(2 pi e / Lambda_ii) of the
MAP component (exact for separated components). lambda by OLS on naturals.
Pooled AUROC (corrupted = positive) for E, F and the oracle E - <E>_component.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gmm_tempered_populations"))
from gmm_tempered_populations import K_TRUE, Mixture, make_truth, sample_mixture  # noqa: E402

D = 10


def auroc(neg, pos):
    r = rankdata(np.r_[neg, pos])
    return (r[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos))


rows = []
for ratio in (1, 3, 10, 30, 100):
    for seed in range(5):
        rng = np.random.default_rng(seed)
        w = np.geomspace(ratio, 1, K_TRUE)          # component 0 (narrowest) most frequent
        w = w / w.sum()
        _, mu, cov = make_truth(rng, 15.0, w)
        model = Mixture(w, mu, cov)
        cde_k = 0.5 * np.log(2 * np.pi * np.e / np.einsum("kii->ki", model.prec)).sum(1)
        x, _ = sample_mixture(rng, w, mu, cov, 5000)
        xc = x + rng.normal(size=x.shape) * 1.0 / np.sqrt(D) * np.sqrt(D)
        sc = {}
        for tag, pts in (("nat", x), ("cor", xc)):
            k = model.responsibilities(pts).argmax(1)
            sc[tag] = (-model.logp(pts), cde_k[k], k)
        e_n, s_n, k_n = sc["nat"]
        e_c, s_c, k_c = sc["cor"]
        lam = np.polyfit(s_n, e_n, 1)[0]
        mean_k = pd.Series(e_n).groupby(k_n).mean()
        h_n, h_c = model.entropy[k_n], model.entropy[k_c]
        lam_h = np.polyfit(h_n, e_n, 1)[0]
        rows.append({"max/min weight": ratio, "seed": seed, "lambda": lam,
                     "AUROC E": auroc(e_n, e_c),
                     "AUROC F": auroc(e_n - lam * s_n, e_c - lam * s_c),
                     "AUROC F exact entropy": auroc(e_n - lam_h * h_n, e_c - lam_h * h_c),
                     "AUROC oracle": auroc(e_n - mean_k[k_n].values, e_c - mean_k.reindex(k_c).values)})
t = pd.DataFrame(rows)
summary = t.groupby("max/min weight")[["lambda", "AUROC E", "AUROC F", "AUROC F exact entropy", "AUROC oracle"]].agg(["mean", "std"])
t.to_csv(HERE / "gmm_imbalance_F.csv", index=False)
summary.to_csv(HERE / "gmm_imbalance_F_summary.csv")
pd.set_option("display.width", 200)
print(summary.round(3).to_string())
