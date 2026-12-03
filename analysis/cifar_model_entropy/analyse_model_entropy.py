"""Band, OOD and quality analyses with the model-based DDPM local entropy."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
RA = HERE.parent
ROOT = RA.parent / "replication/cifar10_ddpm"
RNG = np.random.default_rng(0)


def auroc(neg, pos):
    r = rankdata(np.r_[neg, pos])
    return (r[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos))


z = np.load(HERE / "ddpm_model_entropy_scores.npz")
jpeg = {k: np.load(ROOT / f"data/{f}/scores_one_run.npz")[s] for k, f, s in
        (("cifar", "cifar10_reference", "S_all"), ("generated", "generated_cifar10", "S_gen"),
         ("svhn", "svhn_ood", "S_svhn"))}
y = np.load(ROOT / "data/cifar10_reference/scores_one_run.npz")["y_all"]
Ec, Sc = z["cifar__E"], z["cifar__S_model"]
lam, ic = np.polyfit(Sc, Ec, 1)
r = np.corrcoef(Sc, Ec)[0, 1]
idr = lambda v: np.subtract(*np.percentile(v, [90, 10]))
band = {
    "r(E, S_model)": r, "lambda (OLS)": lam, "intercept": ic, "mean(E - S_model)/mean(E)": (Ec - Sc).mean() / Ec.mean(),
    "r(S_model, JPEG)": np.corrcoef(Sc, jpeg["cifar"])[0, 1], "r(E, JPEG)": np.corrcoef(Ec, jpeg["cifar"])[0, 1],
    "IDR ratio, lambda fitted": idr(Ec - lam * Sc) / idr(Ec), "IDR ratio, lambda=1": idr(Ec - Sc) / idr(Ec),
    "class-mean SD ratio F/E (lambda=1)": pd.Series(Ec - Sc).groupby(y).mean().std() / pd.Series(Ec).groupby(y).mean().std(),
}
for k in ("generated", "svhn"):
    band[f"mean(E - S_model)/mean(E), {k}"] = (z[f"{k}__E"] - z[f"{k}__S_model"]).mean() / z[f"{k}__E"].mean()
print(pd.Series(band).round(4).to_string())

# OOD: CIFAR-10 (in) vs SVHN (out)
lam_j = np.polyfit(jpeg["cifar"], Ec, 1)[0]
ood = {
    "E (eps-MSE)": (Ec, z["svhn__E"]),
    "S_model alone (-S)": (-Sc, -z["svhn__S_model"]),
    "F = E - S_model (lambda=1, no fit)": (Ec - Sc, z["svhn__E"] - z["svhn__S_model"]),
    "F = E - lambda S_model (fitted)": (Ec - lam * Sc, z["svhn__E"] - lam * z["svhn__S_model"]),
    "F = E - lambda JPEG (paper)": (Ec - lam_j * jpeg["cifar"], z["svhn__E"] - lam_j * jpeg["svhn"]),
}
ood = pd.DataFrame([{"score": k, "AUROC CIFAR vs SVHN": auroc(a, b)} for k, (a, b) in ood.items()])
print(ood.round(3).to_string())

# generated-sample quality (metrics from analysis 04)
q = pd.read_csv(RA / "cifar_quality_metrics/generated_quality_per_image.csv")
Eg, Sg = z["generated__E"], z["generated__S_model"]
cands = {"E": Eg, "F model (lambda=1)": Eg - Sg, "F model (fitted)": Eg - lam * Sg,
         "F JPEG (paper)": Eg - lam_j * jpeg["generated"]}
qrows = []
for k, s in cands.items():
    idx = np.argsort(s)[:204]
    qrows.append({"score": k, "Spearman(score, conf)": spearmanr(s, q["conf"]).statistic,
                  "best 10%: conf": q["conf"].values[idx].mean(),
                  "best 10%: precision": q["in_manifold"].values[idx].mean(),
                  "best 10%: frac plane+ship": np.isin(q["pred"].values[idx], [0, 8]).mean()})
qrows.append({"score": "random", "best 10%: conf": q["conf"].mean(), "best 10%: precision": q["in_manifold"].mean(),
              "best 10%: frac plane+ship": np.isin(q["pred"].values, [0, 8]).mean()})
qual = pd.DataFrame(qrows)
print(qual.round(3).to_string())

pd.Series(band).to_csv(HERE / "band_model_entropy.csv")
ood.to_csv(HERE / "ood_model_entropy.csv", index=False)
qual.to_csv(HERE / "quality_model_entropy.csv", index=False)

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for k, c in (("cifar", "0.4"), ("generated", "#e64b35"), ("svhn", "#3b6fd8")):
    ax[0].scatter(z[f"{k}__S_model"], z[f"{k}__E"], s=2, alpha=0.3, color=c, label=k, rasterized=True)
xs = np.linspace(Sc.min(), Sc.max(), 10)
ax[0].plot(xs, xs, "k-", lw=1, label="E = S_model (λ=1)")
ax[0].plot(xs, lam * xs + ic, "k--", lw=1, label=f"OLS on CIFAR λ={lam:.2f}")
ax[0].set_xlabel("S_model = Σ_t tr Cov[ε|x_t]  (model-expected error)")
ax[0].set_ylabel("E = Σ_t ||ε − ε_θ||²  (actual error)")
ax[0].legend(fontsize=7, markerscale=4)
ax[1].scatter(jpeg["cifar"], Sc, s=2, alpha=0.3, color="0.4", rasterized=True)
ax[1].set_xlabel("JPEG bits")
ax[1].set_ylabel("S_model")
ax[1].set_title(f"r = {np.corrcoef(Sc, jpeg['cifar'])[0, 1]:.2f}", fontsize=9)
fig.tight_layout()
fig.savefig(HERE / "ddpm_model_entropy_band.pdf")
fig.savefig(HERE / "ddpm_model_entropy_band.png", dpi=160)
