"""Does F = E - lambda S_loc preserve the energy order within a macrostate?

Eq. (9) preserves the within-macrostate energy ordering exactly when S_loc is
constant on each macrostate.  For each domain we measure
  * eta^2: fraction of the variance of S_loc explained by macrostate labels;
  * Kendall tau(E, F) within each macrostate (1 = order fully preserved) and
    the fraction of within-macrostate pairs whose order is reversed;
and, for random mutants (macrostate = one WT plus its mutants), whether the
reorderings help: Spearman correlation of each score with the number of
substitutions k inside each WT family.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.cluster import KMeans

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TOKENS = "-ACDEFGHIKLMNPQRSTVWY"


def stats(domain, macro, E, S, labels, lam):
    F = E - lam * S
    grand = S.mean()
    between = sum((labels == m).sum() * (S[labels == m].mean() - grand) ** 2 for m in np.unique(labels))
    eta2 = between / ((S - grand) ** 2).sum()
    taus, weights = [], []
    for m in np.unique(labels):
        sel = labels == m
        if sel.sum() > 2:
            taus.append(kendalltau(E[sel], F[sel]).statistic)
            weights.append(sel.sum())
    tau = np.average(taus, weights=weights)
    return {"domain": domain, "macrostates": macro, "n macrostates": len(np.unique(labels)),
            "eta^2 of S_loc on macrostates": eta2,
            "within-macrostate Kendall tau(E,F) (weighted mean)": tau,
            "min tau": np.min(taus),
            "fraction of within pairs reordered": (1 - tau) / 2}


def main():
    rows = []
    nat = pd.read_csv(ROOT / "replication/beta_lactamase_dca"
                      "/model_and_cached_files/natural_sequence_scores.csv")
    lam_p = np.polyfit(nat["CDE"], nat["E"], 1)[0]
    index = {t: i for i, t in enumerate(TOKENS)}
    arr = np.array([[index[c] for c in s] for s in nat["seq"]])
    oh = np.zeros((len(arr), arr.shape[1] * 21), dtype=np.float32)
    oh[np.arange(len(arr))[:, None], np.arange(arr.shape[1]) * 21 + arr] = 1
    for k in (10, 50):
        lab = KMeans(k, n_init=10, random_state=0).fit_predict(oh)
        rows.append(stats("Proteins, natural", f"K-means clusters (K={k})",
                          nat["E"].values, nat["CDE"].values, lab, lam_p))

    mut = pd.read_csv(ROOT / "replication/beta_lactamase_dca"
                      "/model_and_cached_files/random_mutant_scores.csv")
    rows.append(stats("Proteins, random mutants", "WT families (3)", mut["E"].values,
                      mut["CDE"].values, mut["seed_target"].values, lam_p))
    fam = []
    for target, g in mut.groupby("seed_target"):
        g = g.assign(F=g["E"] - lam_p * g["CDE"])
        fam.append({"WT family (target E)": target,
                    "Spearman(E, k)": spearmanr(g["E"], g["mutation_distance"]).statistic,
                    "Spearman(F, k)": spearmanr(g["F"], g["mutation_distance"]).statistic,
                    "Spearman(S_loc, k)": spearmanr(g["CDE"], g["mutation_distance"]).statistic})
    fam = pd.DataFrame(fam)
    fam.to_csv(HERE / "mutant_family_ordering.csv", index=False)

    dms = pd.read_csv(ROOT / "replication/beta_lactamase_dca"
                      "/model_and_cached_files/DMS_variant_scores.csv", low_memory=False)
    dms = dms[dms["alignment_ok"].fillna(False)]
    rows.append(stats("Proteins, DMS single mutants", "VIM-2 / NDM-1 backgrounds",
                      dms["raw_energy"].values, dms["CDE"].values, dms["protein"].values, lam_p))

    cif = np.load(ROOT / "replication/cifar10_ddpm/data/cifar10_reference/scores_one_run.npz")
    lam_c = np.polyfit(cif["S_all"], cif["E_all"], 1)[0]
    rows.append(stats("CIFAR-10 reference", "classes", cif["E_all"], cif["S_all"], cif["y_all"], lam_c))

    text = pd.read_csv(ROOT / "analysis/text_ancestral_sampling/tinyllama_many_prompts_scores.csv")
    for sampler in ("ancestral", "truncated"):
        t = text[text["sampler"] == sampler]
        lam_t = np.polyfit(t["S_exact"], t["E_exact"], 1)[0]
        rows.append(stats(f"Text ({sampler})", "prompts (60)", t["E_exact"].values,
                          t["S_exact"].values, t["prompt"].values, lam_t))

    for path, name in ((ROOT / "analysis/gmm_tempered_populations/gmm_summary.csv", "GMM"),
                       (ROOT / "analysis/profile_mixture/profile_summary.csv",
                        "Profile mixture")):
        if path.exists():
            s = pd.read_csv(path)
            print(f"{name}: max within-macrostate sd of S_loc:",
                  s.filter(like="sd").iloc[:, 0].round(4).tolist())
    table = pd.DataFrame(rows)
    table.to_csv(HERE / "intra_macrostate_consistency.csv", index=False)
    pd.set_option("display.width", 250)
    print(table.round(3).to_string())
    print(fam.round(3).to_string())


if __name__ == "__main__":
    main()
