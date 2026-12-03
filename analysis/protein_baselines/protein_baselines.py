"""Baselines and confounder controls for the beta-lactamase experiments.

1. Table-2 random-mutant task with additional baselines:
   - Delta E relative to the WT / nearest natural background,
   - Delta F relative to the nearest natural background,
   - single-sample typicality |E - <E>| (Nalisnick et al. 2019),
   - LLR and F as in the paper; bootstrap 95% CIs on every AUROC.
2. Gap-content confounder for the E-S_loc correlation.
3. DMS: all 9 VIM-2 and 9 NDM-1 selection conditions, E vs F vs Delta E.

Runs from the cached scores of the protein replication package only.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1] / "replication/beta_lactamase_dca"
CACHE = PKG / "model_and_cached_files"
TOKENS = "-ACDEFGHIKLMNPQRSTVWY"
L, Q = 222, 21
N_BOOT = 1000
RNG = np.random.default_rng(0)


def one_hot(seqs):
    index = {t: i for i, t in enumerate(TOKENS)}
    arr = np.array([[index[c] for c in s] for s in seqs], dtype=np.int64)
    out = np.zeros((len(seqs), L * Q), dtype=np.float32)
    out[np.arange(len(seqs))[:, None], np.arange(L) * Q + arr] = 1.0
    return out


def auroc(neg, pos):
    neg, pos = np.asarray(neg, float), np.asarray(pos, float)
    ranks = rankdata(np.r_[neg, pos])
    return (ranks[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos))


def auroc_ci(neg, pos, n_boot=N_BOOT):
    point = auroc(neg, pos)
    boots = [
        auroc(RNG.choice(neg, len(neg)), RNG.choice(pos, len(pos)))
        for _ in range(n_boot)
    ]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, lo, hi


def nearest_natural(query_oh, natural_oh, natural_E, natural_F, exclude_self=False, k=5):
    """Energy/F of the closest natural sequence(s) by Hamming distance.

    Identical sequences (distance 0) are excluded, so a natural sequence is
    never compared with itself or with an exact duplicate.
    """
    out = {"d_nn": [], "E_nn": [], "F_nn": [], "E_knn": []}
    for start in range(0, len(query_oh), 512):
        ident = query_oh[start : start + 512] @ natural_oh.T
        dist = L - ident
        dist[dist < 0.5] = np.inf
        d_min = dist.min(1)
        for row, dm in zip(dist, d_min):
            ties = np.flatnonzero(row == dm)
            out["d_nn"].append(dm)
            out["E_nn"].append(natural_E[ties].mean())
            out["F_nn"].append(natural_F[ties].mean())
            knn = np.argpartition(row, k)[:k]
            out["E_knn"].append(natural_E[knn].mean())
    return {key: np.asarray(v) for key, v in out.items()}


def main():
    natural = pd.read_csv(CACHE / "natural_sequence_scores.csv")
    mutants = pd.read_csv(CACHE / "random_mutant_scores.csv")
    lam, intercept = np.polyfit(natural["CDE"], natural["E"], 1)
    for frame in (natural, mutants):
        frame["F"] = frame["E"] - lam * frame["CDE"]
        frame["LLR"] = frame["E"] - frame["profile"]
    seq_col = {"natural": "seq", "mutant": "mutant_seq"}
    nat_oh = one_hot(natural[seq_col["natural"]])
    mut_oh = one_hot(mutants[seq_col["mutant"]])

    nn_nat = nearest_natural(nat_oh, nat_oh, natural["E"].values, natural["F"].values)
    nn_mut = nearest_natural(mut_oh, nat_oh, natural["E"].values, natural["F"].values)
    for frame, nn in ((natural, nn_nat), (mutants, nn_mut)):
        frame["d_nn"] = nn["d_nn"]
        frame["dE_nn"] = frame["E"] - nn["E_nn"]
        frame["dF_nn"] = frame["F"] - nn["F_nn"]
        frame["dE_knn5"] = frame["E"] - nn["E_knn"]
        frame["typ_E"] = (frame["E"] - natural["E"].mean()).abs()
        frame["typ_F"] = (frame["F"] - natural["F"].mean()).abs()

    seeds = mutants.drop_duplicates("seed_target")[["seed_target", "seed_seq"]]
    seed_E = {}
    for row in seeds.itertuples():
        match = natural[natural["seq"] == row.seed_seq]
        seed_E[row.seed_target] = float(match["E"].iloc[0])
    mutants["dE_wt"] = mutants["E"] - mutants["seed_target"].map(seed_E)
    mutants["nn_is_wt"] = mutants["d_nn"] == mutants["actual_hamming_distance"]

    scores = {
        "E": "E",
        "LLR": "LLR",
        "F": "F",
        "Typicality |E-<E>|": "typ_E",
        "Typicality |F-<F>|": "typ_F",
        "dE (nearest natural / WT)": "dE_nn",
        "dE (5 nearest naturals)": "dE_knn5",
        "dF (nearest natural / WT)": "dF_nn",
    }
    names = {140.0: "Low-E WT", 200.0: "Medium-E WT", 260.0: "High-E WT"}
    groups = [("k=1", (1, 1)), ("k=2-6", (2, 6)), ("k=7-20", (7, 20))]
    rows = []
    for target, wt_name in names.items():
        for label, (lo, hi) in groups:
            sel = mutants[(mutants["seed_target"] == target)
                          & mutants["mutation_distance"].between(lo, hi)]
            row = {"Reference set": wt_name, "Mutations": label,
                   "n_mut": len(sel), "frac_nn_is_WT": sel["nn_is_wt"].mean()}
            for name, col in scores.items():
                point, low, high = auroc_ci(natural[col].values, sel[col].values)
                row[name] = point
                row[name + " CI"] = f"[{low:.2f}, {high:.2f}]"
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(HERE / "table2_protein_extended_baselines.csv", index=False)
    print(table[["Reference set", "Mutations", "frac_nn_is_WT"] + list(scores)].round(2).to_string())

    # Within-background check: dE relative to the WT among mutants of one WT
    # is a constant shift of E, so its within-WT ranking equals that of E.
    natural["dE_nn_abs"] = natural["dE_nn"].abs()
    print("\nNatural dE_nn: mean %.2f, sd %.2f, IDR %.2f; median NN distance %d"
          % (natural["dE_nn"].mean(), natural["dE_nn"].std(),
             np.subtract(*np.percentile(natural["dE_nn"], [90, 10])),
             np.median(natural["d_nn"])))

    # ------------------------------------------------------------------ gaps
    natural["gap_frac"] = natural["seq"].str.count("-") / L
    r_es = pearsonr(natural["E"], natural["CDE"]).statistic
    r_eg = pearsonr(natural["E"], natural["gap_frac"]).statistic
    r_sg = pearsonr(natural["CDE"], natural["gap_frac"]).statistic
    partial = (r_es - r_eg * r_sg) / np.sqrt((1 - r_eg**2) * (1 - r_sg**2))
    X = np.column_stack([natural["CDE"], natural["gap_frac"], np.ones(len(natural))])
    coef, *_ = np.linalg.lstsq(X, natural["E"], rcond=None)
    r2_both = 1 - np.var(natural["E"] - X @ coef) / np.var(natural["E"])
    conf = [
        {"quantity": "r(E, S_loc)", "value": r_es},
        {"quantity": "r(E, gap fraction)", "value": r_eg},
        {"quantity": "r(S_loc, gap fraction)", "value": r_sg},
        {"quantity": "partial r(E, S_loc | gap fraction)", "value": partial},
        {"quantity": "R2 E ~ S_loc", "value": r_es**2},
        {"quantity": "R2 E ~ gap fraction", "value": r_eg**2},
        {"quantity": "R2 E ~ S_loc + gap fraction", "value": r2_both},
        {"quantity": "lambda (S_loc coefficient, joint fit)", "value": coef[0]},
        {"quantity": "lambda (S_loc only)", "value": lam},
    ]
    for cut in (0.02, 0.05):
        sub = natural[natural["gap_frac"] <= cut]
        sl, _ = np.polyfit(sub["CDE"], sub["E"], 1)
        conf += [
            {"quantity": f"n sequences with gap fraction <= {cut}", "value": len(sub)},
            {"quantity": f"r(E, S_loc) | gap fraction <= {cut}",
             "value": pearsonr(sub["E"], sub["CDE"]).statistic},
            {"quantity": f"lambda | gap fraction <= {cut}", "value": sl},
        ]
    conf = pd.DataFrame(conf)
    conf.to_csv(HERE / "gap_confounder.csv", index=False)
    print("\n" + conf.round(3).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    sc = axes[0].scatter(natural["CDE"], natural["E"], c=natural["gap_frac"], s=4,
                         cmap="viridis", rasterized=True)
    fig.colorbar(sc, ax=axes[0], label="gap fraction")
    axes[0].set_xlabel(r"$S_{loc}$ (CDE)")
    axes[0].set_ylabel("Potts energy E")
    sub = natural[natural["gap_frac"] <= 0.02]
    axes[1].scatter(sub["CDE"], sub["E"], s=4, color="0.3", rasterized=True)
    sl, ic = np.polyfit(sub["CDE"], sub["E"], 1)
    xs = np.linspace(sub["CDE"].min(), sub["CDE"].max(), 10)
    axes[1].plot(xs, sl * xs + ic, "r--")
    axes[1].set_title(f"gap fraction <= 2%: n={len(sub)}, "
                      f"r={pearsonr(sub['E'], sub['CDE']).statistic:.2f}, λ={sl:.2f}",
                      fontsize=9)
    axes[1].set_xlabel(r"$S_{loc}$ (CDE)")
    fig.tight_layout()
    fig.savefig(HERE / "gap_confounder.pdf")
    fig.savefig(HERE / "gap_confounder.png", dpi=160)

    # ------------------------------------------------------------------- DMS
    dms = pd.read_csv(CACHE / "DMS_variant_scores.csv", low_memory=False)
    dms = dms[dms["alignment_ok"].fillna(False)].copy()
    dms["F"] = dms["raw_energy"] - lam * dms["CDE"]
    assays = {
        "VIM": ["2ug/mL_AMP_37C", "16ug/mL_AMP_37C", "128ug/mL_AMP_37C",
                "2ug/mL_AMP_25C", "16ug/mL_AMP_25C", "128ug/mL_AMP_25C",
                "0.5ug/mL_CTX_37C", "4ug/mL_CTX_37C", "0.031ug/mL_MEM_37C"],
        "NDM": ["32.0_AMP_score", "256.0_AMP_score", "512.0_AMP_score",
                "2.0_CTX_score", "16.0_CTX_score", "32.0_CTX_score",
                "0.0625_MEM_score", "0.25_MEM_score", "0.5_MEM_score"],
    }
    wt_E, wt_F = {}, {}
    for protein in ("VIM", "NDM"):
        syn = dms[(dms["protein"] == protein) & (dms["wt"] == dms["mut"])]
        wt_E[protein], wt_F[protein] = syn["raw_energy"].median(), syn["F"].median()
    dms["dE_wt"] = dms["raw_energy"] - dms["protein"].map(wt_E)
    dms["dF_wt"] = dms["F"] - dms["protein"].map(wt_F)

    within = []
    for protein, cols in assays.items():
        sub = dms[dms["protein"] == protein]
        for col in cols:
            s = sub[["raw_energy", "F", col]].dropna()
            within.append({
                "protein": protein, "assay": col, "n": len(s),
                "spearman E": spearmanr(s["raw_energy"], s[col]).statistic,
                "spearman F": spearmanr(s["F"], s[col]).statistic,
                "pearson E": pearsonr(s["raw_energy"], s[col]).statistic,
                "pearson F": pearsonr(s["F"], s[col]).statistic,
            })
    within = pd.DataFrame(within)
    within.to_csv(HERE / "dms_within_background_all_assays.csv", index=False)
    print("\nWithin-background DMS correlations (all assays)\n" + within.round(3).to_string())
    print("mean |rho| E=%.3f F=%.3f" % (within["spearman E"].abs().mean(),
                                         within["spearman F"].abs().mean()))

    pairs = [("AMP low", "2ug/mL_AMP_37C", "32.0_AMP_score"),
             ("AMP mid", "16ug/mL_AMP_37C", "256.0_AMP_score"),
             ("AMP high", "128ug/mL_AMP_37C", "512.0_AMP_score"),
             ("CTX low", "0.5ug/mL_CTX_37C", "2.0_CTX_score"),
             ("CTX mid", "4ug/mL_CTX_37C", "16.0_CTX_score"),
             ("MEM", "0.031ug/mL_MEM_37C", "0.25_MEM_score")]
    pooled = []
    for label, vcol, ncol in pairs:
        parts = []
        for protein, col in (("VIM", vcol), ("NDM", ncol)):
            sub = dms[dms["protein"] == protein][["raw_energy", "F", "dE_wt", "dF_wt", "wt", "mut", col]].dropna()
            syn_fit = sub.loc[sub["wt"] == sub["mut"], col].median()
            sub = sub.assign(fitness=sub[col] - syn_fit)
            parts.append(sub)
        both = pd.concat(parts)
        row = {"condition": label, "VIM assay": vcol, "NDM assay": ncol, "n": len(both)}
        for name, col in (("E", "raw_energy"), ("F", "F"), ("dE_WT", "dE_wt"), ("dF_WT", "dF_wt")):
            row[f"pooled pearson {name}"] = pearsonr(both[col], both["fitness"]).statistic
            row[f"pooled spearman {name}"] = spearmanr(both[col], both["fitness"]).statistic
        pooled.append(row)
    pooled = pd.DataFrame(pooled)
    pooled.to_csv(HERE / "dms_pooled_two_backgrounds.csv", index=False)
    print("\nPooled (VIM-2 + NDM-1) correlations, fitness centred on synonymous variants\n"
          + pooled.drop(columns=["VIM assay", "NDM assay"]).round(3).to_string())
    print("\nWT energies: ", wt_E, " WT F:", wt_F, " lambda", lam)

    natural.drop(columns=["seq"]).to_csv(HERE / "natural_scores_with_nn_baselines.csv", index=False)


if __name__ == "__main__":
    main()
