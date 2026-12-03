"""Variance reduction beyond the ordinary-least-squares identity.

For every domain we report
  * r and the mechanical expectation sqrt(1 - r^2) for IDR(F)/IDR(E);
  * the same ratio with lambda fitted on a random half and evaluated on the
    other half (200 splits);
  * a leave-one-macrostate-out test: lambda is fitted without macrostate m
    and applied to m; we compare the spread of macrostate means of E and F
    (between-macrostate) with the within-macrostate spread.  If the band is
    a between-macrostate effect, the between ratio is much smaller than the
    within ratio, which OLS alone does not impose;
  * text only: lambda = 1 fixed in advance (ancestral sampling).
Macrostates: CIFAR-10 classes, TinyLlama prompts, K-means clusters (K=10)
of beta-lactamase sequences.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RNG = np.random.default_rng(0)
TOKENS = "-ACDEFGHIKLMNPQRSTVWY"


def idr(v):
    return np.subtract(*np.percentile(v, [90, 10]))


def random_split(E, S, n_rep=200):
    out = []
    for _ in range(n_rep):
        perm = RNG.permutation(len(E))
        a, b = perm[: len(E) // 2], perm[len(E) // 2:]
        lam, c = np.polyfit(S[a], E[a], 1)
        f = E[b] - lam * S[b]
        out.append((lam, idr(f) / idr(E[b]), np.corrcoef(E[b], S[b])[0, 1]))
    out = np.array(out)
    return out[:, 0].mean(), out[:, 0].std(), out[:, 1].mean(), out[:, 1].std(), np.sqrt(1 - out[:, 2] ** 2).mean()


def leave_one_macrostate_out(E, S, labels, fixed_lambda=None):
    mean_E, mean_F, sd_E, sd_F, lams = [], [], [], [], []
    for m in np.unique(labels):
        test = labels == m
        lam = fixed_lambda if fixed_lambda is not None else np.polyfit(S[~test], E[~test], 1)[0]
        lams.append(lam)
        f = E[test] - lam * S[test]
        mean_E.append(E[test].mean())
        mean_F.append(f.mean())
        sd_E.append(E[test].std())
        sd_F.append(f.std())
    return {
        "lambda LOMO mean": np.mean(lams), "lambda LOMO sd": np.std(lams),
        "between SD of macrostate means: E": np.std(mean_E),
        "between SD of macrostate means: F (held-out lambda)": np.std(mean_F),
        "between ratio F/E": np.std(mean_F) / np.std(mean_E),
        "within ratio F/E (mean within-macrostate SD)": np.mean(sd_F) / np.mean(sd_E),
    }


def summarise(domain, E, S, labels, macro_name, fixed_lambda=None):
    lam, _ = np.polyfit(S, E, 1)
    r = np.corrcoef(E, S)[0, 1]
    lam_split, lam_split_sd, ratio_split, ratio_split_sd, mech = random_split(E, S)
    row = {
        "domain": domain, "macrostates": macro_name, "n": len(E), "n macrostates": len(np.unique(labels)),
        "r": r, "sqrt(1-r^2)": np.sqrt(1 - r**2), "lambda (all data)": lam,
        "IDR ratio in-sample": idr(E - lam * S) / idr(E),
        "lambda half-split mean": lam_split, "lambda half-split sd": lam_split_sd,
        "IDR ratio held-out half": ratio_split, "IDR ratio held-out half sd": ratio_split_sd,
    }
    row.update(leave_one_macrostate_out(E, S, labels))
    if fixed_lambda is not None:
        fixed = leave_one_macrostate_out(E, S, labels, fixed_lambda=fixed_lambda)
        row["IDR ratio lambda fixed"] = idr(E - fixed_lambda * S) / idr(E)
        row["between ratio F/E, lambda fixed"] = fixed["between ratio F/E"]
        row["within ratio F/E, lambda fixed"] = fixed["within ratio F/E (mean within-macrostate SD)"]
    return row


def protein_clusters(seqs, k=10):
    index = {t: i for i, t in enumerate(TOKENS)}
    arr = np.array([[index[c] for c in s] for s in seqs])
    oh = np.zeros((len(seqs), arr.shape[1] * 21), dtype=np.float32)
    oh[np.arange(len(seqs))[:, None], np.arange(arr.shape[1]) * 21 + arr] = 1
    return KMeans(k, n_init=10, random_state=0).fit_predict(oh)


def main():
    rows = []
    nat = pd.read_csv(ROOT / "replication/beta_lactamase_dca"
                      "/model_and_cached_files/natural_sequence_scores.csv")
    labels = protein_clusters(nat["seq"])
    rows.append(summarise("Proteins (Potts/DCA)", nat["E"].values, nat["CDE"].values, labels,
                          "K-means clusters (K=10)"))

    cifar = np.load(ROOT / "replication/cifar10_ddpm/data/cifar10_reference/scores_one_run.npz")
    rows.append(summarise("CIFAR-10 (DDPM, eps-MSE)", cifar["E_all"], cifar["S_all"], cifar["y_all"],
                          "CIFAR-10 classes"))
    elbo = ROOT / "analysis/cifar_input_complexity/elbo_bpd_seed0.npz"
    if elbo.exists():
        bpd = np.load(elbo)["cifar_reference"] * 3072  # bits per image
        rows.append(summarise("CIFAR-10 (DDPM, ELBO bits)", bpd, cifar["S_all"], cifar["y_all"],
                              "CIFAR-10 classes"))

    text = pd.read_csv(ROOT / "analysis/text_ancestral_sampling/tinyllama_many_prompts_scores.csv")
    for sampler in ("ancestral", "truncated"):
        t = text[text["sampler"] == sampler]
        rows.append(summarise(f"Text (TinyLlama, {sampler}, 60 prompts)", t["E_exact"].values,
                              t["S_exact"].values, t["prompt"].values, "prompts",
                              fixed_lambda=1.0))
    paper_text = pd.read_csv(ROOT / "replication/tinyllama/model_and_cached_files"
                             "/TinyLlama_sampled_generations_energy_entropy-4.csv")
    paper_text = paper_text.dropna(subset=["E_per_token", "S_per_token"])
    rows.append(summarise("Text (TinyLlama, paper run, 3 prompts)", paper_text["E_per_token"].values,
                          paper_text["S_per_token"].values, paper_text["prompt"].values, "prompts",
                          fixed_lambda=1.0))
    table = pd.DataFrame(rows)
    table.to_csv(HERE / "heldout_variance_reduction.csv", index=False)
    pd.set_option("display.width", 250)
    print(table.round(3).T.to_string())

    # CIFAR: transfer of lambda across the 10 independent MSE noise seeds
    ten = np.load(ROOT / "replication/cifar10_ddpm/data/mse_10_runs/scores_10_runs_64_steps.npz")
    S = ten["S_train"]
    lams = np.array([np.polyfit(S, e, 1)[0] for e in ten["E_train_by_seed"]])
    cross = [idr(ten["E_train_by_seed"][j] - lams[i] * S) / idr(ten["E_train_by_seed"][j])
             for i in range(10) for j in range(10) if i != j]
    pd.DataFrame([{"lambda over 10 seeds mean": lams.mean(), "lambda sd": lams.std(),
                   "cross-seed IDR ratio mean": np.mean(cross), "cross-seed IDR ratio sd": np.std(cross)}]
                 ).to_csv(HERE / "cifar_lambda_across_noise_seeds.csv", index=False)
    print("\nCIFAR lambda across 10 noise seeds: %.2f +- %.2f; cross-seed IDR ratio %.3f +- %.3f"
          % (lams.mean(), lams.std(), np.mean(cross), np.std(cross)))


if __name__ == "__main__":
    main()
