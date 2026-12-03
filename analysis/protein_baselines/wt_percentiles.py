"""Percentile of each WT seed within the natural distribution of E, LLR, F.

For small mutational distance k a mutant scores close to its WT, so the
pooled AUROC is close to the WT percentile: this explains the AUROCs far
below 0.5 in Table 2 (raw E, low-E WT) and why LLR wins for the high-E WT.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / "replication/beta_lactamase_dca/model_and_cached_files"
nat = pd.read_csv(CACHE / "natural_sequence_scores.csv")
mut = pd.read_csv(CACHE / "random_mutant_scores.csv")
lam = np.polyfit(nat["CDE"], nat["E"], 1)[0]
for f in (nat, mut):
    f["F"] = f["E"] - lam * f["CDE"]
    f["LLR"] = f["E"] - f["profile"]
rows = []
for target, g in mut.groupby("seed_target"):
    wt = nat[nat["seq"] == g["seed_seq"].iloc[0]].iloc[0]
    row = {"WT (target E)": target}
    for s in ("E", "LLR", "F"):
        row[f"WT percentile in natural {s}"] = (nat[s] < wt[s]).mean()
        row[f"mean shift of {s}, k=1"] = g.loc[g["mutation_distance"] == 1, s].mean() - wt[s]
        row[f"mean shift of {s}, k=7-20"] = g.loc[g["mutation_distance"].between(7, 20), s].mean() - wt[s]
        row[f"natural IDR of {s}"] = np.subtract(*np.percentile(nat[s], [90, 10]))
    rows.append(row)
t = pd.DataFrame(rows)
t.to_csv(HERE / "wt_percentiles.csv", index=False)
print(t.round(3).T.to_string())
