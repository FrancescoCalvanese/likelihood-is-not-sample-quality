"""Direction of corruption-induced displacement in the (S_loc, E) plane.

For each corrupted sample we compute dE and dS_loc relative to its own
uncorrupted source (protein mutants vs their WT; TinyLlama word swaps vs the
original continuation).  We report how often the corruption moves the point
ABOVE the band (dF = dE - lambda dS > 0) and the displacement slope dE/dS,
compared with the band slope lambda.  Also: within-prompt E-S correlation.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
rows = []

nat = pd.read_csv(ROOT / "replication/beta_lactamase_dca/model_and_cached_files/natural_sequence_scores.csv")
mut = pd.read_csv(ROOT / "replication/beta_lactamase_dca/model_and_cached_files/random_mutant_scores.csv")
lam_p = np.polyfit(nat["CDE"], nat["E"], 1)[0]
wt = {r.seq: (r.E, r.CDE) for r in nat.itertuples()}
mut["dE"] = mut["E"] - mut["seed_seq"].map(lambda s: wt[s][0])
mut["dS"] = mut["CDE"] - mut["seed_seq"].map(lambda s: wt[s][1])
for label, sel in (("k=1", mut["mutation_distance"] == 1), ("k=2-6", mut["mutation_distance"].between(2, 6)),
                   ("k=7-20", mut["mutation_distance"].between(7, 20)), ("all k", mut["mutation_distance"] > 0)):
    m = mut[sel]
    rows.append({"domain": "Proteins (random substitutions)", "subset": label, "n": len(m), "band lambda": lam_p,
                 "median dE": m["dE"].median(), "median dS_loc": m["dS"].median(),
                 "frac above band (dF>0)": ((m["dE"] - lam_p * m["dS"]) > 0).mean(),
                 "frac dE>0": (m["dE"] > 0).mean(),
                 "displacement slope sum(dE)/sum(dS)": m["dE"].sum() / m["dS"].sum(),
                 "mean |dE| / (lambda mean |dS|)": m["dE"].abs().mean() / (lam_p * m["dS"].abs().mean())})

text = pd.read_csv(ROOT / "analysis/text_ancestral_sampling/tinyllama_many_prompts_scores.csv").dropna(subset=["E_cor"])
for sampler in ("ancestral", "truncated"):
    t = text[text["sampler"] == sampler]
    lam_t = np.polyfit(t["S_nat"], t["E_nat"], 1)[0]
    dE, dS = t["E_cor"] - t["E_nat"], t["S_cor"] - t["S_nat"]
    rows.append({"domain": f"Text (word swap, {sampler})", "subset": "60 prompts", "n": len(t), "band lambda": lam_t,
                 "median dE": dE.median(), "median dS_loc": dS.median(),
                 "frac above band (dF>0)": ((dE - lam_t * dS) > 0).mean(), "frac dE>0": (dE > 0).mean(),
                 "displacement slope sum(dE)/sum(dS)": dE.sum() / dS.sum(),
                 "mean |dE| / (lambda mean |dS|)": dE.abs().mean() / (lam_t * dS.abs().mean())})
out = pd.DataFrame(rows)
out.to_csv(HERE / "corruption_displacement.csv", index=False)
pd.set_option("display.width", 250)
print(out.round(3).to_string())

# within-prompt E-S correlation (exact-token scores, analysis 02)
allt = pd.read_csv(ROOT / "analysis/text_ancestral_sampling/tinyllama_many_prompts_scores.csv")
for sampler in ("ancestral", "truncated"):
    t = allt[allt["sampler"] == sampler]
    r = t.groupby("prompt").apply(lambda g: np.corrcoef(g["E_exact"], g["S_exact"])[0, 1], include_groups=False)
    print(f"{sampler}: within-prompt r = {r.mean():.3f} +- {r.std():.3f} (mean +- sd over {len(r)} prompts; "
          f"min {r.min():.2f}, prompts with r>0.8: {(r > 0.8).mean():.2f})")
