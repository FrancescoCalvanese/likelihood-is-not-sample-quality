"""Oracle centering (AI review): pooled word-swap AUROC when each continuation's
energy is centred on the mean natural energy of its own prompt (exact
macrostate reference, Eq. 4), compared with E, F (lambda=1) and F (fitted)."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
d = pd.read_csv(HERE.parent / "text_ancestral_sampling/tinyllama_many_prompts_scores.csv").dropna(subset=["E_cor"])


def auroc(neg, pos):
    r = rankdata(np.r_[neg, pos])
    return (r[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos))


rows = []
for sampler in ("ancestral", "truncated"):
    for subset in ("60 prompts", "3 paper prompts"):
        x = d[d["sampler"] == sampler]
        if subset != "60 prompts":
            x = x[x["paper_prompt"]]
        lam = np.polyfit(x["S_nat"], x["E_nat"], 1)[0]
        mu = x.groupby("prompt")["E_nat"].transform("mean")
        s = {"E": (x["E_nat"], x["E_cor"]),
             "oracle E - <E>_prompt": (x["E_nat"] - mu, x["E_cor"] - mu),
             "F (lambda=1)": (x["E_nat"] - x["S_nat"], x["E_cor"] - x["S_cor"]),
             "F (lambda fitted)": (x["E_nat"] - lam * x["S_nat"], x["E_cor"] - lam * x["S_cor"])}
        row = {"sampler": sampler, "prompts": subset}
        row.update({k: auroc(a, b) for k, (a, b) in s.items()})
        rows.append(row)
out = pd.DataFrame(rows)
out.to_csv(HERE / "oracle_centering_text.csv", index=False)
print(out.round(3).to_string())
