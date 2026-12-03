"""Control for the judge's prompt-level bias in pooled (cross-prompt) pairs.

Ratings are centred on the mean rating of their own prompt (within design and
sampler); the paired difference is then recomputed.  If the pooled advantage
of the lower-F text survives, it is not explained by the judge simply
preferring continuations of some prompts over others.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
RNG = np.random.default_rng(0)
gen = pd.read_csv(HERE / "generations_rated.csv")
gen["rating_c"] = gen["rating"] - gen.groupby(["design", "sampler", "prompt"])["rating"].transform("mean")
pairs = pd.read_csv(HERE / "matched_pairs_judged.csv")
pairs["rating_c_diff"] = gen.loc[pairs["idx_lowF"], "rating_c"].values - gen.loc[pairs["idx_highF"], "rating_c"].values
rows = []
for key, p in pairs.groupby(["design", "sampler", "matched_on", "scope"]):
    v = p["rating_c_diff"].values
    b = [RNG.choice(v, len(v)).mean() for _ in range(2000)]
    wins = int((v > 0).sum())
    rows.append({"design": key[0], "sampler": key[1], "matched on": key[2], "pairs": key[3], "n": len(v),
                 "raw rating diff": p["rating_diff"].mean(),
                 "prompt-centred rating diff": v.mean(),
                 "95% CI": f"[{np.percentile(b, 2.5):.2f}, {np.percentile(b, 97.5):.2f}]",
                 "win rate low-F (centred)": wins / len(v), "sign-test p": binomtest(wins, len(v)).pvalue})
out = pd.DataFrame(rows)
out.to_csv(HERE / "prompt_bias_control.csv", index=False)
pd.set_option("display.width", 250)
print(out.round(3).to_string())
print(gen.groupby(["design", "sampler", "group"])["rating"].mean().round(2).to_string())
