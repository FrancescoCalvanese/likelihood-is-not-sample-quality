"""Which TinyLlama score tracks the independent judge's quality rating?"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
RNG = np.random.default_rng(0)


def auroc(neg, pos):
    ranks = rankdata(np.r_[neg, pos])
    return (ranks[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos))


def main():
    df = pd.read_csv(HERE / "tinyllama_scores_with_judge.csv")
    rows, implied, groups, sanity = [], [], [], []
    for sampler in ("ancestral", "truncated"):
        d = df[df["sampler"] == sampler].copy()
        lam, _ = np.polyfit(d["S_exact"], d["E_exact"], 1)
        d["F (lambda fitted)"] = d["E_exact"] - lam * d["S_exact"]
        d["F (lambda=1)"] = d["E_exact"] - d["S_exact"]
        d = d.rename(columns={"E_exact": "E", "S_exact": "S_loc", "LT_exact": "Locally typical",
                              "LLR_nat": "LLR"})
        c = d.dropna(subset=["judge_corrupted"])
        sanity.append({"sampler": sampler,
                       "mean judge natural": c["judge_natural"].mean(),
                       "mean judge corrupted": c["judge_corrupted"].mean(),
                       "AUROC judge (natural vs word-swap)": auroc(-c["judge_natural"], -c["judge_corrupted"])})
        for score in ("E", "S_loc", "F (lambda fitted)", "F (lambda=1)", "Locally typical", "LLR"):
            ok = d[np.isfinite(d[score])]
            within = [spearmanr(g[score], g["judge_natural"]).statistic for _, g in ok.groupby("prompt")]
            boots = []
            prompts = ok["prompt"].unique()
            for _ in range(300):
                pick = RNG.choice(prompts, len(prompts))
                sub = pd.concat([ok[ok["prompt"] == p] for p in pick])
                boots.append(spearmanr(sub[score], sub["judge_natural"]).statistic)
            rows.append({"sampler": sampler, "score": score,
                         "pooled Spearman(score, judge)": spearmanr(ok[score], ok["judge_natural"]).statistic,
                         "pooled 95% CI (prompt bootstrap)":
                             f"[{np.percentile(boots, 2.5):.3f}, {np.percentile(boots, 97.5):.3f}]",
                         "mean within-prompt Spearman": np.nanmean(within)})
        boots = []
        for b in range(1000):
            idx = RNG.integers(0, len(d), len(d)) if b else np.arange(len(d))
            X = np.column_stack([d["E"].values[idx], d["S_loc"].values[idx], np.ones(len(idx))])
            coef = np.linalg.lstsq(X, d["judge_natural"].values[idx], rcond=None)[0]
            boots.append(-coef[1] / coef[0])
        implied.append({"sampler": sampler, "lambda from band": lam,
                        "lambda implied by judge": boots[0],
                        "95% CI": f"[{np.percentile(boots[1:], 2.5):.2f}, {np.percentile(boots[1:], 97.5):.2f}]"})
        g = d.groupby("group")[["E", "S_loc", "F (lambda=1)", "judge_natural"]].mean()
        g.insert(0, "sampler", sampler)
        groups.append(g.reset_index())
    out = pd.DataFrame(rows)
    pd.DataFrame(sanity).to_csv(HERE / "judge_sanity.csv", index=False)
    out.to_csv(HERE / "judge_correlations.csv", index=False)
    pd.DataFrame(implied).to_csv(HERE / "judge_implied_lambda.csv", index=False)
    pd.concat(groups).to_csv(HERE / "judge_by_prompt_group.csv", index=False)
    pd.set_option("display.width", 220)
    print(pd.DataFrame(sanity).round(3).to_string())
    print(out.round(3).to_string())
    print(pd.DataFrame(implied).round(3).to_string())
    print(pd.concat(groups).round(3).to_string())


if __name__ == "__main__":
    main()
