"""Band, lambda and corruption detection for the many-prompt TinyLlama runs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
RNG = np.random.default_rng(0)
COLORS = {"low": "#e64b35", "medium": "#2a9d55", "high": "#3b6fd8"}


def auroc(neg, pos):
    neg, pos = np.asarray(neg, float), np.asarray(pos, float)
    neg, pos = neg[np.isfinite(neg)], pos[np.isfinite(pos)]
    ranks = rankdata(np.r_[neg, pos])
    return (ranks[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos))


def ols(x, y):
    slope, intercept = np.polyfit(x, y, 1)
    return slope, intercept, np.corrcoef(x, y)[0, 1]


def band_stats(df, e, s):
    lam, ic, r = ols(df[s], df[e])
    means = df.groupby("prompt")[[e, s]].mean()
    lam_b, ic_b, r_b = ols(means[s], means[e])
    dm = df[[e, s]] - df.groupby("prompt")[[e, s]].transform("mean")
    lam_w, _, r_w = ols(dm[s], dm[e])
    prompts = df["prompt"].unique()
    boots = []
    for _ in range(500):
        pick = RNG.choice(prompts, len(prompts))
        sub = pd.concat([df[df["prompt"] == p] for p in pick])
        boots.append(np.polyfit(sub[s], sub[e], 1)[0])
    idr = lambda v: np.subtract(*np.percentile(v, [90, 10]))
    f_fit = df[e] - lam * df[s]
    f_one = df[e] - df[s]
    return {
        "n": len(df), "n prompts": len(prompts),
        "lambda (pooled OLS)": lam, "lambda 95% CI (prompt bootstrap)":
            f"[{np.percentile(boots, 2.5):.3f}, {np.percentile(boots, 97.5):.3f}]",
        "intercept": ic, "r (pooled)": r,
        "lambda between prompts": lam_b, "intercept between prompts": ic_b, "r between prompts": r_b,
        "lambda within prompts": lam_w, "r within prompts": r_w,
        "mean(E - S)": (df[e] - df[s]).mean(),
        "IDR(E)": idr(df[e]), "IDR(F fitted)": idr(f_fit), "IDR(E - S), lambda=1 fixed": idr(f_one),
        "IDR ratio fitted": idr(f_fit) / idr(df[e]), "sqrt(1-r^2)": np.sqrt(1 - r**2),
        "IDR ratio lambda=1": idr(f_one) / idr(df[e]),
    }


def corruption_table(df, lam_fit, label):
    df = df.dropna(subset=["E_cor"]).copy()
    for tag in ("nat", "cor"):
        df[f"F_{tag}"] = df[f"E_{tag}"] - lam_fit * df[f"S_{tag}"]
        df[f"F1_{tag}"] = df[f"E_{tag}"] - df[f"S_{tag}"]
    mean_e = df["E_nat"].mean()
    for tag in ("nat", "cor"):
        df[f"TYP_{tag}"] = (df[f"E_{tag}"] - mean_e).abs()
    scores = {"E": "E", "LLR (unigram)": "LLR", "Typicality |E-<E>|": "TYP",
              "Locally typical mean|s-h|": "LT", "F (lambda fitted)": "F", "F (lambda=1, no fit)": "F1"}
    rows = []
    groups = [("low", df["group"] == "low"), ("medium", df["group"] == "medium"),
              ("high", df["group"] == "high"), ("all prompts", df["group"].notna())]
    for name, mask in groups:
        row_p = {"setting": label, "corrupted from": name, "reference": "pooled (all prompts)"}
        row_s = {"setting": label, "corrupted from": name, "reference": "same prompt (mean over prompts)"}
        for sname, col in scores.items():
            row_p[sname] = auroc(df[f"{col}_nat"], df.loc[mask, f"{col}_cor"])
            per_prompt = [auroc(g[f"{col}_nat"], g[f"{col}_cor"])
                          for _, g in df[mask].groupby("prompt")]
            row_s[sname] = np.mean(per_prompt)
        rows += [row_p, row_s]
    return rows


def main():
    df = pd.read_csv(HERE / "tinyllama_many_prompts_scores.csv")
    band_rows, corr_rows = [], []
    for sampler in ("ancestral", "truncated"):
        d = df[df["sampler"] == sampler]
        for subset, dd in (("60 prompts", d), ("3 paper prompts", d[d["paper_prompt"]])):
            for scoring, e, s in (("exact tokens", "E_exact", "S_exact"),
                                  ("re-tokenised text", "E_nat", "S_nat")):
                row = {"sampler": sampler, "prompts": subset, "scoring": scoring}
                row.update(band_stats(dd.dropna(subset=[e, s]), e, s))
                band_rows.append(row)
            lam_fit = np.polyfit(dd["S_nat"], dd["E_nat"], 1)[0]
            corr_rows += corruption_table(dd, lam_fit, f"{sampler}, {subset}")
    band = pd.DataFrame(band_rows)
    corr = pd.DataFrame(corr_rows)
    band.to_csv(HERE / "text_band_lambda.csv", index=False)
    corr.to_csv(HERE / "text_corruption_auroc.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(band.round(3).T.to_string())
    print(corr.round(3).to_string())

    # paper-prompt Table-2 analogue: corrupted from each prompt vs pooled 3-prompt naturals
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, sampler in zip(axes[:2], ("ancestral", "truncated")):
        d = df[df["sampler"] == sampler]
        for g, c in COLORS.items():
            sub = d[d["group"] == g]
            ax.scatter(sub["S_exact"], sub["E_exact"], s=3, alpha=0.35, color=c, label=g, rasterized=True)
        lam, ic, r = ols(d["S_exact"], d["E_exact"])
        xs = np.linspace(d["S_exact"].min(), d["S_exact"].max(), 10)
        ax.plot(xs, lam * xs + ic, "k--", lw=1.2, label=f"OLS λ={lam:.2f}")
        ax.plot(xs, xs, color="0.5", lw=1, label="λ=1, C=0")
        ax.set_title(f"{sampler} sampling, 60 prompts: r={r:.2f}", fontsize=10)
        ax.set_xlabel(r"$S_{loc}$ = mean next-token entropy (nats)")
        ax.set_ylabel(r"$E$ = mean surprisal (nats)")
        ax.legend(fontsize=7, markerscale=3)
    ax = axes[2]
    for sampler, mk in (("ancestral", "o"), ("truncated", "s")):
        d = df[df["sampler"] == sampler]
        m = d.groupby(["prompt", "group"])[["E_exact", "S_exact"]].mean().reset_index()
        ax.scatter(m["S_exact"], m["E_exact"], c=m["group"].map(COLORS), marker=mk, s=25,
                   edgecolors="k", linewidths=0.3, label=sampler)
    lims = [df["S_exact"].quantile(0.01), df["S_exact"].quantile(0.99)]
    ax.plot(lims, lims, color="0.5", lw=1)
    ax.set_title("prompt means (circles ancestral, squares truncated)", fontsize=9)
    ax.set_xlabel(r"prompt-mean $S_{loc}$")
    ax.set_ylabel(r"prompt-mean $E$")
    fig.tight_layout()
    fig.savefig(HERE / "text_band_ancestral_vs_truncated.pdf")
    fig.savefig(HERE / "text_band_ancestral_vs_truncated.png", dpi=160)


if __name__ == "__main__":
    main()
