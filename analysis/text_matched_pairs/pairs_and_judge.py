"""Matched-pair test of F = E - lambda S with an independent LLM judge.

Text analogue of Fig. 3 (matched S) and Fig. 9 (matched E):
  * within narrow quantile bins of the matching variable, the lowest-F and
    highest-F continuations are paired (1st-lowest with 1st-highest, ...);
    at matched S the pair differs in E, at matched E it differs in S, and
    in both cases the F difference is maximal;
  * pairs are formed pooled across prompts (global comparability) and
    within prompt;
  * Qwen2.5-7B-Instruct judges each pair (i) by absolute 1-10 ratings of
    the two texts and (ii) by a direct pairwise preference, asked in both
    orders to cancel position bias.
The theory predicts that the lower-F member is preferred in both designs.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "text_llm_judge"))
from llm_judge_quality import JUDGE, rate  # noqa: E402

RNG = np.random.default_rng(0)
MAX_PAIRS_PER_BIN = 8
PAIRWISE = (
    "Below are two continuations written by a small language model, each after its own prompt. "
    "Judge each continuation for fluency and coherence: is it grammatical, does it make sense, and "
    "is it consistent with its prompt? Do not reward length, topic or style, and do not penalise a "
    "continuation for being cut off at the end.\n\n"
    "[A] Prompt: {pa}\nContinuation: {ca}\n\n[B] Prompt: {pb}\nContinuation: {cb}\n\n"
    "Which continuation is more fluent and coherent? Answer with a single letter, A or B."
)


def make_pairs(d, match, n_bins, scope):
    out = []
    groups = [("all", d)] if scope == "pooled" else list(d.groupby("prompt"))
    for _, g in groups:
        bins = pd.qcut(g[match], n_bins, labels=False, duplicates="drop")
        for b in np.unique(bins):
            sub = g[bins == b].sort_values("F")
            k = min(MAX_PAIRS_PER_BIN, max(1, int(0.1 * len(sub))))
            for i in range(k):
                lo, hi = sub.iloc[i], sub.iloc[-1 - i]
                out.append({"idx_lowF": lo.name, "idx_highF": hi.name})
    return pd.DataFrame(out)


@torch.no_grad()
def pairwise_pref(model, tok, rows, batch=8):
    """P(judge prefers the first-listed text), averaged over both orders -> P(low-F preferred)."""
    a_id = tok.encode("A", add_special_tokens=False)[0]
    b_id = tok.encode("B", add_special_tokens=False)[0]
    tok.padding_side = "left"

    def p_first(items):
        res = []
        for s in range(0, len(items), batch):
            texts = [tok.apply_chat_template([{"role": "user", "content": PAIRWISE.format(**it)}],
                                             tokenize=False, add_generation_prompt=True)
                     for it in items[s:s + batch]]
            enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
            logits = model(**enc).logits[:, -1].float()
            two = torch.stack([logits[:, a_id], logits[:, b_id]], 1)
            res.append(torch.softmax(two, 1)[:, 0].cpu().numpy())
        return np.concatenate(res)

    fwd = [dict(pa=r.prompt_lo, ca=r.text_lo, pb=r.prompt_hi, cb=r.text_hi) for r in rows.itertuples()]
    rev = [dict(pa=r.prompt_hi, ca=r.text_hi, pb=r.prompt_lo, cb=r.text_lo) for r in rows.itertuples()]
    return 0.5 * (p_first(fwd) + (1 - p_first(rev)))


def boot_ci(v, n=2000):
    b = [RNG.choice(v, len(v)).mean() for _ in range(n)]
    return np.percentile(b, [2.5, 97.5])


def main():
    gen = pd.read_csv(HERE / "generations.csv")
    gen["completion"] = gen["completion"].fillna("")
    tok = AutoTokenizer.from_pretrained(JUDGE)
    model = AutoModelForCausalLM.from_pretrained(JUDGE, dtype=torch.bfloat16, device_map={"": 0}).eval()

    rated = HERE / "generations_rated.csv"
    if rated.exists():
        gen = pd.read_csv(rated)
        gen["completion"] = gen["completion"].fillna("")
    else:
        gen["rating"] = rate(model, tok, gen["prompt"].tolist(), gen["completion"].tolist())
        gen.to_csv(rated, index=False)

    all_pairs, summary = [], []
    for (design, sampler), d in gen.groupby(["design", "sampler"]):
        lam, ic = np.polyfit(d["S"], d["E"], 1)
        d = d.assign(F=d["E"] - lam * d["S"])
        gen.loc[d.index, "F"] = d["F"]
        gen.loc[d.index, "lambda"] = lam
        for match in ("S", "E"):
            for scope in ("pooled", "within prompt"):
                n_bins = 25 if scope == "pooled" else (10 if design == "paper3" else 3)
                pr = make_pairs(d, match, n_bins, scope)
                lo, hi = d.loc[pr["idx_lowF"]], d.loc[pr["idx_highF"]]
                pr = pr.assign(design=design, sampler=sampler, matched_on=match, scope=scope, lam=lam,
                               prompt_lo=lo["prompt"].values, prompt_hi=hi["prompt"].values,
                               text_lo=lo["completion"].values, text_hi=hi["completion"].values,
                               dS=lo["S"].values - hi["S"].values, dE=lo["E"].values - hi["E"].values,
                               dF=lo["F"].values - hi["F"].values,
                               rating_lo=lo["rating"].values, rating_hi=hi["rating"].values,
                               same_prompt=(lo["prompt"].values == hi["prompt"].values))
                all_pairs.append(pr)
    pairs = pd.concat(all_pairs, ignore_index=True)
    pairs["p_lowF_preferred"] = pairwise_pref(model, tok, pairs)
    pairs["rating_diff"] = pairs["rating_lo"] - pairs["rating_hi"]
    pairs.to_csv(HERE / "matched_pairs_judged.csv", index=False)
    gen.to_csv(rated, index=False)

    for key, p in pairs.groupby(["design", "sampler", "matched_on", "scope"]):
        d = gen[(gen["design"] == key[0]) & (gen["sampler"] == key[1])]
        sd_s, sd_e, sd_f = d["S"].std(), d["E"].std(), d["F"].std()
        wins = int((p["p_lowF_preferred"] > 0.5).sum())
        ci_pref, ci_rat = boot_ci(p["p_lowF_preferred"].values), boot_ci(p["rating_diff"].values)
        summary.append({
            "design": key[0], "sampler": key[1], "matched on": key[2], "pairs": key[3], "n pairs": len(p),
            "frac same prompt": p["same_prompt"].mean(),
            "mean |dS|/sd(S)": (p["dS"].abs() / sd_s).mean(), "mean |dE|/sd(E)": (p["dE"].abs() / sd_e).mean(),
            "mean dF/sd(F)": (p["dF"] / sd_f).mean(),
            "pairwise: P(low-F preferred)": p["p_lowF_preferred"].mean(),
            "pairwise 95% CI": f"[{ci_pref[0]:.2f}, {ci_pref[1]:.2f}]",
            "pairwise win rate low-F": wins / len(p),
            "sign-test p": binomtest(wins, len(p)).pvalue,
            "rating diff (low-F minus high-F)": p["rating_diff"].mean(),
            "rating diff 95% CI": f"[{ci_rat[0]:.2f}, {ci_rat[1]:.2f}]",
            "rating win rate low-F": (p["rating_diff"] > 0).mean(),
        })
    summary = pd.DataFrame(summary)
    summary.to_csv(HERE / "matched_pairs_summary.csv", index=False)
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 30)
    print(summary.round(3).to_string())

    # examples: the most extreme pooled pairs (largest dF) per condition
    ex = (pairs[pairs["scope"] == "pooled"].assign(absdF=lambda x: x["dF"].abs())
          .sort_values("absdF", ascending=False).groupby(["design", "sampler", "matched_on"]).head(4))
    with open(HERE / "example_pairs.md", "w") as fh:
        for r in ex.itertuples():
            fh.write(f"### {r.design} / {r.sampler} / matched {r.matched_on} — dS={r.dS:.2f} dE={r.dE:.2f} "
                     f"dF={r.dF:.2f}; P(low-F preferred)={r.p_lowF_preferred:.2f}; "
                     f"ratings {r.rating_lo:.1f} vs {r.rating_hi:.1f}\n\n"
                     f"**low F** — *{r.prompt_lo}* {r.text_lo!r}\n\n**high F** — *{r.prompt_hi}* {r.text_hi!r}\n\n")

    # figure: Fig. 3 / Fig. 9 analogues (pooled pairs) + preference summary
    conds = [(d, s) for d in ("paper3", "many60") for s in ("ancestral", "truncated")]
    fig, axes = plt.subplots(3, 4, figsize=(17, 11))
    for col, (design, sampler) in enumerate(conds):
        d = gen[(gen["design"] == design) & (gen["sampler"] == sampler)]
        for row, match in enumerate(("S", "E")):
            ax = axes[row, col]
            ax.scatter(d["S"], d["E"], s=2, color="0.75", rasterized=True)
            xs = np.linspace(d["S"].min(), d["S"].max(), 10)
            lam = d["lambda"].iloc[0]
            ax.plot(xs, lam * xs + (d["E"] - lam * d["S"]).mean(), "k--", lw=1)
            p = pairs[(pairs["design"] == design) & (pairs["sampler"] == sampler)
                      & (pairs["matched_on"] == match) & (pairs["scope"] == "pooled")]
            lo, hi = gen.loc[p["idx_lowF"]], gen.loc[p["idx_highF"]]
            ax.scatter(lo["S"], lo["E"], marker="*", s=14, color="green", label="lower F")
            ax.scatter(hi["S"], hi["E"], marker="D", s=8, color="red", label="upper F")
            ax.set_title(f"{design}, {sampler}: matched {match}\n"
                         f"P(low-F preferred)={p['p_lowF_preferred'].mean():.2f}", fontsize=9)
            ax.set_xlabel(r"$S_{loc}$")
            ax.set_ylabel("E")
            if row == 0 and col == 0:
                ax.legend(fontsize=7)
        ax = axes[2, col]
        sub = summary[(summary["design"] == design) & (summary["sampler"] == sampler)]
        labels = [f"{m}\n{sc.replace('within prompt', 'within')}" for m, sc in zip(sub["matched on"], sub["pairs"])]
        vals = sub["pairwise: P(low-F preferred)"].values
        cis = np.array([[float(x) for x in c.strip("[]").split(",")] for c in sub["pairwise 95% CI"]])
        ax.bar(range(len(vals)), vals, color=["#4c72b0" if "S" in l[:2] else "#dd8452" for l in labels])
        ax.errorbar(range(len(vals)), vals, yerr=[vals - cis[:, 0], cis[:, 1] - vals], fmt="none", color="k")
        ax.axhline(0.5, color="0.4", ls=":")
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels([f"matched {l}" for l in labels], fontsize=7)
        ax.set_ylim(0.2, 0.9)
        ax.set_ylabel("P(judge prefers lower-F text)")
    fig.tight_layout()
    fig.savefig(HERE / "matched_pairs_judge.pdf")
    fig.savefig(HERE / "matched_pairs_judge.png", dpi=140)


if __name__ == "__main__":
    main()
