"""Independent text-quality ratings from a stronger language model.

Qwen2.5-7B-Instruct rates every TinyLlama continuation (natural and
word-swap corrupted) for fluency and coherence on a 1-10 scale.  The rating
is the probability-weighted mean over the tokens "1".."10" of the judge's
next-token distribution, which gives a continuous score without sampling.

We then ask, over the natural continuations, which TinyLlama score best
tracks judged quality: E, S_loc, F (fitted / lambda = 1), locally typical
mean |s - h|, LLR.  Pooled correlations test global comparability across
prompts; within-prompt correlations test ranking inside a prompt.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
JUDGE = "Qwen/Qwen2.5-7B-Instruct"
INSTRUCTION = (
    "You are rating machine-generated text. Below is a prompt and a continuation "
    "written by a small language model. Rate the continuation for fluency and "
    "coherence: is it grammatical, does it make sense, and is it consistent with the "
    "prompt? Do not reward length or style, and do not penalise the continuation for "
    "being cut off at the end.\n\nPrompt: {prompt}\n\nContinuation: {completion}\n\n"
    "Give a single integer score from 1 (incoherent) to 10 (perfectly fluent and coherent). "
    "Answer with the number only."
)


@torch.no_grad()
def rate(model, tok, prompts, completions, batch=16):
    digit_ids = [tok.encode(str(i), add_special_tokens=False) for i in range(1, 11)]
    # "10" may be two tokens; its first token is "1", so score with the first
    # token for 1..9 and treat a "1" followed by "0" via a second pass.
    first = torch.tensor([d[0] for d in digit_ids[:9]])
    ten_is_single = len(digit_ids[9]) == 1
    tok.padding_side = "left"
    out = []
    for s in range(0, len(prompts), batch):
        texts = [tok.apply_chat_template(
            [{"role": "user", "content": INSTRUCTION.format(prompt=p, completion=c)}],
            tokenize=False, add_generation_prompt=True)
            for p, c in zip(prompts[s:s + batch], completions[s:s + batch])]
        enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
        logits = model(**enc).logits[:, -1].float()
        logp = torch.log_softmax(logits, -1).cpu()
        p_digits = logp[:, first].exp()                       # P("1"), ..., P("9")
        if ten_is_single:
            p10 = logp[:, digit_ids[9][0]].exp()
            probs = torch.cat([p_digits, p10[:, None]], 1)
        else:
            # P("10") = P("1") * P("0" | "1"); split the mass of "1" accordingly
            enc2 = tok([t + "1" for t in texts], return_tensors="pt", padding=True).to(model.device)
            logp2 = torch.log_softmax(model(**enc2).logits[:, -1].float(), -1).cpu()
            p0 = logp2[:, tok.encode("0", add_special_tokens=False)[0]].exp()
            probs = torch.cat([p_digits, (p_digits[:, 0] * p0)[:, None]], 1)
            probs[:, 0] = p_digits[:, 0] * (1 - p0)
        probs = probs / probs.sum(1, keepdim=True)
        out.append((probs * torch.arange(1, 11)).sum(1).numpy())
    return np.concatenate(out)


def main():
    df = pd.read_csv(ROOT / "analysis/text_ancestral_sampling/tinyllama_many_prompts_scores.csv")
    tok = AutoTokenizer.from_pretrained(JUDGE)
    model = AutoModelForCausalLM.from_pretrained(JUDGE, dtype=torch.bfloat16, device_map={"": 0}).eval()
    df["judge_natural"] = rate(model, tok, df["prompt"].tolist(), df["completion"].fillna("").tolist())
    has_c = df["completion_corrupted"].notna()
    df.loc[has_c, "judge_corrupted"] = rate(model, tok, df.loc[has_c, "prompt"].tolist(),
                                            df.loc[has_c, "completion_corrupted"].tolist())
    df.to_csv(HERE / "tinyllama_scores_with_judge.csv", index=False)


if __name__ == "__main__":
    main()
