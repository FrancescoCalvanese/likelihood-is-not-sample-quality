"""TinyLlama under plain ancestral sampling, with many prompts.

For each of 60 prompts (20 low-, 20 medium-, 20 high-entropy by design) we
draw continuations with two samplers:
  * ancestral : temperature 1, no top-k, no top-p (the per-token identity
                E_{x~p}[-log p(x)] = H(p) holds exactly);
  * truncated : temperature 1, top-k 50, top-p 0.95 (the paper's setting).
The three paper prompts get 100 continuations, all others 50.

Two scorings are stored:
  * exact-token : the generated token ids themselves, up to and including EOS
                  (used for the energy-entropy band and lambda);
  * text        : decode -> re-tokenise, as in the paper package (used for the
                  word-swap corruption task, natural and corrupted alike).
Per sequence we keep E = mean surprisal, S = mean next-token entropy and the
locally-typical score LT = mean |surprisal - entropy| (Meister et al. 2023).
"""

from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as torch_f
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1] / "replication/tinyllama"
sys.path.insert(0, str(PKG))
from tinyllama_analysis import corrupt_by_word_swaps, unigram_nll  # noqa: E402

MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
MAX_NEW = 60

LOW = [
    "The months of the year are:",
    "The days of the week are Monday, Tuesday,",
    "The alphabet goes A, B, C, D,",
    "Counting from one to twenty: one, two, three,",
    "The planets of the solar system, in order from the Sun, are",
    "The first ten prime numbers are",
    "The capital of France is Paris. The capital of Germany is",
    "def fibonacci(n):\n    ",
    "The chemical symbol for gold is",
    "The colors of the rainbow are red, orange,",
    "The four seasons of the year are",
    "Water boils at 100 degrees Celsius and freezes at",
    "The continents of the world are",
    "for (int i = 0; i < n; i++) {",
    "The Roman numerals for 1 to 10 are I, II, III,",
    "The square numbers are 1, 4, 9, 16,",
    "The first President of the United States was",
    "The noble gases are helium, neon,",
    "The US states that border Canada include",
    "Twinkle, twinkle, little star,",
]
MEDIUM = [
    "The Pythagorean theorem implies that",
    "Photosynthesis is the process by which",
    "The main cause of the seasons on Earth is",
    "In economics, inflation refers to",
    "A neural network is trained by",
    "The French Revolution began in 1789 because",
    "DNA replication is important because",
    "The theory of evolution by natural selection states that",
    "To bake a loaf of bread, you first need to",
    "The difference between weather and climate is that",
    "Vaccines work by",
    "The speed of light in vacuum is",
    "A good way to improve your sleep is to",
    "The stock market is",
    "Climate change affects agriculture by",
    "The human heart has four chambers, which",
    "Recursion in computer science means",
    "The Industrial Revolution changed society because",
    "Antibiotics should not be used against viruses because",
    "The main function of the kidneys is",
]
HIGH = [
    "In a distant future",
    "Once upon a time",
    "She opened the door and saw",
    "The old man looked at the sea and",
    "I never told anyone this, but",
    "It was a dark and stormy night",
    "My favorite thing about summer is",
    "The letter arrived on a Tuesday morning",
    "If I could travel anywhere, I would",
    "The city was quiet when",
    "He picked up the phone and said",
    "Dear diary, today",
    "The robot woke up and",
    "Nobody expected the meeting to",
    "Under the bridge there was",
    "The best advice I ever received was",
    "When the music stopped,",
    "Somewhere in the forest,",
    "The painting on the wall",
    "Yesterday I",
]
PAPER_PROMPTS = {LOW[0], MEDIUM[0], HIGH[0]}
SAMPLERS = {
    "ancestral": dict(do_sample=True, temperature=1.0, top_k=0, top_p=1.0),
    "truncated": dict(do_sample=True, temperature=1.0, top_k=50, top_p=0.95),
}


def token_stats(model, ids, attention, score_mask):
    """Per-sequence sums of surprisal, entropy and |surprisal - entropy|."""
    with torch.no_grad():
        logits = model(input_ids=ids, attention_mask=attention).logits[:, :-1].float()
    logp = torch_f.log_softmax(logits, -1)
    target = ids[:, 1:]
    surprisal = -logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    entropy = -(logp.exp() * logp).sum(-1)
    mask = score_mask[:, 1:].float()
    return (
        (surprisal * mask).sum(1).cpu().numpy(),
        (entropy * mask).sum(1).cpu().numpy(),
        ((surprisal - entropy).abs() * mask).sum(1).cpu().numpy(),
        mask.sum(1).cpu().numpy(),
    )


def score_texts(model, tok, prompts, completions, device, batch=32):
    """Paper-package convention: prompt (+BOS) then re-tokenised continuation."""
    out = []
    for s in range(0, len(prompts), batch):
        seqs, masks = [], []
        for p, c in zip(prompts[s:s + batch], completions[s:s + batch]):
            pi = tok(p, add_special_tokens=True)["input_ids"]
            ci = tok(c, add_special_tokens=False)["input_ids"]
            seqs.append(pi + ci)
            masks.append([False] * len(pi) + [True] * len(ci))
        width = max(map(len, seqs))
        ids = torch.full((len(seqs), width), tok.eos_token_id, dtype=torch.long)
        att = torch.zeros_like(ids)
        msk = torch.zeros_like(ids, dtype=torch.bool)
        for i, (q, m) in enumerate(zip(seqs, masks)):
            ids[i, :len(q)] = torch.tensor(q)
            att[i, :len(q)] = 1
            msk[i, :len(q)] = torch.tensor(m)
        out.append(token_stats(model, ids.to(device), att.to(device), msk.to(device)))
    return [np.concatenate(parts) for parts in zip(*out)]


def main():
    device = "cuda"
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16).to(device).eval()
    with gzip.open(PKG / "model_and_cached_files/unigram_slimpajama.json.gz", "rt") as fh:
        unigram = json.load(fh)
    eos = tok.eos_token_id
    prompts = [(p, "low") for p in LOW] + [(p, "medium") for p in MEDIUM] + [(p, "high") for p in HIGH]
    rows = []
    for sampler, kwargs in SAMPLERS.items():
        torch.manual_seed(0)
        started = time.time()
        for prompt_index, (prompt, group) in enumerate(prompts):
            n = 100 if prompt in PAPER_PROMPTS else 50
            enc = tok(prompt, return_tensors="pt").to(device)
            n_prompt = enc["input_ids"].shape[1]
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=MAX_NEW, num_return_sequences=n,
                                     pad_token_id=eos, **kwargs)
            new = gen[:, n_prompt:]
            # exact-token scoring: continuation up to and including the first EOS
            is_eos = (new == eos).int()
            first = torch.where(is_eos.any(1), is_eos.argmax(1), torch.full_like(is_eos[:, 0], new.shape[1] - 1))
            keep = torch.arange(new.shape[1], device=device)[None, :] <= first[:, None]
            score_mask = torch.cat([torch.zeros_like(gen[:, :n_prompt], dtype=torch.bool), keep], 1)
            attention = torch.cat([torch.ones_like(gen[:, :n_prompt]), keep.long()], 1)
            e_sum, s_sum, lt_sum, n_tok = token_stats(model, gen, attention, score_mask)
            texts = tok.batch_decode(new, skip_special_tokens=True)
            for i in range(n):
                rows.append(dict(
                    sampler=sampler, prompt_index=prompt_index, prompt=prompt, group=group,
                    paper_prompt=prompt in PAPER_PROMPTS, completion=texts[i],
                    ended_with_eos=bool(is_eos[i].any()), n_tok_exact=n_tok[i],
                    E_exact=e_sum[i] / n_tok[i], S_exact=s_sum[i] / n_tok[i],
                    LT_exact=lt_sum[i] / n_tok[i],
                ))
        print(f"{sampler}: generated in {time.time() - started:.0f}s", flush=True)
    natural = pd.DataFrame(rows)

    # paper-convention text scoring of naturals and of their word-swap corruptions
    rng = np.random.default_rng(123)
    corrupted = []
    for text in natural["completion"]:
        c, performed, _ = corrupt_by_word_swaps(text, rng, 1)
        corrupted.append(c if performed else None)
    natural["completion_corrupted"] = corrupted
    for tag, column in (("nat", "completion"), ("cor", "completion_corrupted")):
        valid = natural[column].notna()
        e, s, lt, n = score_texts(model, tok, natural.loc[valid, "prompt"].tolist(),
                                  natural.loc[valid, column].tolist(), device)
        n_safe = np.maximum(n, 1)
        natural.loc[valid, f"E_{tag}"] = e / n_safe
        natural.loc[valid, f"S_{tag}"] = s / n_safe
        natural.loc[valid, f"LT_{tag}"] = lt / n_safe
        natural.loc[valid, f"ntok_{tag}"] = n
        uni = [unigram_nll(t, unigram) for t in natural.loc[valid, column]]
        u_sum = np.array([u for u, _ in uni])
        n_words = np.array([w for _, w in uni])
        with np.errstate(divide="ignore", invalid="ignore"):
            natural.loc[valid, f"LLR_{tag}"] = (e - u_sum) / n_words
    natural.to_csv(HERE / "tinyllama_many_prompts_scores.csv", index=False)
    print(natural.groupby(["sampler", "group"])[["E_exact", "S_exact", "LT_exact"]].mean())


if __name__ == "__main__":
    main()
