"""Large TinyLlama generation for the matched-pair judge test.

Designs (both with ancestral and truncated sampling):
  * paper3 : the three original prompts, 1,000 continuations each;
  * many60 : the 60 prompts of analysis 02, 100 continuations each.
Scoring: exact sampled tokens up to and including EOS (as in analysis 02).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "text_ancestral_sampling"))
from generate_and_score import HIGH, LOW, MAX_NEW, MEDIUM, MODEL_ID, SAMPLERS, token_stats  # noqa: E402

CHUNK = 250


def main():
    device = "cuda"
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16).to(device).eval()
    eos = tok.eos_token_id
    groups = {p: "low" for p in LOW} | {p: "medium" for p in MEDIUM} | {p: "high" for p in HIGH}
    designs = {
        "paper3": [(LOW[0], 1000), (MEDIUM[0], 1000), (HIGH[0], 1000)],
        "many60": [(p, 100) for p in LOW + MEDIUM + HIGH],
    }
    rows = []
    torch.manual_seed(1)  # different from analysis 02 (seed 0)
    for design, plan in designs.items():
        for sampler, kwargs in SAMPLERS.items():
            started = time.time()
            for prompt, n_total in plan:
                enc = tok(prompt, return_tensors="pt").to(device)
                n_prompt = enc["input_ids"].shape[1]
                for start in range(0, n_total, CHUNK):
                    n = min(CHUNK, n_total - start)
                    with torch.no_grad():
                        gen = model.generate(**enc, max_new_tokens=MAX_NEW, num_return_sequences=n,
                                             pad_token_id=eos, **kwargs)
                    new = gen[:, n_prompt:]
                    is_eos = (new == eos).int()
                    first = torch.where(is_eos.any(1), is_eos.argmax(1),
                                        torch.full_like(is_eos[:, 0], new.shape[1] - 1))
                    keep = torch.arange(new.shape[1], device=device)[None, :] <= first[:, None]
                    mask = torch.cat([torch.zeros_like(gen[:, :n_prompt], dtype=torch.bool), keep], 1)
                    att = torch.cat([torch.ones_like(gen[:, :n_prompt]), keep.long()], 1)
                    e, s, lt, nt = token_stats(model, gen, att, mask)
                    texts = tok.batch_decode(new, skip_special_tokens=True)
                    for i in range(n):
                        rows.append(dict(design=design, sampler=sampler, prompt=prompt, group=groups[prompt],
                                         completion=texts[i], n_tok=nt[i], E=e[i] / nt[i], S=s[i] / nt[i],
                                         LT=lt[i] / nt[i]))
            print(f"{design}/{sampler}: {time.time() - started:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(HERE / "generations.csv", index=False)


if __name__ == "__main__":
    main()
