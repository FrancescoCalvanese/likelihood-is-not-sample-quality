"""Locally typical (LT) score on the ORIGINAL paper continuations (Table 2, text rows).

LT(x) = mean over continuation tokens of | -log p(x_t | x_<t) - H(p(. | x_<t)) |
(Meister et al. 2023). Uses the replication package's own loaders, cleaning and
tokenisation (prompt as context, continuation tokens scored), so the natural and
corrupted sets are exactly those behind Table 2. E_per_token is recomputed and
checked against the cached value before any AUROC is reported.

Run:  ~/miniconda3/envs/transformer_cuda/bin/python text_locally_typical_original.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PKG = Path(__file__).resolve().parents[2] / "replication/tinyllama"
sys.path.insert(0, str(PKG))
import tinyllama_analysis as ta  # noqa: E402

OUT = Path(__file__).resolve().parent


def score_lt(prompts, completions, tok, model, torch, max_length=256, batch=16):
    rows = []
    for s in range(0, len(completions), batch):
        P, C = prompts[s:s + batch], completions[s:s + batch]
        ids, masks = [], []
        for p, c in zip(P, C):
            pi = tok(str(p), add_special_tokens=True, truncation=False)["input_ids"]
            ci = tok(str(c), add_special_tokens=False, truncation=False)["input_ids"]
            full = (pi + ci)[:max_length]
            n_p = min(len(pi), len(full))
            ids.append(full)
            masks.append([False] * n_p + [True] * (len(full) - n_p))
        L = max(map(len, ids))
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        inp = torch.full((len(ids), L), pad, dtype=torch.long)
        att = torch.zeros((len(ids), L), dtype=torch.long)
        sm = torch.zeros((len(ids), L), dtype=torch.bool)
        for i, (a, m) in enumerate(zip(ids, masks)):
            inp[i, :len(a)] = torch.tensor(a)
            att[i, :len(a)] = 1
            sm[i, :len(a)] = torch.tensor(m)
        inp, att, sm = inp.cuda(), att.cuda(), sm.cuda()
        with torch.no_grad():
            logits = model(input_ids=inp, attention_mask=att).logits[:, :-1].float()
        logp = torch.log_softmax(logits, -1)
        tgt = inp[:, 1:]
        tm = sm[:, 1:] & att[:, 1:].bool()
        s_t = -logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        h_t = -(logp.exp() * logp).sum(-1)
        n = tm.sum(1).clamp(min=1)
        E = (s_t * tm).sum(1) / n
        S = (h_t * tm).sum(1) / n
        LT = ((s_t - h_t).abs() * tm).sum(1) / n
        for i in range(len(ids)):
            rows.append(dict(E_re=E[i].item(), S_re=S[i].item(), LT=LT[i].item(),
                             n_tok=int(tm[i].sum().item())))
    return pd.DataFrame(rows)


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    paths = ta.PackagePaths()
    natural, summary = ta.fit_energy_entropy(ta.load_natural_scores(paths))
    slope = summary["lambda"]
    print("lambda", slope)
    _, corrupted, _ = ta.load_corrupted_scores(paths, natural, slope)
    cfg = ta.RecomputeConfig()
    tok = AutoTokenizer.from_pretrained(cfg.model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(cfg.model_id, torch_dtype=torch.float16,
                                                 device_map={"": 0}).eval()

    out = {}
    for name, df in (("natural", natural), ("corrupted", corrupted)):
        sc = score_lt(list(df["prompt"]), list(df["completion"]), tok, model, torch,
                      max_length=cfg.max_length)
        df = df.reset_index(drop=True).join(sc)
        err = np.abs(df["E_re"] - df["E_per_token"])
        print(f"{name}: n={len(df)}  max|E_re - E_cached| = {err.max():.4f}  "
              f"median = {err.median():.5f}")
        out[name] = df
    nat, cor = out["natural"], out["corrupted"]

    rows = []
    for g in ta.GROUPS:
        cg, ng = cor[cor.prompt_group.eq(g)], nat[nat.prompt_group.eq(g)]
        row = {"prompt_group": g, "n_nat_pooled": len(nat), "n_nat_same": len(ng),
               "n_cor": len(cg)}
        for col, key in (("E_per_token", "E"), ("LLR", "LLR"), ("F", "F"), ("LT", "LT")):
            row[f"AUROC_{key}_pooled"] = ta.auroc(nat[col], cg[col])
            row[f"AUROC_{key}_same_class"] = ta.auroc(ng[col], cg[col])
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "text_locally_typical_original_auroc.csv", index=False)
    pd.set_option("display.width", 200)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
