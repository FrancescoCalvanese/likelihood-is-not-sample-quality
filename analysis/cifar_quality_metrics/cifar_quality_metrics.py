"""Quantitative sample-quality evaluation of E, S_loc and F on all 2,048
DDPM generations.

Independent per-image quality metrics (none uses the DDPM):
  * conf     : max-softmax confidence of a CIFAR-10 classifier (RepVGG-A2,
               chenyaofo/pytorch-cifar-models, ~95% test accuracy);
  * realism  : realism score of Kynkaanniemi et al. (2019) in Inception-v3
               pool features, against the 50,000 CIFAR-10 training images
               (k = 3, the half of real points with largest radii pruned);
  * in_manifold : realism >= 1 (per-sample precision).
Set-level: FID (Inception pool3, torchvision weights) of score-selected
subsets vs the CIFAR-10 training set, and class diversity of the subset.
CIFAR-10 training images are read from the Hugging Face mirror uoft-cs/cifar10.
"""

from __future__ import annotations

import io
from pathlib import Path

import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as torch_f
import torchvision
from scipy import linalg
from PIL import Image
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# Local copy of the Hugging Face CIFAR-10 mirror (uoft-cs/cifar10,
# plain_text/train-00000-of-00001.parquet). Override with $CIFAR_DL.
CIFAR_DL = Path(os.environ.get("CIFAR_DL", HERE / "cifar10_hf"))
DEVICE = "cuda"
RNG = np.random.default_rng(0)
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


@torch.no_grad()
def classifier_probs(images01):
    model = torch.hub.load("chenyaofo/pytorch-cifar-models", "cifar10_repvgg_a2",
                           pretrained=True, trust_repo=True, verbose=False).to(DEVICE).eval()
    mean = torch.tensor([0.4914, 0.4822, 0.4465], device=DEVICE)[None, :, None, None]
    std = torch.tensor([0.2023, 0.1994, 0.2010], device=DEVICE)[None, :, None, None]
    out = []
    for s in range(0, len(images01), 500):
        x = (images01[s:s + 500].to(DEVICE) - mean) / std
        out.append(torch.softmax(model(x), -1).cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def inception_features(images01):
    net = torchvision.models.inception_v3(weights=torchvision.models.Inception_V3_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Identity()
    net = net.to(DEVICE).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE)[None, :, None, None]
    out = []
    for s in range(0, len(images01), 250):
        x = torch_f.interpolate(images01[s:s + 250].to(DEVICE), size=(299, 299), mode="bilinear",
                                align_corners=False)
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(net((x - mean) / std).float().cpu())
    return torch.cat(out).numpy()


def knn_radii(feats, k=3, chunk=2000):
    f = torch.as_tensor(feats, device=DEVICE)
    radii = []
    for s in range(0, len(f), chunk):
        d = torch.cdist(f[s:s + chunk], f)
        radii.append(d.topk(k + 1, largest=False).values[:, -1].cpu())
    return torch.cat(radii).numpy()


def realism(real, radii, gen, chunk=1000):
    keep = radii <= np.median(radii)
    r = torch.as_tensor(real[keep], device=DEVICE)
    rad = torch.as_tensor(radii[keep], device=DEVICE)
    out = []
    for s in range(0, len(gen), chunk):
        d = torch.cdist(torch.as_tensor(gen[s:s + chunk], device=DEVICE), r)
        out.append((rad[None, :] / d.clamp_min(1e-8)).max(1).values.cpu())
    return torch.cat(out).numpy()


def fid(f1, f2):
    m1, m2 = f1.mean(0), f2.mean(0)
    c1, c2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    covmean = linalg.sqrtm(c1 @ c2).real
    return float(((m1 - m2) ** 2).sum() + np.trace(c1 + c2 - 2 * covmean))


def class_entropy(pred):
    p = np.bincount(pred, minlength=10) / len(pred)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def main():
    cache = HERE / "quality_features_cache.npz"
    gen_imgs = torch.load(ROOT / "replication/cifar10_ddpm/data/generated_cifar10/images.pt",
                          weights_only=True).add(1).div(2).clamp(0, 1)
    if cache.exists():
        z = np.load(cache)
        probs, feat_gen, feat_train = z["probs"], z["feat_gen"], z["feat_train"]
    else:
        train = pd.read_parquet(CIFAR_DL / "plain_text/train-00000-of-00001.parquet")
        train_u8 = np.stack([np.array(Image.open(io.BytesIO(b["bytes"])).convert("RGB")) for b in train["img"]])
        train_imgs = torch.as_tensor(train_u8).permute(0, 3, 1, 2).float().div(255)
        train_targets = train["label"].to_numpy()
        probs = classifier_probs(gen_imgs)
        train_probs = classifier_probs(train_imgs[:5000])
        print("classifier accuracy on 5000 CIFAR-10 training images: %.3f"
              % (train_probs.argmax(1) == train_targets[:5000]).mean())
        feat_gen = inception_features(gen_imgs)
        feat_train = inception_features(train_imgs)
        np.savez(cache, probs=probs, feat_gen=feat_gen, feat_train=feat_train)
    radii = knn_radii(feat_train)
    real_score = realism(feat_train, radii, feat_gen)

    sc = np.load(ROOT / "analysis/cifar_input_complexity/cifar_svhn_generated_scores.npz")
    ref = np.load(ROOT / "replication/cifar10_ddpm/data/cifar10_reference/scores_one_run.npz")
    lam, ic = np.polyfit(ref["S_all"], ref["E_all"], 1)
    lam_nll, ic_nll = np.polyfit(sc["cifar__JPEG q95 (paper)"], sc["cifar__NLL"], 1)
    df = pd.DataFrame({
        "E (eps-MSE)": sc["generated__E_mse"],
        "S_loc (JPEG bits)": sc["generated__JPEG q95 (paper)"],
        "NLL (ELBO bits)": sc["generated__NLL"],
        "conf": probs.max(1), "pred": probs.argmax(1), "realism": real_score,
    })
    df["F (paper)"] = df["E (eps-MSE)"] - lam * df["S_loc (JPEG bits)"]
    df["F_NLL (NLL - lambda JPEG)"] = df["NLL (ELBO bits)"] - lam_nll * df["S_loc (JPEG bits)"]
    df["Serra (NLL - PNG bits)"] = df["NLL (ELBO bits)"] - sc["generated__PNG"]
    df["in_manifold"] = (df["realism"] >= 1).astype(float)
    df.to_csv(HERE / "generated_quality_per_image.csv", index=False)
    scores = ["E (eps-MSE)", "S_loc (JPEG bits)", "F (paper)", "NLL (ELBO bits)",
              "F_NLL (NLL - lambda JPEG)", "Serra (NLL - PNG bits)"]

    # (a) global rank correlations (lower score should mean higher quality)
    corr = []
    for s in scores:
        row = {"score": s}
        for q in ("realism", "conf", "in_manifold"):
            row[f"Spearman(score, {q})"] = spearmanr(df[s], df[q]).statistic
        corr.append(row)
    corr = pd.DataFrame(corr)

    # (b) quality-implied lambda: regress standardised quality on E and S
    implied = []
    for q in ("realism", "conf"):
        for e_col, lam_band in (("E (eps-MSE)", lam), ("NLL (ELBO bits)", lam_nll)):
            boots = []
            for b in range(1000):
                idx = RNG.integers(0, len(df), len(df)) if b else np.arange(len(df))
                X = np.column_stack([df[e_col].values[idx], df["S_loc (JPEG bits)"].values[idx],
                                     np.ones(len(idx))])
                coef = np.linalg.lstsq(X, df[q].values[idx], rcond=None)[0]
                boots.append(-coef[1] / coef[0])
            implied.append({"quality": q, "energy": e_col, "lambda from band": lam_band,
                            "lambda implied by quality": boots[0],
                            "95% CI": f"[{np.percentile(boots[1:], 2.5):.1f}, {np.percentile(boots[1:], 97.5):.1f}]"})
    implied = pd.DataFrame(implied)

    # (c) selection: keep the best q% by each score
    feat_ref = feat_train[RNG.choice(len(feat_train), 10000, replace=False)]
    sel_rows = []
    for frac in (0.1, 0.25, 0.5):
        n = int(frac * len(df))
        choices = {s: np.argsort(df[s].values)[:n] for s in scores}
        choices["S_loc high (most complex)"] = np.argsort(-df["S_loc (JPEG bits)"].values)[:n]
        random_sets = [RNG.choice(len(df), n, replace=False) for _ in range(10)]
        for name, idx in list(choices.items()) + [("random (mean of 10)", None)]:
            sets = random_sets if idx is None else [idx]
            vals = []
            for ii in sets:
                vals.append({
                    "mean realism": df["realism"].values[ii].mean(),
                    "precision (frac in manifold)": df["in_manifold"].values[ii].mean(),
                    "mean classifier conf": df["conf"].values[ii].mean(),
                    "class entropy (bits, max 3.32)": class_entropy(df["pred"].values[ii]),
                    "frac airplane+ship": np.isin(df["pred"].values[ii], [0, 8]).mean(),
                    "FID vs CIFAR train": fid(feat_gen[ii], feat_ref),
                })
            row = {"kept fraction": frac, "n": n, "selected by lowest": name}
            row.update(pd.DataFrame(vals).mean().to_dict())
            sel_rows.append(row)
    sel = pd.DataFrame(sel_rows)

    # (d) quantitative version of Fig. 3 / Fig. 9: matched-S and matched-E bins
    matched = []
    for match_col, rank_col in (("S_loc (JPEG bits)", "F (paper)"), ("E (eps-MSE)", "F (paper)")):
        bins = pd.qcut(df[match_col], 10, labels=False)
        diffs = {q: [] for q in ("realism", "conf", "in_manifold")}
        for b in range(10):
            g = df[bins == b]
            lo = g[g[rank_col] <= g[rank_col].quantile(0.25)]
            hi = g[g[rank_col] >= g[rank_col].quantile(0.75)]
            for q in diffs:
                diffs[q].append(lo[q].mean() - hi[q].mean())
        row = {"matched on": match_col, "ranked by": rank_col}
        for q, v in diffs.items():
            v = np.array(v)
            boots = [RNG.choice(v, len(v)).mean() for _ in range(2000)]
            row[f"{q}: lowest-F quartile minus highest-F quartile"] = v.mean()
            row[f"{q} 95% CI"] = f"[{np.percentile(boots, 2.5):.3f}, {np.percentile(boots, 97.5):.3f}]"
            row[f"{q}: bins with positive difference"] = int((v > 0).sum())
        matched.append(row)
    matched = pd.DataFrame(matched)

    corr.to_csv(HERE / "quality_rank_correlations.csv", index=False)
    implied.to_csv(HERE / "quality_implied_lambda.csv", index=False)
    sel.to_csv(HERE / "quality_selection_topq.csv", index=False)
    matched.to_csv(HERE / "quality_matched_bins.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(corr.round(3).to_string())
    print(implied.round(2).to_string())
    print(sel.round(3).to_string())
    print(matched.round(3).T.to_string())
    print("overall: mean realism %.3f, precision %.3f, conf %.3f, class entropy %.3f"
          % (df["realism"].mean(), df["in_manifold"].mean(), df["conf"].mean(), class_entropy(df["pred"].values)))


if __name__ == "__main__":
    main()
