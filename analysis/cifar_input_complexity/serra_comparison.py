"""Input-complexity comparison (Serra et al. 2020) on CIFAR-10 vs SVHN.

Serra et al. score:  S_IC(x) = NLL_bits(x) - L(x),  L = lossless code length
(they used PNG, JPEG2000 and FLIF; we use PNG, lossless JPEG2000 and lossless
WebP, plus the paper's JPEG-q95 proxy).  This needs a likelihood in bits, so
we use the per-image DDPM variational bound from compute_elbo_nll.py.

Compared scores (higher = more OOD):
  NLL; typicality |NLL - <NLL>|; complexity alone (-L); Serra S_IC (lambda=1
  fixed); our F = NLL - lambda L with lambda fitted on CIFAR-10 training
  images; the paper's eps-MSE energy E and F.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "replication/cifar10_ddpm"
RNG = np.random.default_rng(0)
D = 3072


def code_lengths(images):
    u8 = images.clamp(-1, 1).add(1).mul(127.5).round().byte().permute(0, 2, 3, 1).numpy()
    out = {"PNG": [], "JPEG2000 (lossless)": [], "WebP (lossless)": [], "JPEG q95 (paper)": []}
    for a in u8:
        im = Image.fromarray(a)
        for name, kwargs in (("PNG", dict(format="PNG", optimize=True)),
                             ("JPEG2000 (lossless)", dict(format="JPEG2000", irreversible=False)),
                             ("WebP (lossless)", dict(format="WEBP", lossless=True, quality=100, method=6)),
                             ("JPEG q95 (paper)", dict(format="JPEG", quality=95))):
            buf = io.BytesIO()
            im.save(buf, **kwargs)
            out[name].append(8 * len(buf.getvalue()))
    return {k: np.asarray(v, float) for k, v in out.items()}


def auroc(neg, pos):
    ranks = rankdata(np.r_[neg, pos])
    return (ranks[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos))


def auroc_ci(neg, pos, n=1000):
    b = [auroc(RNG.choice(neg, len(neg)), RNG.choice(pos, len(pos))) for _ in range(n)]
    return auroc(neg, pos), *np.percentile(b, [2.5, 97.5])


def main():
    elbo = np.load(HERE / "elbo_bpd_seed0.npz")
    sets = {}
    for name, folder, ekey, skey in (("cifar", "cifar10_reference", "E_all", "S_all"),
                                     ("svhn", "svhn_ood", "E_svhn", "S_svhn"),
                                     ("generated", "generated_cifar10", "E_gen", "S_gen")):
        images = torch.load(ROOT / f"data/{folder}/images.pt", weights_only=True)
        scores = np.load(ROOT / f"data/{folder}/scores_one_run.npz")
        d = {"E_mse": scores[ekey], "S_jpeg_cached": scores[skey],
             "NLL": elbo["cifar_reference" if name == "cifar" else name] * D}
        d.update(code_lengths(images))
        if name == "cifar":
            d["y"] = scores["y_all"]
        sets[name] = d
    assert np.allclose(sets["cifar"]["JPEG q95 (paper)"], sets["cifar"]["S_jpeg_cached"])
    np.savez(HERE / "cifar_svhn_generated_scores.npz",
             **{f"{s}__{k}": v for s, d in sets.items() for k, v in d.items()})

    c, s = sets["cifar"], sets["svhn"]
    rows, fits = [], []
    lam_mse, ic_mse = np.polyfit(c["JPEG q95 (paper)"], c["E_mse"], 1)
    candidates = {
        "NLL (ELBO bits)": lambda d: d["NLL"],
        "Typicality |NLL-<NLL>|": lambda d: np.abs(d["NLL"] - c["NLL"].mean()),
        "eps-MSE energy E (paper)": lambda d: d["E_mse"],
        "F = E_mse - lambda JPEG (paper)": lambda d: d["E_mse"] - lam_mse * d["JPEG q95 (paper)"],
    }
    for codec in ("PNG", "JPEG2000 (lossless)", "WebP (lossless)", "JPEG q95 (paper)"):
        lam, ic = np.polyfit(c[codec], c["NLL"], 1)
        r = np.corrcoef(c[codec], c["NLL"])[0, 1]
        fits.append({"codec": codec, "lambda (NLL bits vs code bits)": lam, "intercept": ic,
                     "r(NLL, L) CIFAR": r,
                     "mean L CIFAR (bits/dim)": c[codec].mean() / D,
                     "mean L SVHN (bits/dim)": s[codec].mean() / D})
        candidates[f"Complexity only -L [{codec}]"] = (lambda cd: (lambda d: -d[cd]))(codec)
        candidates[f"Serra S = NLL - L [{codec}]"] = (lambda cd: (lambda d: d["NLL"] - d[cd]))(codec)
        candidates[f"F = NLL - lambda L, fitted [{codec}]"] = (
            lambda cd, lm: (lambda d: d["NLL"] - lm * d[cd]))(codec, lam)
    for name, fn in candidates.items():
        point, lo, hi = auroc_ci(fn(c), fn(s))
        rows.append({"score": name, "AUROC CIFAR-10 (in) vs SVHN (out)": point, "CI low": lo, "CI high": hi})
    table = pd.DataFrame(rows)
    fits = pd.DataFrame(fits)
    table.to_csv(HERE / "cifar_vs_svhn_auroc_serra.csv", index=False)
    fits.to_csv(HERE / "nll_vs_codelength_band.csv", index=False)
    pd.set_option("display.width", 200)
    print(fits.round(3).to_string())
    print(table.round(3).to_string())
    print("mean bpd: CIFAR %.3f SVHN %.3f generated %.3f" %
          tuple(sets[k]["NLL"].mean() / D for k in ("cifar", "svhn", "generated")))
    print("r(E_mse, NLL) on CIFAR: %.3f" % np.corrcoef(c["E_mse"], c["NLL"])[0, 1])


if __name__ == "__main__":
    main()
