"""Model-based local entropy for the DDPM, as an alternative to the codec proxy.

The paper's energy is the actual denoising error, E(x) = sum_t w ||eps - eps_theta(x_t)||^2.
Its model-based "entropy" partner is the error the model itself *expects*
at x_t (Tweedie):

    E[ ||eps - eps_theta||^2 | x_t ] = tr Cov[eps | x_t]
                                     = d - sqrt(1 - abar_t) tr( d eps_theta / d x_t ).

    S_model(x) = sum_t w tr Cov[eps | x_t]

is the diffusion analogue of the next-token entropy (E[surprisal | context]
= entropy): same model, same units, so the theory predicts lambda ~ 1.
The trace is estimated with one Rademacher probe per timestep and a central
finite difference (fp32), at the same 64 timesteps and noise draws as E.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "replication/cifar10_ddpm"
sys.path.insert(0, str(ROOT))
from aaai_analysis_utils import load_local_ddpm  # noqa: E402

N_T = 64
H = 1e-2


@torch.no_grad()
def scores(images, model, abar, seed, batch=256, device="cuda"):
    T = len(abar)
    ts = torch.linspace(1, T - 1, N_T, device=device).long()
    w = (T - 1) / N_T
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    E_all, S_all = [], []
    for s in range(0, len(images), batch):
        x0 = images[s:s + batch].to(device).float()
        n, d = len(x0), x0[0].numel()
        E = torch.zeros(n, device=device, dtype=torch.float64)
        S = torch.zeros(n, device=device, dtype=torch.float64)
        for t in ts:
            ti = int(t)
            eps = torch.randn(x0.shape, generator=g, device=device)
            z = torch.randint(0, 2, x0.shape, generator=g, device=device).float() * 2 - 1
            a = abar[ti]
            xt = a.sqrt() * x0 + (1 - a).sqrt() * eps
            tt = torch.full((n,), ti, device=device, dtype=torch.long)
            pred = model(xt, tt).sample
            E += (eps - pred).double().pow(2).flatten(1).sum(1)
            jz = (model(xt + H * z, tt).sample - model(xt - H * z, tt).sample) / (2 * H)
            trJ = (z * jz).double().flatten(1).sum(1)
            S += d - (1 - a).sqrt().double() * trJ
        E_all.append((w * E).cpu().numpy())
        S_all.append((w * S).cpu().numpy())
    return np.concatenate(E_all), np.concatenate(S_all)


def main():
    device = "cuda"
    model, _, abar = load_local_ddpm(ROOT, device=device)
    out = {}
    for name, folder in (("cifar", "cifar10_reference"), ("generated", "generated_cifar10")):
        imgs = torch.load(ROOT / f"data/{folder}/images.pt", weights_only=True)
        t0 = time.time()
        E, S = scores(imgs, model, abar, seed=0)
        dt = time.time() - t0
        out[f"{name}__E"], out[f"{name}__S_model"] = E, S
        print(f"{name}: n={len(imgs)}  {dt:.0f}s ({1000 * dt / len(imgs):.1f} ms/img for E+S)  "
              f"mean E={E.mean():.0f} mean S={S.mean():.0f}", flush=True)
    np.savez(HERE / "ddpm_model_entropy_scores.npz", **out)


if __name__ == "__main__":
    main()
