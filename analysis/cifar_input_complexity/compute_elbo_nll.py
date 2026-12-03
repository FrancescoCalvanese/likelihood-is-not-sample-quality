"""Per-image DDPM variational bound (negative ELBO) in bits/dim.

Used for the Serra et al. (2020) input-complexity comparison, which requires
an NLL in bits rather than the epsilon-MSE energy proxy of the paper.

L = L_T + sum_{t=2}^T KL(q(x_{t-1}|x_t,x_0) || p(x_{t-1}|x_t)) - log p(x_0|x_1)
(Ho et al. 2020, fixed_large variance).  The sum over t is estimated by
stratified evaluation: every step for t <= DENSE_UNTIL, and every STRIDE-th
step above it (each evaluated term is weighted by the number of steps it
represents).  One Gaussian noise draw per evaluated step.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CIFAR_ROOT = HERE.parents[1] / "replication/cifar10_ddpm"
sys.path.insert(0, str(CIFAR_ROOT))
from aaai_analysis_utils import load_local_ddpm  # noqa: E402

DENSE_UNTIL = 100
STRIDE = 3


def quantize(x: torch.Tensor) -> torch.Tensor:
    """Snap images in [-1, 1] to the 8-bit grid used by the decoder."""
    return ((x.clamp(-1, 1) + 1) * 127.5).round() / 127.5 - 1


def approx_std_normal_cdf(x):
    return 0.5 * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x.pow(3))))


def discretized_gaussian_nll(x, mean, log_scale):
    """-log p(x | mean, scale) for 8-bit data in [-1, 1] (Ho et al. 2020)."""
    centered = x - mean
    inv_stdv = torch.exp(-log_scale)
    cdf_plus = approx_std_normal_cdf(inv_stdv * (centered + 1.0 / 255.0))
    cdf_min = approx_std_normal_cdf(inv_stdv * (centered - 1.0 / 255.0))
    log_cdf_plus = torch.log(cdf_plus.clamp(min=1e-12))
    log_one_minus_cdf_min = torch.log((1.0 - cdf_min).clamp(min=1e-12))
    cdf_delta = cdf_plus - cdf_min
    log_probs = torch.where(
        x < -0.999,
        log_cdf_plus,
        torch.where(x > 0.999, log_one_minus_cdf_min, torch.log(cdf_delta.clamp(min=1e-12))),
    )
    return -log_probs.flatten(1).sum(1)


@torch.no_grad()
def nll_bits_per_dim(images, model, scheduler, device, seed, batch_size=512):
    betas = torch.as_tensor(scheduler.betas, dtype=torch.float64, device=device)
    alphas = 1.0 - betas
    abar = torch.cumprod(alphas, 0)
    abar_prev = torch.cat([torch.ones(1, device=device, dtype=torch.float64), abar[:-1]])
    post_var = betas * (1 - abar_prev) / (1 - abar)
    T = len(betas)
    D = images[0].numel()

    # index i <-> diffusion time t = i + 1; KL terms for t = 2..T are i = 1..T-1
    idx = list(range(1, DENSE_UNTIL)) + list(range(DENSE_UNTIL, T, STRIDE))
    weights = []
    for j, i in enumerate(idx):
        nxt = idx[j + 1] if j + 1 < len(idx) else T
        weights.append(nxt - i)
    assert sum(weights) == T - 1

    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    out = []
    for start in range(0, len(images), batch_size):
        x0 = quantize(images[start : start + batch_size].to(device).float())
        n = len(x0)
        total = torch.zeros(n, device=device, dtype=torch.float64)
        mean_T = abar[-1].sqrt() * x0.double()
        var_T = 1 - abar[-1]
        total += 0.5 * (var_T + mean_T.pow(2) - 1 - torch.log(var_T)).flatten(1).sum(1)
        for i, w in zip(idx, weights):
            eps = torch.randn(x0.shape, generator=generator, device=device)
            xt = abar[i].sqrt().float() * x0 + (1 - abar[i]).sqrt().float() * eps
            t = torch.full((n,), i, dtype=torch.long, device=device)
            with torch.autocast("cuda", dtype=torch.float16):
                pred = model(xt, t).sample.float()
            mse = (eps - pred).double().pow(2).flatten(1).sum(1)
            sigma2 = betas[i]  # fixed_large
            mean_coef = betas[i] ** 2 / (2 * sigma2 * alphas[i] * (1 - abar[i]))
            const = 0.5 * D * (torch.log(sigma2 / post_var[i]) + post_var[i] / sigma2 - 1)
            total += w * (mean_coef * mse + const)
        # decoder term at t = 1 (index 0); Ho et al. use log variance of post_var[1]
        eps = torch.randn(x0.shape, generator=generator, device=device)
        x1 = abar[0].sqrt().float() * x0 + (1 - abar[0]).sqrt().float() * eps
        t = torch.zeros(n, dtype=torch.long, device=device)
        with torch.autocast("cuda", dtype=torch.float16):
            pred = model(x1, t).sample.float()
        mean = (x1 - betas[0].float() / (1 - abar[0]).sqrt().float() * pred) / alphas[0].sqrt().float()
        log_scale = 0.5 * torch.log(post_var[1]).float()
        total += discretized_gaussian_nll(x0, mean, log_scale).double()
        out.append((total / (D * math.log(2))).cpu().numpy())
    return np.concatenate(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    device = "cuda"
    model, scheduler, _ = load_local_ddpm(CIFAR_ROOT, device=device)
    sets = {
        "cifar_reference": CIFAR_ROOT / "data/cifar10_reference/images.pt",
        "generated": CIFAR_ROOT / "data/generated_cifar10/images.pt",
        "svhn": CIFAR_ROOT / "data/svhn_ood/images.pt",
    }
    results = {}
    for name, path in sets.items():
        images = torch.load(path, map_location="cpu", weights_only=True)
        if args.limit:
            images = images[: args.limit]
        started = time.time()
        results[name] = nll_bits_per_dim(images, model, scheduler, device, args.seed)
        print(f"{name}: n={len(images)} mean bpd={results[name].mean():.4f} "
              f"({time.time() - started:.0f}s)", flush=True)
    suffix = f"_limit{args.limit}" if args.limit else ""
    np.savez(HERE / f"elbo_bpd_seed{args.seed}{suffix}.npz", **results)


if __name__ == "__main__":
    main()
