# AAAI CIFAR-10 DDPM replication

This directory is a portable, self-contained replication of every CIFAR-10
diffusion-model analysis in the accompanying AAAI manuscript:

- the CIFAR-10 energy–entropy band and OLS free-energy correction;
- class-conditional raw-energy and corrected-score distributions;
- generated-image quality comparisons at matched JPEG entropy;
- the complementary generated-image control at matched DDPM energy;
- CIFAR-10 versus SVHN score bands and OOD detection;
- SVHN quality comparisons at matched entropy and matched energy; and
- a final comparison of one DDPM MSE run with the average of 10 runs.

The notebook uses only relative paths and does not depend on the parent
project:

```text
AAAI_CIFAR10_DDPM_Replication.ipynb
```

## Quick start

Create the environment:

```bash
conda env create -f environment.yml
conda activate aaai-cifar10-ddpm
jupyter lab AAAI_CIFAR10_DDPM_Replication.ipynb
```

For a fast, deterministic paper-analysis rebuild, run all cells with
`RUN_EXPENSIVE_RECOMPUTATION = False`. This uses the included tensors and
score caches and writes publication-resolution PNG/PDF figures plus CSV tables
to `results/`.

## Included artifacts

```text
data/cifar10_reference/images.pt                 4,096 CIFAR-10 images
data/cifar10_reference/scores_one_run.npz        E, S, and labels
data/generated_cifar10/images.pt                 2,048 DDPM generations
data/generated_cifar10/scores_one_run.npz        E and S
data/svhn_ood/images.pt                          4,096 SVHN images
data/svhn_ood/scores_one_run.npz                 E, S, labels, source indices
data/mse_10_runs/scores_10_runs_64_steps.npz     all 10 E runs and their means
model/google_ddpm_cifar10_32/                    local pretrained checkpoint
```

Images are stored as `float32` tensors of shape `[N, 3, 32, 32]` in
`[-1, 1]`. Score caches are ordinary NumPy `.npz` files.

## Score definitions

For each image, the energy proxy is the DDPM noise-prediction squared error at
64 approximately equally spaced diffusion times, rescaled by `999/64`:

```text
E(x0) = (999/64) * sum_t ||epsilon_t - epsilon_theta(x_t, t)||_2^2
```

The local-entropy proxy is the in-memory JPEG size at quality 95, measured in
bits. The training reference band is fitted by ordinary least squares:

```text
E = lambda * S + intercept
F = E - lambda * S - intercept
```

The same CIFAR-10 calibration is applied to generated CIFAR-10 and SVHN
images.

## Expensive optional paths

The notebook contains guarded cells for loading the included local model,
recomputing MSE scores, and regenerating the 2,048 samples. Leave their flags
`False` for normal paper reproduction. Full scoring and generation are
GPU-intensive; generation uses 1,000 reverse steps with seed 0.

## Reproducibility

`MANIFEST.sha256` records checksums for every input artifact and source file.
The executed notebook records software versions and numerical outputs. All
selection rules and score directions are stated next to the corresponding
analysis.

Verify the package after copying or archiving it:

```bash
python verify_package.py
```
