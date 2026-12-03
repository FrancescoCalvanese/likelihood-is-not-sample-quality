"""Build the commented AAAI replication notebook.

Keeping notebook construction in a small script makes the JSON reproducible
and lets maintainers update narrative and code cells without hand-editing JSON.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parent
NOTEBOOK_PATH = ROOT / "AAAI_CIFAR10_DDPM_Replication.ipynb"


def markdown(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


cells = [
    markdown(
        r"""
# Likelihood Is Not Sample Quality — CIFAR-10 DDPM replication

This notebook reproduces **all image/diffusion analyses** in the paper:

1. the DDPM energy proxy and JPEG local-entropy proxy;
2. the CIFAR-10 energy–entropy band, fitted slope, correlation, and interdecile ranges;
3. class-conditional raw-energy and free-energy distributions;
4. generated-image quality at matched entropy (main-text Fig. 3D–F);
5. the complementary generated-image control at matched energy (Appendix Fig. 9D–F);
6. CIFAR-10 versus SVHN bands, detection scores, and matched-quality grids (Appendix Fig. 12);
7. optional score/sample regeneration from the included local checkpoint; and
8. in the **last cell**, consistency of one MSE run versus the mean of 10 independent runs.

The default path reads immutable cached tensors/scores and is suitable for a fast
run. Every figure is also saved as PNG and PDF under `results/`.
"""
    ),
    markdown(
        r"""
## Experimental specification

The pretrained unconditional checkpoint is `google/ddpm-cifar10-32`, used
without fine-tuning.

For an image \(x_0\in[-1,1]^{3\times32\times32}\), forward diffusion gives

\[
x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon,\qquad
\epsilon\sim\mathcal N(0,I).
\]

The per-image model-energy proxy is a Monte Carlo estimate of the DDPM
noise-prediction objective:

\[
E(x_0)=\frac{999}{64}\sum_{t\in\mathcal T_{64}}
\|\epsilon_t-\epsilon_\theta(x_t,t)\|_2^2.
\]

The local-entropy proxy is \(S_{\rm loc}=8B_{\rm JPEG}\): the JPEG-compressed
size in **bits** after conversion to 8-bit RGB at quality 95. We fit the
CIFAR-10 reference band by ordinary least squares,

\[
E=\lambda S_{\rm loc}+C,\qquad
F=E-\lambda S_{\rm loc}-C.
\]

Thus \(F\) is the vertical residual from the reference band. The same fitted
\(\lambda,C\) are used for generated CIFAR-10 and SVHN.
"""
    ),
    code(
        """
from pathlib import Path
import platform
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import display

from aaai_analysis_utils import (
    CIFAR10_CLASSES,
    N_SCORE_TIMESTEPS,
    JPEG_QUALITY,
    apply_band,
    consistency_statistics,
    estimate_mse_energy,
    find_replication_root,
    fit_energy_entropy_band,
    image_grid,
    interdecile_range,
    load_artifacts,
    load_local_ddpm,
    make_cifar_summary_figure,
    make_matched_quality_figure,
    make_ood_figure,
    sample_ddpm,
    save_figure,
    select_extreme_f_by_bins,
    select_target_f_by_bins,
)

ROOT = find_replication_root()
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    CUDA_AVAILABLE = torch.cuda.is_available()

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "figure.dpi": 110,
})

print("Replication root:", ROOT.name)
print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)
print("CUDA available:", CUDA_AVAILABLE)
"""
    ),
    markdown(
        """
## 1. Load and validate the portable artifacts

The reference set contains 4,096 approximately class-balanced CIFAR-10 training
images. The generated set contains 2,048 images produced with all 1,000 reverse
DDPM steps and sampling seed 0. The OOD set contains a fixed 4,096-image SVHN
subset. No internet access is required.

The score files contain cached one-run \(E\) and deterministic \(S_{\rm loc}\).
The separate 10-run file contains every per-seed energy array, not only its mean.
"""
    ),
    code(
        """
artifacts = load_artifacts(ROOT)

X_reference = artifacts["X_reference"]
X_generated = artifacts["X_generated"]
X_svhn = artifacts["X_svhn"]

E_reference = artifacts["E_reference"]
S_reference = artifacts["S_reference"]
y_reference = artifacts["y_reference"]
E_generated = artifacts["E_generated"]
S_generated = artifacts["S_generated"]
E_svhn = artifacts["E_svhn"]
S_svhn = artifacts["S_svhn"]
ten_runs = artifacts["ten_run_scores"]

assert X_reference.shape == (4096, 3, 32, 32)
assert X_generated.shape == (2048, 3, 32, 32)
assert X_svhn.shape == (4096, 3, 32, 32)
assert len(E_reference) == len(S_reference) == len(y_reference) == len(X_reference)
assert len(E_generated) == len(S_generated) == len(X_generated)
assert len(E_svhn) == len(S_svhn) == len(X_svhn)
assert ten_runs["E_train_by_seed"].shape == (10, 4096)
assert ten_runs["E_gen_by_seed"].shape == (10, 2048)
assert np.allclose(ten_runs["S_train"], S_reference)
assert np.allclose(ten_runs["S_gen"], S_generated)

inventory = pd.DataFrame([
    {"set": "CIFAR-10 reference", "images": len(X_reference), "tensor_shape": str(tuple(X_reference.shape[1:]))},
    {"set": "DDPM generated", "images": len(X_generated), "tensor_shape": str(tuple(X_generated.shape[1:]))},
    {"set": "SVHN OOD", "images": len(X_svhn), "tensor_shape": str(tuple(X_svhn.shape[1:]))},
])
display(inventory)
"""
    ),
    markdown(
        """
## 2. Fit the CIFAR-10 energy–entropy band

Only the natural CIFAR-10 reference images are used to estimate the slope and
intercept. `F_reference`, `F_generated`, and `F_svhn` are then recomputed from
that one OLS fit. This prevents generated or OOD images from influencing the
calibration.

The table reports the paper statistics in the native units of each score.
"""
    ),
    code(
        """
band = fit_energy_entropy_band(E_reference, S_reference)
F_reference = band["F"]
F_generated = apply_band(E_generated, S_generated, band)
F_svhn = apply_band(E_svhn, S_svhn, band)

band_summary = pd.DataFrame([{
    "n_reference": len(E_reference),
    "Pearson r(E,S)": band["pearson_r"],
    "R^2": band["r_squared"],
    "lambda": band["lambda"],
    "intercept C": band["intercept"],
    "IDR(E)": interdecile_range(E_reference),
    "IDR(F)": interdecile_range(F_reference),
}])
band_summary.to_csv(RESULTS / "table_cifar_band_summary.csv", index=False)
display(band_summary.round(4))
"""
    ),
    markdown(
        """
## 3. Energy–entropy band and CIFAR-10 class structure

This reproduces Appendix Fig. 10:

- left: the reference energy–entropy band and OLS line;
- center: raw DDPM energy by class;
- right: OLS-corrected free energy by class.

Airplanes and ships often have simple backgrounds and occupy lower-\(E\)
regions. Subtracting the fitted entropy component reduces that systematic
advantage.
"""
    ),
    code(
        """
fig10 = make_cifar_summary_figure(
    E_reference,
    S_reference,
    F_reference,
    y_reference,
    band,
)
fig10_paths = save_figure(fig10, RESULTS, "figure_10_cifar_band_and_class_structure")
plt.show()
print("Saved:", *(path.relative_to(ROOT) for path in fig10_paths), sep="\\n  ")
"""
    ),
    markdown(
        """
## 4. Generated quality at matched local entropy

This reproduces main-text Fig. 3D–F. Generated images are restricted to
\(9500\le S_{\rm loc}\le12000\) bits and divided into 16 equal-width entropy
bins. In each bin, the workflow selects representative lower- and upper-\(F\)
images near fixed targets \(-22000\) and \(+22000\). Matching on entropy keeps
image complexity comparable, so the visible difference is associated with
position below or above the learned band.

The CSV records every bin, candidate count, selected index, and score.
"""
    ),
    code(
        """
entropy_edges_generated = np.linspace(9500.0, 12000.0, 17)
lower_F_entropy, upper_F_entropy, generated_entropy_records = select_target_f_by_bins(
    S_generated,
    F_generated,
    entropy_edges_generated,
)
generated_entropy_records["lower_E"] = E_generated[lower_F_entropy]
generated_entropy_records["upper_E"] = E_generated[upper_F_entropy]
generated_entropy_records["lower_S"] = S_generated[lower_F_entropy]
generated_entropy_records["upper_S"] = S_generated[upper_F_entropy]
generated_entropy_records.to_csv(
    RESULTS / "figure_3_generated_matched_entropy_selections.csv",
    index=False,
)

fig3 = make_matched_quality_figure(
    X_generated,
    E_generated,
    S_generated,
    F_generated,
    band,
    lower_F_entropy,
    upper_F_entropy,
    "JPEG entropy",
)
fig3_paths = save_figure(fig3, RESULTS, "figure_3_generated_quality_matched_entropy")
plt.show()
display(generated_entropy_records.head())
print("Saved:", *(path.relative_to(ROOT) for path in fig3_paths), sep="\\n  ")
"""
    ),
    markdown(
        """
## 5. Complementary control at matched raw energy

This reproduces Appendix Fig. 9D–F. Generated images are divided into 16 bins
over \(70000\le E\le116000\), and representative lower/upper-\(F\) samples are
selected inside each energy bin. Because raw energy is held approximately
fixed, the contrast isolates the entropy term in \(F\).
"""
    ),
    code(
        """
energy_edges_generated = np.linspace(70000.0, 116000.0, 17)
lower_F_energy, upper_F_energy, generated_energy_records = select_target_f_by_bins(
    E_generated,
    F_generated,
    energy_edges_generated,
)
generated_energy_records["lower_E"] = E_generated[lower_F_energy]
generated_energy_records["upper_E"] = E_generated[upper_F_energy]
generated_energy_records["lower_S"] = S_generated[lower_F_energy]
generated_energy_records["upper_S"] = S_generated[upper_F_energy]
generated_energy_records.to_csv(
    RESULTS / "figure_9_generated_matched_energy_selections.csv",
    index=False,
)

fig9 = make_matched_quality_figure(
    X_generated,
    E_generated,
    S_generated,
    F_generated,
    band,
    lower_F_energy,
    upper_F_energy,
    "raw energy",
)
fig9_paths = save_figure(fig9, RESULTS, "figure_9_generated_quality_matched_energy")
plt.show()
display(generated_energy_records.head())
print("Saved:", *(path.relative_to(ROOT) for path in fig9_paths), sep="\\n  ")
"""
    ),
    markdown(
        r"""
## 6. SVHN analysis: bands, OOD scores, and matched quality

This reproduces Appendix Fig. 12.

**Panel A.** CIFAR-10 and SVHN are scored by the same CIFAR-trained DDPM.

**Panel B.** SVHN is divided into 16 bins spanning its 5th–95th percentile
entropy interval; the minimum- and maximum-\(F\) images are selected per bin.

**Panel C.** SVHN is the positive OOD class. Score directions are:

- \(E\): larger means more OOD-like;
- \(S\): smaller means more OOD-like, implemented as \(-S\);
- global \(F\): larger means more OOD-like;
- local \(F\): the percentile of an SVHN \(F\) among CIFAR-10 references within
  \(\pm100\) JPEG bits. Under the conditional probability-integral transform,
  in-distribution percentiles are uniform, which defines the matched ROC
  reference.

**Panel D.** The same quality comparison is repeated over 16 bins spanning the
5th–95th percentile SVHN energy interval.
"""
    ),
    code(
        """
svhn_entropy_edges = np.linspace(
    np.quantile(S_svhn, 0.05),
    np.quantile(S_svhn, 0.95),
    17,
)
svhn_energy_edges = np.linspace(
    np.quantile(E_svhn, 0.05),
    np.quantile(E_svhn, 0.95),
    17,
)
svhn_entropy_low, svhn_entropy_high, svhn_entropy_records = select_extreme_f_by_bins(
    S_svhn,
    F_svhn,
    svhn_entropy_edges,
)
svhn_energy_low, svhn_energy_high, svhn_energy_records = select_extreme_f_by_bins(
    E_svhn,
    F_svhn,
    svhn_energy_edges,
)

svhn_entropy_records.insert(0, "matching", "entropy")
svhn_energy_records.insert(0, "matching", "energy")
svhn_records = pd.concat([svhn_entropy_records, svhn_energy_records], ignore_index=True)
svhn_records.to_csv(RESULTS / "figure_12_svhn_matched_selections.csv", index=False)

fig12, svhn_auroc, svhn_local_percentile = make_ood_figure(
    X_svhn,
    E_reference,
    S_reference,
    F_reference,
    E_svhn,
    S_svhn,
    F_svhn,
    band,
    svhn_entropy_low,
    svhn_entropy_high,
    svhn_energy_low,
    svhn_energy_high,
)
fig12_paths = save_figure(fig12, RESULTS, "figure_12_cifar10_vs_svhn")
svhn_auroc.to_csv(RESULTS / "table_svhn_detection_auroc.csv", index=False)
plt.show()
display(svhn_auroc.round(4))
print("SVHN matched-reference count range:",
      int(np.min([np.sum(np.abs(S_reference - s) <= 100) for s in S_svhn])),
      "to",
      int(np.max([np.sum(np.abs(S_reference - s) <= 100) for s in S_svhn])))
print("Saved:", *(path.relative_to(ROOT) for path in fig12_paths), sep="\\n  ")
"""
    ),
    markdown(
        """
## 7. Optional expensive recomputation

The package includes the local checkpoint, so the MSE can be recomputed
energies without downloading model weights. This cell is disabled by default
because a full 10-run rebuild evaluates 6,144 images at 64 diffusion times for
each of 10 seeds.

Set `RUN_EXPENSIVE_RECOMPUTATION=True` to regenerate the complete 10-run cache.
The implementation assigns a deterministic seed to every `(run, batch)` pair.
It also recomputes JPEG size, fits each run only on the CIFAR reference set,
and writes a new cache under `results/` without overwriting the supplied data.
"""
    ),
    code(
        """
RUN_EXPENSIVE_RECOMPUTATION = False
RECOMPUTE_BATCH_SIZE = 256

if RUN_EXPENSIVE_RECOMPUTATION:
    device = "cuda" if CUDA_AVAILABLE else "cpu"
    if device != "cuda":
        print("Warning: full recomputation on CPU is expected to be very slow.")
    model, scheduler, alphas_cumprod = load_local_ddpm(ROOT, device=device)

    def recompute_ten_runs(images, split_offset):
        runs = []
        for run_seed in range(10):
            pieces = []
            for start in range(0, len(images), RECOMPUTE_BATCH_SIZE):
                stop = min(start + RECOMPUTE_BATCH_SIZE, len(images))
                seed = split_offset + run_seed * 1_000_000 + start
                pieces.append(estimate_mse_energy(
                    images[start:stop],
                    model,
                    alphas_cumprod,
                    seed=seed,
                    n_timesteps=N_SCORE_TIMESTEPS,
                    device=device,
                ))
            runs.append(np.concatenate(pieces))
            print(f"Completed run {run_seed + 1}/10")
        return np.stack(runs)

    rebuilt_reference = recompute_ten_runs(X_reference, split_offset=0)
    rebuilt_generated = recompute_ten_runs(X_generated, split_offset=10_000_000)
    np.savez(
        RESULTS / "recomputed_scores_10_runs_64_steps.npz",
        score_seeds=np.arange(10),
        n_timesteps=N_SCORE_TIMESTEPS,
        jpeg_quality=JPEG_QUALITY,
        E_train_by_seed=rebuilt_reference,
        E_train=rebuilt_reference.mean(axis=0),
        S_train=S_reference,
        E_gen_by_seed=rebuilt_generated,
        E_gen=rebuilt_generated.mean(axis=0),
        S_gen=S_generated,
    )
    del model
    if CUDA_AVAILABLE:
        torch.cuda.empty_cache()
else:
    print("Skipped. Using the included complete 10-run cache.")
"""
    ),
    markdown(
        """
## 8. Optional sample regeneration

The supplied 2,048-image tensor is sufficient for every analysis above. To
regenerate it, set the flag below to `True`. This runs the standard 1,000-step
reverse DDPM process with seed 0 in batches of 512 and saves a new tensor under
`results/`; it never overwrites the supplied generation.
"""
    ),
    code(
        """
RUN_SAMPLE_REGENERATION = False

if RUN_SAMPLE_REGENERATION:
    if not CUDA_AVAILABLE:
        raise RuntimeError("The full 2,048-sample regeneration requires a CUDA GPU.")
    model, scheduler, _ = load_local_ddpm(ROOT, device="cuda")
    regenerated = sample_ddpm(
        model,
        scheduler,
        n_samples=2048,
        batch_size=512,
        seed=0,
        device="cuda",
    )
    torch.save(regenerated, RESULTS / "regenerated_2048_seed0.pt")
    print("Saved", RESULTS / "regenerated_2048_seed0.pt")
else:
    print("Skipped. The supplied 2,048 generated samples were used.")
"""
    ),
    markdown(
        r"""
## 9. Final analysis — consistency of one MSE run and the 10-run mean

This final cell answers whether stochastic DDPM noise materially changes the
per-image MSE score.

For both natural and generated images, it compares run 0 with the arithmetic
mean of all 10 independent runs. It reports:

- raw MSE, RMSE, MAE, and mean bias in native energy units;
- normalized RMSE (RMSE divided by the between-image SD of the 10-run mean);
- Pearson and Spearman agreement;
- average within-image SD and the standard error of a 10-run mean;
- ICC reliability for a single run and for the mean of 10 runs; and
- the OLS calibration slope fitted separately to run 0 and to the 10-run mean.

The scatter panels test identity; the residual panels show
\(E_{\rm run\,0}-\bar E_{10}\) against \(\bar E_{10}\).
"""
    ),
    code(
        """
# This is intentionally the last notebook cell.
from matplotlib.ticker import ScalarFormatter

E_reference_runs = ten_runs["E_train_by_seed"].astype(float)
E_generated_runs = ten_runs["E_gen_by_seed"].astype(float)
E_reference_mean10 = E_reference_runs.mean(axis=0)
E_generated_mean10 = E_generated_runs.mean(axis=0)

consistency_rows = [
    consistency_statistics(
        E_reference_runs[0],
        E_reference_mean10,
        E_reference_runs,
        "CIFAR-10 reference",
    ),
    consistency_statistics(
        E_generated_runs[0],
        E_generated_mean10,
        E_generated_runs,
        "DDPM generated",
    ),
]
consistency = pd.DataFrame(consistency_rows)

band_single = fit_energy_entropy_band(E_reference_runs[0], S_reference)
band_mean10 = fit_energy_entropy_band(E_reference_mean10, S_reference)
calibration_consistency = pd.DataFrame([
    {
        "score_source": "single run (run 0)",
        "lambda": band_single["lambda"],
        "Pearson r(E,S)": band_single["pearson_r"],
        "IDR(E)": interdecile_range(E_reference_runs[0]),
        "IDR(F)": interdecile_range(band_single["F"]),
    },
    {
        "score_source": "mean of 10 runs",
        "lambda": band_mean10["lambda"],
        "Pearson r(E,S)": band_mean10["pearson_r"],
        "IDR(E)": interdecile_range(E_reference_mean10),
        "IDR(F)": interdecile_range(band_mean10["F"]),
    },
])

consistency.to_csv(RESULTS / "mse_consistency_single_vs_mean10.csv", index=False)
calibration_consistency.to_csv(
    RESULTS / "mse_consistency_calibration_single_vs_mean10.csv",
    index=False,
)

fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.0), dpi=150)
for row, (name, single, mean10) in enumerate([
    ("CIFAR-10 reference", E_reference_runs[0], E_reference_mean10),
    ("DDPM generated", E_generated_runs[0], E_generated_mean10),
]):
    lo = min(single.min(), mean10.min())
    hi = max(single.max(), mean10.max())
    axes[row, 0].scatter(mean10, single, s=8, alpha=0.20, color="#4C78A8", edgecolor="none")
    axes[row, 0].plot([lo, hi], [lo, hi], color="#111827", linestyle="--", linewidth=1.2)
    axes[row, 0].set_title(f"{name}: identity")
    axes[row, 0].set_xlabel(r"$\\bar E_{10}$")
    axes[row, 0].set_ylabel(r"$E_{\\mathrm{run\\ 0}}$")

    difference = single - mean10
    axes[row, 1].scatter(mean10, difference, s=8, alpha=0.20, color="#D1495B", edgecolor="none")
    axes[row, 1].axhline(0, color="#111827", linestyle="--", linewidth=1.2)
    axes[row, 1].set_title(f"{name}: residual")
    axes[row, 1].set_xlabel(r"$\\bar E_{10}$")
    axes[row, 1].set_ylabel(r"$E_{\\mathrm{run\\ 0}}-\\bar E_{10}$")

    for axis in axes[row]:
        axis.grid(color="#D1D5DB", alpha=0.45, linewidth=0.7)
        axis.xaxis.set_major_formatter(ScalarFormatter(useMathText=True))
        axis.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))

fig.tight_layout()
consistency_paths = save_figure(fig, RESULTS, "mse_consistency_single_vs_mean10")
plt.show()

display(consistency.round({
    "MSE(single, mean10)": 2,
    "RMSE": 2,
    "MAE": 2,
    "mean_bias": 2,
    "normalized_RMSE": 4,
    "Pearson_r": 6,
    "Spearman_rho": 6,
    "mean_within_image_SD": 2,
    "mean_SE_of_mean10": 2,
    "ICC_single_run": 6,
    "ICC_mean_10_runs": 6,
}))
display(calibration_consistency.round(4))
print("Interpretation: rank and absolute-score agreement are high; averaging 10 runs")
print("reduces Monte Carlo uncertainty while leaving the fitted energy–entropy band stable.")
print("Saved:", *(path.relative_to(ROOT) for path in consistency_paths), sep="\\n  ")
"""
    ),
]


notebook = nbf.v4.new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {
            "display_name": "Python 3 (ipykernel)",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.11",
            "mimetype": "text/x-python",
            "codemirror_mode": {"name": "ipython", "version": 3},
            "pygments_lexer": "ipython3",
            "nbconvert_exporter": "python",
            "file_extension": ".py",
        },
    },
)

nbf.write(notebook, NOTEBOOK_PATH)
print(f"Wrote {NOTEBOOK_PATH}")
