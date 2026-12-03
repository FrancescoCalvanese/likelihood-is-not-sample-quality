"""Utilities for the AAAI CIFAR-10 DDPM free-energy replication.

All paths are relative to the replication folder.  The analysis can therefore
be moved to another machine without referring to the original workspace.
"""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from PIL import Image


CIFAR10_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

JPEG_QUALITY = 95
N_SCORE_TIMESTEPS = 64
DDPM_TOTAL_TIMESTEPS = 1000


def find_replication_root(start: Path | None = None) -> Path:
    """Locate the portable replication directory."""
    here = Path.cwd().resolve() if start is None else Path(start).resolve()
    for candidate in (here, here.parent):
        if (
            (candidate / "data" / "cifar10_reference").is_dir()
            and (candidate / "aaai_analysis_utils.py").is_file()
        ):
            return candidate
    raise FileNotFoundError(
        "Run the notebook from replication/cifar10_ddpm or its results folder."
    )


def _safe_tensor_load(path: Path) -> torch.Tensor:
    """Load a tensor-only torch file using the restricted loader when available."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_artifacts(root: Path) -> dict[str, object]:
    """Load all tensors and cached score arrays used by the notebook."""
    root = Path(root)
    reference_dir = root / "data" / "cifar10_reference"
    generated_dir = root / "data" / "generated_cifar10"
    svhn_dir = root / "data" / "svhn_ood"
    ten_run_path = root / "data" / "mse_10_runs" / "scores_10_runs_64_steps.npz"

    reference_scores = np.load(reference_dir / "scores_one_run.npz")
    generated_scores = np.load(generated_dir / "scores_one_run.npz")
    svhn_scores = np.load(svhn_dir / "scores_one_run.npz")
    ten_run_scores = np.load(ten_run_path)

    return {
        "X_reference": _safe_tensor_load(reference_dir / "images.pt"),
        "X_generated": _safe_tensor_load(generated_dir / "images.pt"),
        "X_svhn": _safe_tensor_load(svhn_dir / "images.pt"),
        "E_reference": reference_scores["E_all"].astype(float),
        "S_reference": reference_scores["S_all"].astype(float),
        "y_reference": reference_scores["y_all"].astype(int),
        "E_generated": generated_scores["E_gen"].astype(float),
        "S_generated": generated_scores["S_gen"].astype(float),
        "E_svhn": svhn_scores["E_svhn"].astype(float),
        "S_svhn": svhn_scores["S_svhn"].astype(float),
        "y_svhn": svhn_scores["y_svhn"].astype(int),
        "source_indices_svhn": svhn_scores["source_indices"].astype(int),
        "ten_run_scores": ten_run_scores,
    }


def fit_energy_entropy_band(
    energy: np.ndarray,
    entropy: np.ndarray,
) -> dict[str, object]:
    """Fit E = lambda*S + intercept and recompute F as the OLS residual."""
    energy = np.asarray(energy, dtype=float)
    entropy = np.asarray(entropy, dtype=float)
    valid = np.isfinite(energy) & np.isfinite(entropy)
    design = np.column_stack([entropy[valid], np.ones(valid.sum())])
    slope, intercept = np.linalg.lstsq(design, energy[valid], rcond=None)[0]
    prediction = slope * entropy + intercept
    free_energy = energy - prediction
    correlation = np.corrcoef(energy[valid], entropy[valid])[0, 1]
    ss_residual = np.sum((energy[valid] - prediction[valid]) ** 2)
    ss_total = np.sum((energy[valid] - energy[valid].mean()) ** 2)
    return {
        "lambda": float(slope),
        "intercept": float(intercept),
        "c": float(-intercept),
        "F": free_energy,
        "prediction": prediction,
        "pearson_r": float(correlation),
        "r_squared": float(1.0 - ss_residual / ss_total),
    }


def apply_band(
    energy: np.ndarray,
    entropy: np.ndarray,
    band: dict[str, object],
) -> np.ndarray:
    """Apply the CIFAR-fitted correction F = E - lambda*S - intercept."""
    return (
        np.asarray(energy, dtype=float)
        - float(band["lambda"]) * np.asarray(entropy, dtype=float)
        - float(band["intercept"])
    )


def interdecile_range(values: np.ndarray) -> float:
    """Return the 90th percentile minus the 10th percentile."""
    q10, q90 = np.quantile(np.asarray(values, dtype=float), [0.1, 0.9])
    return float(q90 - q10)


def tensor_image(tensor: torch.Tensor) -> np.ndarray:
    """Convert one image from CHW [-1, 1] to HWC [0, 1]."""
    return (
        tensor.detach()
        .cpu()
        .float()
        .add(1.0)
        .div(2.0)
        .clamp(0.0, 1.0)
        .permute(1, 2, 0)
        .numpy()
    )


def image_grid(
    images: torch.Tensor,
    indices: Iterable[int],
    columns: int = 4,
    padding: int = 2,
) -> np.ndarray:
    """Make a compact RGB grid without requiring torchvision plotting helpers."""
    indices = np.asarray(list(indices), dtype=int)
    if not len(indices):
        raise ValueError("No indices were supplied.")
    selected = images[torch.as_tensor(indices)].detach().cpu().float()
    selected = selected.add(1.0).div(2.0).clamp(0.0, 1.0)
    count, channels, height, width = selected.shape
    rows = int(math.ceil(count / columns))
    grid_height = rows * height + max(0, rows - 1) * padding
    grid_width = columns * width + max(0, columns - 1) * padding
    grid = torch.zeros(channels, grid_height, grid_width, dtype=selected.dtype)
    for position, image in enumerate(selected):
        row, column = divmod(position, columns)
        y0 = row * (height + padding)
        x0 = column * (width + padding)
        grid[:, y0 : y0 + height, x0 : x0 + width] = image
    return grid.permute(1, 2, 0).numpy()


def select_target_f_by_bins(
    matching_values: np.ndarray,
    free_energy: np.ndarray,
    edges: np.ndarray,
    low_target: float = -22_000.0,
    high_target: float = 22_000.0,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Select lower/upper-F examples at comparable S or E.

    The target values avoid letting one isolated extreme dominate a bin while
    preserving a clear lower-versus-upper free-energy comparison.
    """
    matching_values = np.asarray(matching_values, dtype=float)
    free_energy = np.asarray(free_energy, dtype=float)
    low_indices: list[int] = []
    high_indices: list[int] = []
    records: list[dict[str, float | int]] = []

    for bin_index, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
        upper_test = matching_values <= right if bin_index == len(edges) - 2 else matching_values < right
        candidates = np.flatnonzero((matching_values >= left) & upper_test)
        if not len(candidates):
            center = 0.5 * (left + right)
            candidates = np.asarray([int(np.argmin(np.abs(matching_values - center)))])
        low = int(candidates[np.argmin(np.abs(free_energy[candidates] - low_target))])
        high = int(candidates[np.argmin(np.abs(free_energy[candidates] - high_target))])
        if low == high and len(candidates) > 1:
            ordered = candidates[np.argsort(free_energy[candidates])]
            low, high = int(ordered[0]), int(ordered[-1])
        low_indices.append(low)
        high_indices.append(high)
        records.append(
            {
                "bin": bin_index + 1,
                "left": float(left),
                "right": float(right),
                "n_candidates": int(len(candidates)),
                "lower_F_index": low,
                "upper_F_index": high,
                "lower_F": float(free_energy[low]),
                "upper_F": float(free_energy[high]),
            }
        )
    return np.asarray(low_indices), np.asarray(high_indices), pd.DataFrame(records)


def select_extreme_f_by_bins(
    matching_values: np.ndarray,
    free_energy: np.ndarray,
    edges: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Select the minimum- and maximum-F samples in each matching bin."""
    matching_values = np.asarray(matching_values, dtype=float)
    free_energy = np.asarray(free_energy, dtype=float)
    low_indices: list[int] = []
    high_indices: list[int] = []
    records: list[dict[str, float | int]] = []
    for bin_index, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
        upper_test = matching_values <= right if bin_index == len(edges) - 2 else matching_values < right
        candidates = np.flatnonzero((matching_values >= left) & upper_test)
        if not len(candidates):
            raise RuntimeError(f"No sample in bin [{left}, {right}].")
        low = int(candidates[np.argmin(free_energy[candidates])])
        high = int(candidates[np.argmax(free_energy[candidates])])
        low_indices.append(low)
        high_indices.append(high)
        records.append(
            {
                "bin": bin_index + 1,
                "left": float(left),
                "right": float(right),
                "n_candidates": int(len(candidates)),
                "lower_F_index": low,
                "upper_F_index": high,
                "lower_F": float(free_energy[low]),
                "upper_F": float(free_energy[high]),
            }
        )
    return np.asarray(low_indices), np.asarray(high_indices), pd.DataFrame(records)


def save_figure(fig, results_dir: Path, stem: str) -> tuple[Path, Path]:
    """Save a publication-resolution PNG and vector PDF."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    png = results_dir / f"{stem}.png"
    pdf = results_dir / f"{stem}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    return png, pdf


def style_axis(axis) -> None:
    axis.grid(color="#D1D5DB", alpha=0.45, linewidth=0.7)
    for spine in axis.spines.values():
        spine.set_color("#111827")
        spine.set_linewidth(0.8)


def make_cifar_summary_figure(
    energy: np.ndarray,
    entropy: np.ndarray,
    free_energy: np.ndarray,
    labels: np.ndarray,
    band: dict[str, object],
):
    """Reproduce the CIFAR band and class-conditional score structure."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter

    figure, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), dpi=150)
    axes[0].scatter(entropy, energy, s=10, alpha=0.2, color="#9CA3AF", edgecolor="none")
    line_x = np.linspace(np.min(entropy), np.max(entropy), 300)
    axes[0].plot(
        line_x,
        float(band["lambda"]) * line_x + float(band["intercept"]),
        color="#374151",
        linestyle=(0, (4, 2)),
        linewidth=1.5,
    )
    axes[0].set_title("Energy–entropy band")
    axes[0].set_xlabel(r"$S_{\mathrm{loc}}$ = JPEG bits")
    axes[0].set_ylabel(r"$E$ = DDPM $\epsilon$-MSE energy")

    positions = np.arange(1, 11)
    energy_by_class = [energy[labels == class_id] for class_id in range(10)]
    free_by_class = [free_energy[labels == class_id] for class_id in range(10)]
    for axis, values, color, title, ylabel in (
        (axes[1], energy_by_class, "#4C78A8", "Raw energy by class", r"$E$"),
        (axes[2], free_by_class, "#2CA02C", "Corrected score by class", r"$F=E-\lambda S_{\mathrm{loc}}-C$"),
    ):
        parts = axis.violinplot(
            values,
            positions=positions,
            widths=0.82,
            showmedians=True,
            showmeans=False,
            showextrema=False,
        )
        for body in parts["bodies"]:
            body.set_facecolor(color)
            body.set_edgecolor("#1F2937")
            body.set_alpha(0.68)
        parts["cmedians"].set_color("#111111")
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.set_xticks(positions)
        axis.set_xticklabels(CIFAR10_CLASSES, rotation=38, ha="right", fontsize=8)

    for axis in axes:
        style_axis(axis)
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_scientific(True)
        formatter.set_powerlimits((0, 0))
        axis.yaxis.set_major_formatter(formatter)
    figure.tight_layout(w_pad=1.4)
    return figure


def make_matched_quality_figure(
    images: torch.Tensor,
    energy: np.ndarray,
    entropy: np.ndarray,
    free_energy: np.ndarray,
    band: dict[str, object],
    lower_indices: np.ndarray,
    upper_indices: np.ndarray,
    match_name: str,
):
    """Make a scatter plus the lower- and upper-F image grids."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter

    figure, axes = plt.subplots(
        1,
        3,
        figsize=(13.2, 4.1),
        dpi=150,
        gridspec_kw={"width_ratios": [1.25, 1.0, 1.0]},
    )
    axes[0].scatter(entropy, energy, s=10, alpha=0.18, color="#9CA3AF", edgecolor="none")
    line_x = np.linspace(np.min(entropy), np.max(entropy), 300)
    axes[0].plot(
        line_x,
        float(band["lambda"]) * line_x + float(band["intercept"]),
        color="#374151",
        linestyle=(0, (4, 2)),
        linewidth=1.4,
    )
    axes[0].scatter(
        entropy[lower_indices],
        energy[lower_indices],
        marker="*",
        s=105,
        color="#2CA02C",
        edgecolor="white",
        linewidth=0.6,
        label="lower F",
    )
    axes[0].scatter(
        entropy[upper_indices],
        energy[upper_indices],
        marker="D",
        s=42,
        color="#D1495B",
        edgecolor="white",
        linewidth=0.6,
        label="upper F",
    )
    axes[0].set_xlabel(r"$S_{\mathrm{loc}}$ = JPEG bits")
    axes[0].set_ylabel(r"$E$ = DDPM $\epsilon$-MSE energy")
    axes[0].set_title(f"Generated samples, matched {match_name}")
    axes[0].legend(fontsize=8)
    axes[0].yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    axes[0].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    style_axis(axes[0])

    axes[1].imshow(image_grid(images, lower_indices, columns=4))
    axes[2].imshow(image_grid(images, upper_indices, columns=4))
    axes[1].set_title("Lower F")
    axes[2].set_title("Upper F")
    for axis in axes[1:]:
        axis.axis("off")
    figure.tight_layout(w_pad=1.0)
    return figure


def roc_curve_auc(
    natural_scores: np.ndarray,
    ood_scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute an ROC curve with OOD as the positive class."""
    scores = np.concatenate([natural_scores, ood_scores]).astype(float)
    labels = np.concatenate(
        [np.zeros(len(natural_scores), dtype=int), np.ones(len(ood_scores), dtype=int)]
    )
    order = np.argsort(-scores, kind="mergesort")
    scores = scores[order]
    labels = labels[order]
    distinct = np.r_[np.flatnonzero(np.diff(scores)), len(scores) - 1]
    true_positives = np.cumsum(labels)[distinct]
    false_positives = (distinct + 1) - true_positives
    positives = labels.sum()
    negatives = len(labels) - positives
    tpr = np.r_[0.0, true_positives / positives]
    fpr = np.r_[0.0, false_positives / negatives]
    return fpr, tpr, float(np.trapezoid(tpr, fpr))


def local_reference_percentiles(
    query_entropy: np.ndarray,
    query_free_energy: np.ndarray,
    reference_entropy: np.ndarray,
    reference_free_energy: np.ndarray,
    half_width: float = 100.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Map each query F to its conditional CIFAR percentile at similar S."""
    order = np.argsort(reference_entropy)
    sorted_entropy = np.asarray(reference_entropy, dtype=float)[order]
    sorted_free = np.asarray(reference_free_energy, dtype=float)[order]
    percentiles = np.empty(len(query_entropy), dtype=float)
    counts = np.empty(len(query_entropy), dtype=int)
    for index, (entropy, free_energy) in enumerate(
        zip(np.asarray(query_entropy, dtype=float), np.asarray(query_free_energy, dtype=float))
    ):
        left = np.searchsorted(sorted_entropy, entropy - half_width, side="left")
        right = np.searchsorted(sorted_entropy, entropy + half_width, side="right")
        reference = sorted_free[left:right]
        if not len(reference):
            raise RuntimeError(f"No CIFAR reference within ±{half_width:g} bits of S={entropy:g}.")
        below = np.count_nonzero(reference < free_energy)
        tied = np.count_nonzero(reference == free_energy)
        percentiles[index] = (below + 0.5 * tied) / len(reference)
        counts[index] = len(reference)
    return percentiles, counts


def make_ood_figure(
    X_svhn: torch.Tensor,
    cifar_energy: np.ndarray,
    cifar_entropy: np.ndarray,
    cifar_free: np.ndarray,
    svhn_energy: np.ndarray,
    svhn_entropy: np.ndarray,
    svhn_free: np.ndarray,
    cifar_band: dict[str, object],
    entropy_low: np.ndarray,
    entropy_high: np.ndarray,
    energy_low: np.ndarray,
    energy_high: np.ndarray,
):
    """Reproduce the four CIFAR-10-versus-SVHN appendix analyses."""
    import matplotlib.pyplot as plt
    from matplotlib.offsetbox import AnnotationBbox, OffsetImage
    from matplotlib.ticker import ScalarFormatter

    svhn_band = fit_energy_entropy_band(svhn_energy, svhn_entropy)
    local_percentile, _ = local_reference_percentiles(
        svhn_entropy,
        svhn_free,
        cifar_entropy,
        cifar_free,
        half_width=100.0,
    )
    uniform_reference = (np.arange(len(local_percentile)) + 0.5) / len(local_percentile)
    curve_inputs = [
        ("Energy E", cifar_energy, svhn_energy, "#4C78A8"),
        ("JPEG size S", -cifar_entropy, -svhn_entropy, "#F28E2B"),
        ("Global F", cifar_free, svhn_free, "#2CA02C"),
        ("Local F (±100 bits)", uniform_reference, local_percentile, "#D1495B"),
    ]

    figure, axes = plt.subplots(2, 2, figsize=(12.0, 9.0), dpi=150)
    axis = axes[0, 0]
    axis.scatter(
        cifar_entropy,
        cifar_energy,
        s=8,
        alpha=0.15,
        color="#4C78A8",
        edgecolor="none",
        label="CIFAR-10",
    )
    axis.scatter(
        svhn_entropy,
        svhn_energy,
        s=8,
        alpha=0.15,
        color="#D1495B",
        edgecolor="none",
        label="SVHN",
    )
    line_x = np.linspace(
        min(cifar_entropy.min(), svhn_entropy.min()),
        max(cifar_entropy.max(), svhn_entropy.max()),
        300,
    )
    axis.plot(
        line_x,
        float(cifar_band["lambda"]) * line_x + float(cifar_band["intercept"]),
        color="#4C78A8",
        linestyle=(0, (4, 2)),
        linewidth=1.4,
    )
    axis.plot(
        line_x,
        float(svhn_band["lambda"]) * line_x + float(svhn_band["intercept"]),
        color="#D1495B",
        linestyle=(0, (4, 2)),
        linewidth=1.4,
    )
    axis.set_title("A. CIFAR-10 and SVHN score bands")
    axis.set_xlabel(r"$S_{\mathrm{loc}}$ = JPEG bits")
    axis.set_ylabel(r"$E$ = DDPM $\epsilon$-MSE energy")
    axis.legend(fontsize=8)
    axis.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    axis.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    style_axis(axis)

    def add_two_grids(axis, low, high, title):
        low_grid = image_grid(X_svhn, low, columns=4)
        high_grid = image_grid(X_svhn, high, columns=4)
        axis.imshow(np.concatenate([low_grid, high_grid], axis=1))
        axis.axvline(low_grid.shape[1] - 0.5, color="white", linewidth=3)
        axis.text(0.25, 1.01, "lower F", transform=axis.transAxes, ha="center")
        axis.text(0.75, 1.01, "upper F", transform=axis.transAxes, ha="center")
        axis.set_title(title, pad=20)
        axis.axis("off")

    add_two_grids(axes[0, 1], entropy_low, entropy_high, "B. SVHN matched entropy")

    axis = axes[1, 0]
    auc_rows = []
    for label, natural, ood, color in curve_inputs:
        fpr, tpr, auc = roc_curve_auc(np.asarray(natural), np.asarray(ood))
        axis.plot(fpr, tpr, linewidth=1.8, color=color, label=f"{label}: {auc:.3f}")
        auc_rows.append({"method": label, "auroc": auc})
    axis.plot([0, 1], [0, 1], color="#6B7280", linestyle=(0, (4, 2)), linewidth=1)
    axis.set_title("C. SVHN detection")
    axis.set_xlabel("False-positive rate")
    axis.set_ylabel("True-positive rate")
    axis.legend(fontsize=8, loc="lower right")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    style_axis(axis)

    add_two_grids(axes[1, 1], energy_low, energy_high, "D. SVHN matched energy")
    figure.tight_layout(h_pad=2.0, w_pad=1.2)
    return figure, pd.DataFrame(auc_rows), local_percentile


def consistency_statistics(
    single_run: np.ndarray,
    mean_10_runs: np.ndarray,
    all_10_runs: np.ndarray,
    split: str,
) -> dict[str, float | str | int]:
    """Quantify agreement between one MSE run and the ten-run average."""
    from scipy.stats import spearmanr

    single_run = np.asarray(single_run, dtype=float)
    mean_10_runs = np.asarray(mean_10_runs, dtype=float)
    all_10_runs = np.asarray(all_10_runs, dtype=float)
    difference = single_run - mean_10_runs
    within_image_sd = np.std(all_10_runs, axis=0, ddof=1)

    # One-way random-effects reliability: individual-run and mean-of-10 ICCs.
    ratings = all_10_runs.T
    n_targets, n_runs = ratings.shape
    grand_mean = ratings.mean()
    target_means = ratings.mean(axis=1)
    run_means = ratings.mean(axis=0)
    ss_targets = n_runs * np.sum((target_means - grand_mean) ** 2)
    ss_error = np.sum(
        (ratings - target_means[:, None] - run_means[None, :] + grand_mean) ** 2
    )
    ms_targets = ss_targets / (n_targets - 1)
    ms_error = ss_error / ((n_targets - 1) * (n_runs - 1))
    icc_single = (ms_targets - ms_error) / (ms_targets + (n_runs - 1) * ms_error)
    icc_average = (ms_targets - ms_error) / ms_targets

    return {
        "split": split,
        "n_images": int(len(single_run)),
        "MSE(single, mean10)": float(np.mean(difference**2)),
        "RMSE": float(np.sqrt(np.mean(difference**2))),
        "MAE": float(np.mean(np.abs(difference))),
        "mean_bias": float(np.mean(difference)),
        "normalized_RMSE": float(
            np.sqrt(np.mean(difference**2)) / np.std(mean_10_runs)
        ),
        "Pearson_r": float(np.corrcoef(single_run, mean_10_runs)[0, 1]),
        "Spearman_rho": float(spearmanr(single_run, mean_10_runs).statistic),
        "mean_within_image_SD": float(np.mean(within_image_sd)),
        "mean_SE_of_mean10": float(np.mean(within_image_sd) / np.sqrt(n_runs)),
        "ICC_single_run": float(icc_single),
        "ICC_mean_10_runs": float(icc_average),
    }


def batch_jpeg_bits(images: torch.Tensor, quality: int = JPEG_QUALITY) -> np.ndarray:
    """Compute the paper's JPEG-size entropy proxy in bits."""
    uint8 = images.detach().cpu().clamp(-1, 1).add(1).mul(127.5).round().byte()
    bits = []
    for image in uint8:
        array = image.permute(1, 2, 0).numpy()
        buffer = io.BytesIO()
        Image.fromarray(array).save(buffer, format="JPEG", quality=quality)
        bits.append(8 * len(buffer.getvalue()))
    return np.asarray(bits, dtype=float)


def load_local_ddpm(root: Path, device: str | None = None):
    """Load the included google/ddpm-cifar10-32 U-Net and scheduler."""
    from diffusers import DDPMScheduler, UNet2DModel

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model_root = Path(root) / "model" / "google_ddpm_cifar10_32"
    model = UNet2DModel.from_pretrained(
        model_root / "unet",
        use_safetensors=False,
        local_files_only=True,
    ).to(device)
    model.eval()
    scheduler = DDPMScheduler.from_pretrained(
        model_root / "scheduler",
        local_files_only=True,
    )
    alphas_cumprod = torch.as_tensor(
        scheduler.alphas_cumprod,
        dtype=torch.float32,
        device=device,
    )
    return model, scheduler, alphas_cumprod


@torch.no_grad()
def estimate_mse_energy(
    images: torch.Tensor,
    model,
    alphas_cumprod: torch.Tensor,
    seed: int,
    n_timesteps: int = N_SCORE_TIMESTEPS,
    device: str | None = None,
) -> np.ndarray:
    """Monte Carlo estimator of the rescaled DDPM epsilon-prediction MSE."""
    if device is None:
        device = str(alphas_cumprod.device)
    x0 = images.to(device).float()
    total_steps = len(alphas_cumprod)
    timesteps = torch.linspace(1, total_steps - 1, n_timesteps, device=device).long()
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    energy = torch.zeros(len(x0), device=device)
    for timestep in timesteps:
        time_value = int(timestep.item())
        t = torch.full((len(x0),), time_value, dtype=torch.long, device=device)
        epsilon = torch.randn(x0.shape, generator=generator, device=device, dtype=x0.dtype)
        alpha_bar = alphas_cumprod[time_value]
        noisy = torch.sqrt(alpha_bar) * x0 + torch.sqrt(1 - alpha_bar) * epsilon
        with torch.amp.autocast("cuda", enabled=str(device).startswith("cuda")):
            prediction = model(noisy, t).sample.float()
        energy += (epsilon - prediction).square().flatten(1).sum(1)
    energy *= (total_steps - 1) / n_timesteps
    return energy.cpu().numpy().astype(float)


@torch.no_grad()
def sample_ddpm(
    model,
    scheduler,
    n_samples: int = 2048,
    batch_size: int = 512,
    seed: int = 0,
    device: str = "cuda",
) -> torch.Tensor:
    """Generate samples with the paper's 1,000-step reverse DDPM process."""
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    scheduler.set_timesteps(DDPM_TOTAL_TIMESTEPS)
    batches = []
    for start in range(0, n_samples, batch_size):
        size = min(batch_size, n_samples - start)
        state = torch.randn(size, 3, 32, 32, generator=generator, device=device)
        for timestep in scheduler.timesteps:
            predicted_noise = model(state, timestep).sample
            state = scheduler.step(predicted_noise, timestep, state).prev_sample
        batches.append(state.clamp(-1, 1).cpu())
    return torch.cat(batches)
