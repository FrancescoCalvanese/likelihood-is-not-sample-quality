"""Build the compact analysis notebook without requiring nbformat."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "protein_free_energy_analysis.ipynb"


def markdown(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


cells = [
    markdown(
        r"""# Protein local-free-energy analysis

This notebook reproduces only the protein analyses from *Likelihood Is Not Sample Quality: Correcting Generative Model Scores for Local Entropy across Text, Images and Proteins*.

For an aligned beta-lactamase sequence $\mathbf{a}$, the bmDCA model supplies the Potts energy $E(\mathbf{a})$. The local-entropy proxy is the conditional-dependence entropy

$$
S_{\mathrm{loc}}(\mathbf{a})
=-\sum_i\sum_b
P_\theta(a_i=b\mid\mathbf{a}_{-i})
\log P_\theta(a_i=b\mid\mathbf{a}_{-i}).
$$

The natural alignment fixes the ordinary-least-squares band

$$
E \simeq \lambda S_{\mathrm{loc}}+C,
\qquad
F=E-\lambda S_{\mathrm{loc}}.
$$

The workflow below reproduces:

1. the natural beta-lactamase energy--entropy band;
2. corruption detection for random mutants at distances $k=1,\ldots,20$;
3. the independent-site likelihood-ratio baseline $\mathrm{LLR}=E-E_{\mathrm{profile}}$;
4. CTX-mid DMS correlations for VIM-2 and NDM-1.

Cached mode does not load the model. Set `RECOMPUTE_SCORES = True` to rescore every sequence from the optional checkpoint; a CUDA device is strongly recommended for that path."""
    ),
    markdown(
        r"""## Model availability and execution mode

Local model file: [beta_lactamase_bmDCA_parameters.dat](model_and_cached_files/beta_lactamase_bmDCA_parameters.dat).

If not present, available on request, to respect AAAI guidelines to not give external link and more than 50 MB for the code. The notebook can run with cached values.

Set `RECOMPUTE_SCORES = False` in the first code cell to load the supplied cached values. Set it to `True` to load the model and recompute all sequence scores."""
    ),
    code(
        """from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from IPython.display import display
from scipy.stats import pearsonr, spearmanr, linregress
from Bio.Align import PairwiseAligner


# Select one mode.
RECOMPUTE_SCORES = False


def locate_package_root():
    cwd = Path.cwd().resolve()
    candidates = [cwd, cwd / "replication/beta_lactamase_dca"]
    for parent in cwd.parents:
        candidates.extend([parent, parent / "protein_free_energy_replication"])

    for candidate in candidates:
        if (
            (candidate / "protein_analysis.py").is_file()
            and (candidate / "model_and_cached_files").is_dir()
            and (candidate / "DMS_reference_sequences").is_dir()
        ):
            return candidate

    raise FileNotFoundError(
        "Could not locate the protein_free_energy_replication folder. "
        "Keep the notebook inside that folder or launch Jupyter from its parent."
    )


ROOT = locate_package_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DCA_PARAMS = ROOT / "model_and_cached_files/beta_lactamase_bmDCA_parameters.dat"
TRAINING_FASTA = ROOT / "natural_sequence_alignment/B1_beta_lactamase_training_alignment.fasta"
VIM_FASTA = ROOT / "DMS_reference_sequences/VIM2_DMS_reference_aligned.fasta"
NDM_FASTA = ROOT / "DMS_reference_sequences/NDM1_DMS_reference_aligned.fasta"
VIM_XLSX = ROOT / "DMS/VIM2_DMS_fitness.xlsx"
NDM_XLSX = ROOT / "DMS/NDM1_DMS_fitness.xlsx"
OUT_JOINED = ROOT / "results/dms_energy_fitness_joined.csv"

from protein_analysis import (
    PackagePaths,
    check_package,
    dms_correlations,
    evaluate_random_mutants,
    fit_energy_entropy,
    load_dms_scores,
    load_mutant_scores,
    load_natural_scores,
    paper_checks,
    plot_ctx_mid,
    plot_energy_entropy_band,
    plot_mutant_displacement,
    prepare_ctx_mid,
    save_tables,
    select_seed_sequences,
    verify_model_cache,
)

paths = PackagePaths(ROOT)
DCA_TOKENS = "-ACDEFGHIKLMNPQRSTVWY"
DCA_TOKEN_TO_INDEX = {token: i for i, token in enumerate(DCA_TOKENS)}
print("Package root:", ROOT)
display(check_package(paths, require_model=RECOMPUTE_SCORES))

params = None
device = None

if RECOMPUTE_SCORES:
    if not DCA_PARAMS.is_file():
        raise FileNotFoundError(
            f"Model not found: {DCA_PARAMS}. It is available on request. "
            "Set RECOMPUTE_SCORES = False to run with cached values."
        )
    try:
        from adabmDCA.io import load_params
        from adabmDCA.statmech import compute_energy
    except ImportError:
        raise ImportError("Install adabmDCA: pip install adabmDCA")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Loading DCA model on", device, "...", flush=True)
    params = load_params(str(DCA_PARAMS), tokens=DCA_TOKENS, device=device)
    print("DCA model loaded.")
else:
    print("Using cached scores; the model is not loaded.")

STRICT_WT_MATCH = True
"""
    ),
    markdown(
        r"""## Load and validate the Potts model

The exact paper checkpoint is bundled in the text format expected by adabmDCA 0.7.5 in the `transformer_cuda` environment. Its tensors have shape $L\times q=222\times21$ for fields and $L\times q\times L\times q$ for couplings. Parsing the text checkpoint can take about one minute on first load."""
    ),
    code(
        """if RECOMPUTE_SCORES:
    print("Device:", device)
    print("Field shape:", tuple(params["bias"].shape))
    print("Coupling shape:", tuple(params["coupling_matrix"].shape))
else:
    print("Cached mode selected.")
    print("Natural cache:", paths.natural_cache)
    print("Mutant cache:", paths.mutant_cache)
    print("DMS cache:", paths.dms_cache)
"""
    ),
    markdown(
        r"""## Natural energy--entropy band

The fit uses all $5{,}725$ valid natural alignment sequences. Only this reference set determines $\lambda$."""
    ),
    code(
        """natural_raw = load_natural_scores(
    paths,
    recompute=RECOMPUTE_SCORES,
    params=params,
    device=device,
)
natural, fit_summary = fit_energy_entropy(natural_raw)

display(pd.DataFrame([fit_summary]).round(4))

if RECOMPUTE_SCORES:
    model_cache_check = verify_model_cache(natural, params, device, n_sequences=2)
    display(model_cache_check)
    assert model_cache_check.filter(like="abs_error").to_numpy().max() < 1e-3
else:
    print("Model/cache rescore check skipped in cached mode.")

plot_energy_entropy_band(
    natural,
    fit_summary,
    paths.results / "figure_natural_energy_entropy_band.pdf",
)
plt.show()
"""
    ),
    markdown(
        r"""## Random-mutation corruption detection

Three natural WT seeds are selected near $E=140$, $200$, and $260$. Each seed has 60 random mutants at every distance $k=1,\ldots,20$. A mutant is the positive class, so larger scores mean “more corrupted.” The same-$S_{\mathrm{loc}}$ control restricts natural comparators to $\pm5$ nats around the WT."""
    ),
    code(
        """mutants_raw = load_mutant_scores(
    paths,
    natural,
    recompute=RECOMPUTE_SCORES,
    params=params,
    device=device,
)
auroc_table, natural_scored, mutants_scored = evaluate_random_mutants(
    natural,
    mutants_raw,
    fit_summary["lambda"],
)
seeds = select_seed_sequences(natural_scored)

display(seeds[["seed_target", "seed_id", "seed_E", "seed_CDE", "seed_F"]])
display(
    auroc_table[
        [
            "Reference set",
            "Mutations",
            "AUROC($E$)",
            "AUROC(LLR)",
            "AUROC($F$)",
            "AUROC($F$, $S_{loc}$-level)",
        ]
    ].style.format(precision=3)
)

plot_mutant_displacement(
    natural_scored,
    mutants_scored,
    seeds,
    fit_summary,
    paths.results / "figure_random_mutant_displacement.pdf",
)
plt.show()
"""
    ),
    markdown(
        r"""## Experimental fitness DMS

The CTX-mid assays are `4ug/mL_CTX_37C` for VIM-2 and `16.0_CTX_score` for NDM-1. Correlations are reported within each sequence background and after pooling. The local correction improves cross-background calibration, but it does not increase the within-background resolution of individual substitutions."""
    ),
    code(
        """dms_scores = load_dms_scores(
    paths,
    fit_summary["lambda"],
    recompute=RECOMPUTE_SCORES,
    params=params,
    device=device,
)
ctx_mid = prepare_ctx_mid(dms_scores)
correlation_table = dms_correlations(ctx_mid)
display(correlation_table.style.format({"Pearson r": "{:.3f}", "Spearman rho": "{:.3f}"}))

plot_ctx_mid(
    ctx_mid,
    paths.results / "figure_ctx_mid_dms.pdf",
)
plt.show()
"""
    ),
    markdown(
        r"""## Reproduction checks and saved outputs

The paper reports band statistics and performance to two decimal places. The table below compares this run at that published precision."""
    ),
    code(
        """checks = paper_checks(fit_summary, auroc_table, correlation_table)
save_tables(paths, fit_summary, auroc_table, correlation_table, checks)

display(checks)
assert checks["Pass at paper precision"].all()

print("All paper-value checks passed.")
print("Tables and figures:", paths.results.resolve())
"""
    ),
]


notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python (transformer_cuda)",
            "language": "python",
            "name": "transformer_cuda",
        },
        "language_info": {
            "name": "python",
            "version": "3",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUTPUT.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
print(OUTPUT)
