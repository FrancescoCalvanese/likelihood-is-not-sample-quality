"""Build the compact TinyLlama analysis notebook without requiring nbformat."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "tinyllama_llr_auroc_upload_or_recompute.ipynb"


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
    code(
        '''# ============================================================
# FIRST CELL: choose how this notebook should run
# ============================================================

# "load" uses an existing three-file score cache.
# "recompute" generates new continuations from the three prompts below and
# repeats the exact same scoring, corruption, AUROC, and plotting analysis.
ANALYSIS_MODE = "load"  # @param ["load", "recompute"]

# LOAD_RUN_NAME = "" loads the bundled paper caches.
# To upload or reload another saved run, give it a short name such as
# "my_previous_run"; missing files are requested automatically in Colab.
LOAD_RUN_NAME = ""  # @param {type:"string"}
UPLOAD_IF_MISSING = True  # @param {type:"boolean"}

# Recomputed caches and results are written to separate folders under this name,
# so the bundled paper caches are never overwritten.
CUSTOM_RUN_NAME = "custom_prompts"  # @param {type:"string"}

# These labels define the three comparison groups for a recomputation.
LOW_S_PROMPT = "The months of the year are:"  # @param {type:"string"}
MEDIUM_S_PROMPT = "The Pythagorean theorem implies that"  # @param {type:"string"}
HIGH_S_PROMPT = "In a distant future"  # @param {type:"string"}
'''
    ),
    markdown(
        r"""# TinyLlama local-free-energy analysis

This notebook reproduces the TinyLlama text analyses from *Likelihood Is Not Sample Quality: Correcting Generative Model Scores for Local Entropy across Text, Images and Proteins*.

For a prompt-conditioned continuation with generated tokens $a_1,\ldots,a_T$, TinyLlama supplies the mean continuation surprisal

$$
E=-\frac{1}{T}\sum_{t=1}^{T}\log p_\theta(a_t\mid \mathrm{prompt},a_{<t})
$$

and the mean next-token emission entropy

$$
S_{\mathrm{loc}}
=-\frac{1}{T}\sum_{t=1}^{T}\sum_{v\in\mathcal V}
p_\theta(v\mid \mathrm{prompt},a_{<t})
\log p_\theta(v\mid \mathrm{prompt},a_{<t}).
$$

The prompt is visible as conditioning context, but prompt tokens are excluded from both averages. The pooled uncorrupted continuations fix

$$
E \simeq \lambda S_{\mathrm{loc}}+C,
\qquad
F=E-\lambda S_{\mathrm{loc}}.
$$

The workflow below reproduces:

1. the shared continuation-only energy-entropy band for three prompt regimes;
2. corruption detection after one two-word swap within each continuation;
3. the word-unigram likelihood-ratio baseline;
4. pooled-natural and same-prompt AUROC controls.

Choose `load` or `recompute` in the first cell. Load mode does not load TinyLlama or check CUDA because no model is needed. Recompute mode first forces the complete model onto `cuda:0`; it falls back to CPU only when CUDA is unavailable or the CUDA load fails."""
    ),
    markdown(
        r"""## Model availability and execution mode

Pretrained checkpoint: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`.

The 1.1B-parameter checkpoint is not bundled with the code package. The complete derived score caches are supplied in `model_and_cached_files/`, so all paper analyses run below the AAAI package-size limit.

In the first cell:

- `ANALYSIS_MODE = "load"` reads the bundled caches, a previous named run, or three uploaded cache files.
- `ANALYSIS_MODE = "recompute"` downloads the checkpoint, generates 100 continuations for each selected prompt, and reruns the identical analysis.

Every recomputation is stored under `model_and_cached_files/custom_runs/<CUSTOM_RUN_NAME>/`, with results under `results/custom_runs/<CUSTOM_RUN_NAME>/`. The bundled caches are not overwritten."""
    ),
    code(
        """from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display


def locate_package_root():
    cwd = Path.cwd().resolve()
    candidates = [
        cwd,
        cwd / "replication/tinyllama",
        cwd / "tiny_llama_final",
    ]
    for parent in cwd.parents:
        candidates.extend(
            [
                parent,
                parent / "replication/tinyllama",
                parent / "tiny_llama_final",
            ]
        )

    for candidate in candidates:
        if (
            (candidate / "tinyllama_analysis.py").is_file()
            and (candidate / "model_and_cached_files").is_dir()
        ):
            return candidate

    raise FileNotFoundError(
        "Could not locate the TinyLlama experiment folder. Keep this notebook "
        "inside that folder or launch Jupyter from its parent."
    )


ROOT = locate_package_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tinyllama_analysis import (
    CORRUPTED_FILENAME,
    CORRUPTION_LOG_FILENAME,
    NATURAL_FILENAME,
    PackagePaths,
    RecomputeConfig,
    check_package,
    evaluate_corruptions,
    fit_energy_entropy,
    load_corrupted_scores,
    load_natural_scores,
    paper_checks,
    plot_energy_entropy_band,
    plot_low_prompt_corruption,
    prepare_recompute_runtime,
    publication_auroc_table,
    save_natural_scores,
    save_outputs,
    verify_model_cache,
)

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

mode = str(ANALYSIS_MODE).strip().lower()
if mode not in {"load", "recompute"}:
    raise ValueError("ANALYSIS_MODE must be exactly 'load' or 'recompute'.")

RECOMPUTE_SCORES = mode == "recompute"
run_name = (
    str(CUSTOM_RUN_NAME).strip()
    if RECOMPUTE_SCORES
    else str(LOAD_RUN_NAME).strip()
)
if RECOMPUTE_SCORES and not run_name:
    raise ValueError("CUSTOM_RUN_NAME cannot be empty in recompute mode.")

paths = PackagePaths(ROOT, run_name=run_name)
config = RecomputeConfig(
    prompts=(
        str(LOW_S_PROMPT).strip(),
        str(MEDIUM_S_PROMPT).strip(),
        str(HIGH_S_PROMPT).strip(),
    )
)
print("Package root:", ROOT)
print("Analysis mode:", mode)
print("Run name:", run_name or "bundled paper caches")

runtime = None
if RECOMPUTE_SCORES:
    paths.cache_dir.mkdir(parents=True, exist_ok=True)
    paths.results.mkdir(parents=True, exist_ok=True)
    display(pd.DataFrame({
        "Prompt group": ["low_S", "medium_S", "high_S"],
        "Prompt": config.prompts,
    }))
    runtime = prepare_recompute_runtime(paths, config)
else:
    try:
        inventory = check_package(paths)
    except FileNotFoundError:
        if not UPLOAD_IF_MISSING:
            raise
        try:
            from google.colab import files
        except ImportError as exc:
            raise FileNotFoundError(
                f"Cache files are missing from {paths.cache_dir}. "
                "Place the three files there, or run in Colab with "
                "UPLOAD_IF_MISSING = True."
            ) from exc

        required = [
            NATURAL_FILENAME,
            CORRUPTION_LOG_FILENAME,
            CORRUPTED_FILENAME,
        ]
        print("Upload these three cache files in one selection:")
        for filename in required:
            print(" ", filename)
        uploaded = files.upload()
        paths.cache_dir.mkdir(parents=True, exist_ok=True)
        for filename in required:
            if filename in uploaded:
                (paths.cache_dir / filename).write_bytes(uploaded[filename])
        inventory = check_package(paths)

    display(inventory)
    print("Using cached scores; TinyLlama is not loaded.")
"""
    ),
    markdown(
        r"""## Continuation energy-entropy band

The reference set is the pooled set of valid uncorrupted continuations from the low-, intermediate-, and high-entropy prompts. Only this reference set determines $\lambda$. The cache records the scoring convention as `prompt_conditioned_continuation_only`."""
    ),
    code(
        """natural_raw = load_natural_scores(
    paths,
    recompute=RECOMPUTE_SCORES,
    runtime=runtime,
    config=config,
)
natural, fit_summary = fit_energy_entropy(natural_raw)

if RECOMPUTE_SCORES:
    save_natural_scores(natural, paths)
    model_cache_check = verify_model_cache(natural, runtime, config)
    display(model_cache_check)
    assert model_cache_check.filter(like="abs_error").to_numpy().max() < 1e-3
else:
    print("Model/cache rescore check skipped in cached mode.")

display(pd.DataFrame([fit_summary]).round(4))
display(
    natural.groupby("prompt_group")[
        ["E_per_token", "S_per_token", "F"]
    ].agg(["count", "mean"]).reindex(["low_S", "medium_S", "high_S"]).round(4)
)

plot_energy_entropy_band(natural, fit_summary, paths.band_figure)
plt.show()
"""
    ),
    markdown(
        r"""## Two-word-swap corruption detection

Each corrupted sample swaps one pair of eligible words within the generated continuation. The prompt is unchanged. The construction is apostrophe-safe and preserves both the word multiset and the word-unigram score exactly.

All scores use the direction "larger means more likely corrupted":

| Score | Definition | Normalization |
|---|---|---|
| $E$ | TinyLlama negative log likelihood | per continuation token |
| $\mathrm{LLR}$ | $E_{\mathrm{word}}-E_{\mathrm{unigram}}$ | per word |
| $F$ | $E-\lambda S_{\mathrm{loc}}$ | per continuation token |

The first three AUROCs compare each corrupted prompt group with the pooled natural reference. The $S_{\mathrm{loc}}$-level control compares $F$ with uncorrupted continuations from the same prompt only."""
    ),
    code(
        """corruption_log, corrupted, invariance = load_corrupted_scores(
    paths,
    natural,
    fit_summary["lambda"],
    recompute=RECOMPUTE_SCORES,
    runtime=runtime,
    config=config,
)
results = evaluate_corruptions(
    natural,
    corrupted,
    fit_summary["lambda"],
)

print("Unigram-invariance check:", invariance)
display(publication_auroc_table(results).style.format(precision=3))

plot_low_prompt_corruption(natural, corrupted, paths.corruption_figure)
plt.show()
"""
    ),
    markdown(
        r"""## Reproduction checks and saved outputs

For the bundled run, the table below checks the continuation-only results at the paper's two-decimal precision. Custom-prompt runs execute and save the same statistics, tables, and figures, but the bundled-value assertion is intentionally skipped because their expected values are different."""
    ),
    code(
        """checks = paper_checks(fit_summary, results)
save_outputs(paths, fit_summary, results, checks)

if not paths.run_name:
    display(
        checks[
            [
                "Section",
                "Metric",
                "Expected (2 d.p.)",
                "Observed (2 d.p.)",
                "Pass at paper precision",
            ]
        ]
    )
    assert checks["Pass at paper precision"].all()
    print("All bundled paper-value checks passed.")
else:
    print(
        "Custom run complete. Bundled paper-value assertions were skipped, "
        "as expected for new prompts."
    )

print("Tables and figures:", paths.results.resolve())
"""
    ),
]

for index, cell in enumerate(cells):
    cell["id"] = f"cell-{index:02d}"


notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.11",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUTPUT.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
print(OUTPUT)
