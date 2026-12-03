# TinyLlama free-energy replication

This self-contained folder reproduces the TinyLlama text analyses from *Likelihood Is Not Sample Quality: Correcting Generative Model Scores for Local Entropy across Text, Images and Proteins*.

The prompt conditions TinyLlama, but all reported energy and local-entropy averages include continuation tokens only. Word-swap corruptions are also confined to the continuation. This convention is recorded in every score cache as `prompt_conditioned_continuation_only`.

## Run

From this directory:

```bash
python -m pip install -r requirements.txt
jupyter lab tinyllama_llr_auroc_upload_or_recompute.ipynb
```

Run the notebook from top to bottom. Its first cell is the control panel:

- `ANALYSIS_MODE = "load"` uses the bundled caches, a previous named run, or requests three missing cache files in Colab.
- `ANALYSIS_MODE = "recompute"` uses the three low-, medium-, and high-entropy prompts entered in that cell, generates new continuations, and repeats the exact same analysis.

The default load mode does not load TinyLlama, access Hugging Face, or require a GPU. The supplied notebook is already executed with figures embedded.

For a new analysis, select recompute and edit the prompts:

```python
ANALYSIS_MODE = "recompute"
CUSTOM_RUN_NAME = "my_prompts"
LOW_S_PROMPT = "..."
MEDIUM_S_PROMPT = "..."
HIGH_S_PROMPT = "..."
```

Full recomputation downloads `TinyLlama/TinyLlama-1.1B-Chat-v1.0` and is substantially slower. It prints the PyTorch/CUDA diagnostics and NVIDIA GPU name, then explicitly places the complete model on `cuda:0`. CPU is used only if CUDA is unavailable or the CUDA model load fails. Sampling uses 100 continuations for each prompt, at temperature 1.0, top-p 0.95, top-k 50, and at most 60 new tokens. Custom caches and results are saved under `custom_runs/<CUSTOM_RUN_NAME>/`, so the bundled paper run is never overwritten.

For a fast command-line check that never loads the model:

```bash
python verify_package.py
```

For an optional two-sequence checkpoint/cache comparison:

```bash
python verify_package.py --model-check
```

To validate a completed custom run without comparing it against the bundled
paper values:

```bash
python verify_package.py --run-name my_prompts
```

## Included analyses

- Fit the pooled continuation-only relation \(E \simeq \lambda S_{\mathrm{loc}}+C\).
- Compute \(F=E-\lambda S_{\mathrm{loc}}\).
- Corrupt each continuation with an apostrophe-safe two-word swap.
- Evaluate raw energy, the SlimPajama unigram LLR, and corrected free energy.
- Report both pooled-natural and same-prompt comparisons.
- Verify the cached results against the paper values at two-decimal precision.
- Save publication-ready PDF figures and CSV tables under `results/`.

## Layout

```text
replication/tinyllama/
├── tinyllama_llr_auroc_upload_or_recompute.ipynb
├── tinyllama_analysis.py
├── verify_package.py
├── requirements.txt
├── model_and_cached_files/
│   ├── TinyLlama_sampled_generations_energy_entropy-4.csv
│   ├── TinyLlama_corrupted_all_prompts_log.csv
│   ├── TinyLlama_corrupted_all_prompts_unconditioned_scores.csv
│   ├── unigram_slimpajama.json.gz
│   └── custom_runs/
├── results/
│   └── custom_runs/
```

The third cache retains its historical filename for compatibility, but its `scoring_semantics` column confirms that its values are prompt-conditioned and continuation-only. The cache validator rejects older or incompatible scoring conventions.
