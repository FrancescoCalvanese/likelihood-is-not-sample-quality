# Likelihood Is Not Sample Quality

Code and data for *Likelihood Is Not Sample Quality: Correcting Generative Model Scores
for Local Entropy across Text, Images and Proteins* (AAAI-27).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24792854.svg)](https://doi.org/10.5281/zenodo.24792854)

The paper argues that the likelihood of a generative model conflates the quality of a
sample with the local multiplicity of plausible states around it, and studies the
entropy-corrected score

```
F(x) = E(x) - lambda * S_loc(x),        E(x) = -log p_theta(x)
```

where `S_loc` is a local-entropy proxy and `lambda` is fitted by regressing `E` on
`S_loc` over reference data.

![Sample quality at matched local entropy, for MNIST and CIFAR-10](docs/quality_matched_entropy.png)

*Generated samples at matched local entropy. Within bins of `S_loc`, the samples with the
lowest `F` (green stars, panels B and E) are cleaner and more coherent than those with the
highest `F` (red diamonds, panels C and F), although the two groups have the same
complexity.*

![Measured activity of designed chorismate mutases at matched energy](docs/protein_activity.png)

*Measured enzymatic activity of 2,684 designed chorismate mutases. Among designs matched in
energy, those with lower `F`, which at fixed `E` means higher local entropy, are active
25.6% of the time against 4.3% for the higher-`F` members of the same pairs.*

## Layout

```
analysis/        one directory per analysis, each self-contained
replication/     the model/scoring packages the analyses build on
figures/         scripts that produce the figures of the paper
```

### analysis/

| Directory | What it computes |
|---|---|
| `protein_baselines/` | Wild-type-relative baselines, typicality, gap-content control and DMS correlations for beta-lactamase |
| `chorismate_mutase/` | Scoring of assayed chorismate-mutase designs, matched comparisons against measured activity, activity AUROC |
| `text_ancestral_sampling/` | TinyLlama continuations for 60 prompts under ancestral and truncated sampling; band fit and corruption AUROCs |
| `text_locally_typical/` | Locally typical scoring on the continuations of the main text |
| `text_llm_judge/` | Independent quality ratings of the continuations by a stronger language model |
| `text_matched_pairs/` | Judged matched pairs of continuations |
| `text_oracle_centering/` | Prompt-centred energy as an oracle baseline |
| `cifar_input_complexity/` | Per-image DDPM variational bound and lossless code lengths; input-complexity comparison |
| `cifar_quality_metrics/` | Classifier confidence, precision, realism and FID of score-selected subsets |
| `cifar_model_entropy/` | A model-derived local entropy for the DDPM, as an alternative to the codec proxy |
| `gmm_tempered_populations/` | Gaussian mixture: band and predicted macrostate populations under tempering |
| `gmm_imbalance/` | Gaussian mixture with unbalanced macrostate frequencies, with the exact local entropy |
| `profile_mixture/` | Mixture of profile models of beta-lactamases: band and tempered populations |
| `corruption_displacement/` | How far corruptions move off the band; within-macrostate spread of the entropy proxy |
| `intra_macrostate_consistency/` | Whether the corrected score preserves the energy order inside a macrostate |
| `variance_reduction/` | Held-out and leave-one-macrostate-out calibration of `lambda` |
| `runtime/` | Cost of computing the entropy proxies |

Each directory keeps the result tables it produced, so the analyses can be inspected
without rerunning them.

### replication/

| Directory | Contents |
|---|---|
| `beta_lactamase_dca/` | Potts/DCA scoring of natural sequences, random mutants and DMS variants |
| `tinyllama/` | TinyLlama scoring of generated continuations and their corruptions |
| `cifar10_ddpm/` | Denoising-error and compressed-size scoring of CIFAR-10 and SVHN images |

## Large files

Model parameters and image tensors above 20 MB are not kept in git. They are either
downloaded by the scripts that need them (`analysis/chorismate_mutase/download_sources.py`,
the Hugging Face checkpoint `google/ddpm-cifar10-32`) or available in the archived
release at [doi.org/10.5281/zenodo.24792854](https://doi.org/10.5281/zenodo.24792854). The analyses that only read cached score tables run
without them.

## Requirements

Python 3.10 or later, see `requirements.txt`. The text and image analyses need a GPU;
the protein, mixture-model and table-level analyses run on CPU in minutes.

```
pip install -r requirements.txt
```

## Reproducing

Every script writes its outputs next to itself and prints the numbers it produces. Run
them from their own directory, for example:

```
cd analysis/gmm_imbalance && python gmm_imbalance_exact_sloc.py
cd analysis/protein_baselines && python protein_baselines.py
```

Scripts that depend on another analysis say so in their module docstring.

## Citation

```bibtex
@inproceedings{calvanese2027likelihood,
  title     = {Likelihood Is Not Sample Quality: Correcting Generative Model Scores
               for Local Entropy across Text, Images and Proteins},
  author    = {Calvanese, Francesco and Fernandez-de-Cossio-Diaz, Jorge and
               Rosset, Lorenzo and Weigt, Martin and Zamponi, Francesco},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

Code is released under the MIT License (see `LICENSE`). Sequence data and experimental
activity labels come from the studies cited in the paper and remain under their original
terms.
