# Protein free-energy replication

This self-contained folder reproduces the protein-only analyses from *Likelihood Is Not Sample Quality: Correcting Generative Model Scores for Local Entropy across Text, Images and Proteins*.

It contains the natural multiple-sequence alignment, the aligned VIM-2 and NDM-1 DMS reference sequences, both DMS spreadsheets, score caches, the paper PDF, one compact notebook, and a reusable Python module. The optional beta-lactamase bmDCA parameters are kept with the caches in `model_and_cached_files/`.

## Run

From this directory:

```bash
python -m pip install -r requirements.txt
jupyter lab protein_free_energy_analysis.ipynb
```

Install the pinned publication requirements in a clean Python 3.11 environment and run the notebook from top to bottom. The supplied notebook is already executed with figures embedded. Cached mode is the default and does not load or require the model.

The model file is available on request. It may be omitted from the AAAI code package to avoid an external download link and keep the submitted code below 50 MB; all paper analyses still run from the supplied cached values.

To rescore the full natural alignment, all random mutants, and both DMS maps, set:

```python
RECOMPUTE_SCORES = True
```

Full rescoring is substantially slower and a CUDA device is strongly recommended.

For a command-line check that does not load the model:

```bash
python verify_package.py
```

For the additional checkpoint/cache check:

```bash
python verify_package.py --model-check
```

## Included analyses

- Fit $E \simeq \lambda S_{\mathrm{loc}}+C$ on $5{,}725$ natural beta-lactamases.
- Compute $F=E-\lambda S_{\mathrm{loc}}$ and the independent-site baseline $\mathrm{LLR}=E-E_{\mathrm{profile}}$.
- Evaluate random-mutant detection for WT backgrounds near $E=140$, $200$, and $260$.
- Repeat $F$ evaluation against natural sequences within $\pm5$ nats of WT $S_{\mathrm{loc}}$.
- Reproduce the VIM-2/NDM-1 CTX-mid correlations for raw $E$ and corrected $F$.
- Save publication-ready PDF figures and CSV tables under `results/`.

## Layout

```text
replication/beta_lactamase_dca/
├── protein_free_energy_analysis.ipynb
├── protein_analysis.py
├── verify_package.py
├── requirements.txt
├── DMS/
├── model_and_cached_files/
├── natural_sequence_alignment/
├── DMS_reference_sequences/
├── paper/
└── results/
```

Folder roles are explicit:

- `natural_sequence_alignment/` contains the natural B1 beta-lactamase training alignment.
- `DMS_reference_sequences/` contains the aligned VIM-2 and NDM-1 sequence backgrounds used to construct and score the DMS variants. These are distinct from the three natural-sequence WT seeds used in the energy-band mutation analysis.
- `DMS/` contains the two experimental fitness spreadsheets.
- `model_and_cached_files/` contains the optional large bmDCA model and derived score caches.
- `results/` contains regenerated figures and summary tables.

The cached tables are derived data, not replacements for the raw inputs. The complete recomputation path is implemented in `protein_analysis.py`.

The original DMS notebook used a DMS-reference-centered working table that existed in its live kernel but was not saved as a source cell. The reconstruction is explicit in `prepare_ctx_mid`: it retains the source notebook's $+0.255$ NDM offset. This constant leaves both within-protein correlations unchanged and reproduces the paper's pooled correlations.
