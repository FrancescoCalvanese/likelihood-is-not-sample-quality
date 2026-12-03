CM energy–entropy analysis

The combined four-panel bmDCA figure is available as
[PNG](figures/fig3_fig9_cm_bmDCA_four_panel.png),
[PDF](figures/fig3_fig9_cm_bmDCA_four_panel.pdf), and
[SVG](figures/fig3_fig9_cm_bmDCA_four_panel.svg).
It places matched-CDE and matched-energy comparisons in the upper and lower
rows, with energy–CDE scatter plots at left and active-fraction bars at right.
The scatter plots highlight 16 representative pairs per row; the bars use all
matched pairs. The [caption](figures/fig3_fig9_cm_bmDCA_four_panel_caption.txt)
gives the full definitions. Regenerate it with
`.venv/bin/python cm_free_energy/plot_four_panel.py` from the parent directory.
Clean versions for both bmDCA and meDCA are also in
[4 plots analysis](<../4 plots analysis>), with PNG, PDF and SVG exports.
The left panels omit bin guides and pair connectors. To regenerate either
version in that folder, use `--scorer bmDCA` or `--scorer meDCA` and
`--output-dir '4 plots analysis'` with `plot_four_panel.py`.

Read [REPORT.md](REPORT.md) for findings, methods, interpretation and limitations.
The main outputs are [Figure 3](figures/fig3_cm_bmDCA.png) and
[Figure 9](figures/fig9_cm_bmDCA.png), with PDF versions beside them.
The unsuffixed figures show all four scoring models. The `russ_bmDCA` figures
show the older study separately. `energy_cde_by_study` includes all 4,628 designs,
including the 326 inactive profile controls.

From the parent directory, reproduce the analysis with Python 3.12:

```bash
python3 -m venv .venv
.venv/bin/pip install -r cm_free_energy/requirements-lock.txt
python3 cm_free_energy/download_sources.py
.venv/bin/python cm_free_energy/score.py
.venv/bin/python cm_free_energy/analyze.py
.venv/bin/python cm_free_energy/verify.py
.venv/bin/python cm_free_energy/write_report.py
```

`score.py` checks FASTA/label/audit agreement, loads the exact published Potts
parameters and evaluates energy and summed CDE. `analyze.py` performs matching,
activity comparisons, sensitivity analyses and figure generation. `verify.py`
checks the energy convention against direct pair sums and exhaustive one-site
mutants, and confirms that permuting activity labels does not change matching.

The source manifest pins upstream downloads to commit
`85549bc66fa94f75dc5ba59ccbeba76430641bbf` and verifies their SHA-256 hashes.
No existing input files are modified. Derived `.npz` parameter caches can be
removed and will be rebuilt from the checked ZIP archives.

`results/scored_sequences.tsv` retains all original audit fields and adds an
activity indicator and E, CDE, F, and centered residual for every scoring model.
`matched_pairs.tsv` identifies every selected sequence and its partner;
`matched_summary.tsv` contains counts, rates, uncertainty and matching balance;
`matched_by_bin.tsv` gives the plotted bin-level values. Additional tables cover
score rankings, matching tolerances and the Russ rounded-cutoff sensitivity.

No model is retrained and no coefficient, matching selection or calibration
uses activity labels. The models and training MSA are downloaded from
[the authors' repository](https://github.com/robertonetti/entropy-sparse-DCA),
linked by [Netti et al.](https://arxiv.org/html/2605.03578v1).
