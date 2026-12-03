"""Write the human-readable results from the saved analysis tables."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join(["---"]*len(headers)) + " |"]
                     + ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def main():
    r = ROOT / "results"
    fits = pd.read_csv(r / "natural_band_fits.tsv", sep="\t")
    stats = pd.read_csv(r / "matched_summary.tsv", sep="\t")
    metrics = pd.read_csv(r / "ranking_metrics.tsv", sep="\t")
    sensitivity = pd.read_csv(r / "matching_sensitivity.tsv", sep="\t")
    rows = []
    for _, s in stats[stats.cohort.eq("Netti_DCA")].iterrows():
        rows.append([s.scorer, s.coordinate, int(s.n_pairs),
                     f"{int(s.low_active)}/{int(s.n_pairs)} ({100*s.low_fraction:.1f}%)",
                     f"{int(s.high_active)}/{int(s.n_pairs)} ({100*s.high_fraction:.1f}%)",
                     f"{100*s.difference:+.1f} [{100*s.difference_ci_lower:+.1f}, {100*s.difference_ci_upper:+.1f}]",
                     f"{s.primary_holm_p:.2g}"])
    main_table = table(["Scoring model", "Matched variable", "Pairs", "Lower F active", "Higher F active",
                        "Difference, pp [95% CI]", "Holm p"], rows)
    fit_table = table(["Scorer", "λ", "Intercept C", "Natural E–CDE r", "E P90−P10", "F P90−P10"],
                      [[x.scorer, f"{x.lambda_:.4f}", f"{x.intercept:.4f}", f"{x.pearson_r:.4f}",
                        f"{x.energy_p10_p90:.2f}", f"{x.F_p10_p90:.2f}"] for x in fits.itertuples()])
    ranking_rows = []
    for scorer in fits.scorer:
        d = metrics[(metrics.cohort == "Netti_DCA") & (metrics.scorer == scorer)].set_index("score")
        ranking_rows.append([scorer, f"{d.loc['E','activity_AUROC']:.3f}",
                             f"{d.loc['F','activity_AUROC']:.3f}",
                             f"{d.loc['E','average_precision']:.3f}",
                             f"{d.loc['F','average_precision']:.3f}"])
    ranking_table = table(["Scorer", "AUROC −E", "AUROC −F", "AP −E", "AP −F"], ranking_rows)
    secondary_rows = []
    for cohort in ("Russ_DCA", "All_DCA"):
        for s in stats[(stats.cohort == cohort)].itertuples():
            secondary_rows.append([cohort, s.scorer, s.coordinate, int(s.n_pairs),
                                   f"{100*s.low_fraction:.1f}%", f"{100*s.high_fraction:.1f}%",
                                   f"{100*s.difference:+.1f} [{100*s.difference_ci_lower:+.1f}, {100*s.difference_ci_upper:+.1f}]"])
    secondary_table = table(["Cohort", "Scorer", "Matched", "Pairs", "Lower F", "Higher F", "Difference, pp [95% CI]"], secondary_rows)
    tight = sensitivity[(sensitivity.scorer == "bmDCA") & (sensitivity.bins == 6)
                        & (sensitivity.caliper_sd == .02)].set_index("coordinate")
    balance = stats[(stats.cohort == "Netti_DCA") & (stats.scorer == "bmDCA")].set_index("coordinate")
    report = f"""CM replication of Figures 3 and 9 from AAAI_FreeEnergy-10.pdf
Analysis date: 24 October 2026

**The measured CM designs support the matched-score hypothesis.** Using the
published bmDCA model, lower corrected scores select 19.8% active designs versus
7.6% at matched CDE, and 25.6% versus 4.3% at matched energy. These comparisons
control generating model and target divergence interval. All four scoring models
show a positive matched effect in the Netti dataset. Overall ranking performance
depends on the scoring model: the entropy correction improves bmDCA's AUROC but
reduces AUROC for the other three models in this dataset.

**Figures and how to read them**

- [Combined four-panel bmDCA figure](figures/fig3_fig9_cm_bmDCA_four_panel.png),
  [PDF](figures/fig3_fig9_cm_bmDCA_four_panel.pdf),
  [SVG](figures/fig3_fig9_cm_bmDCA_four_panel.svg): matched CDE above and matched
  energy below, scatter plots at left and pooled active-fraction bars at right.
  Its scatter plots highlight 16 representative pairs per row; bars use all pairs.
- [Figure 3: matched CDE, bmDCA](figures/fig3_cm_bmDCA.png),
  [PDF](figures/fig3_cm_bmDCA.pdf).
- [Figure 9: matched energy, bmDCA](figures/fig9_cm_bmDCA.png),
  [PDF](figures/fig9_cm_bmDCA.pdf).
- [Figure 3, all four scoring models](figures/fig3_cm.png),
  [PDF](figures/fig3_cm.pdf).
- [Figure 9, all four scoring models](figures/fig9_cm.png),
  [PDF](figures/fig9_cm.pdf).
- [All designs in E–CDE space, separated by study](figures/energy_cde_by_study.png).
- Russ bmDCA controls: [matched CDE](figures/fig3_cm_russ_bmDCA.png) and
  [matched E](figures/fig9_cm_russ_bmDCA.png).

The left panels place designs in the E–CDE plane, overlay the natural-reference
band, and mark matched lower-F selections in green stars and higher-F selections
in red diamonds. Middle panels report the measured active fraction in each
matching-variable quantile bin. Right panels regroup the same pairs by generating
model. Error bars on fractions are pointwise 95% Wilson intervals; titles show
the pooled paired difference and its 95% bootstrap interval. Each displayed n is
the number per arm, equivalently the number of matched pairs.

The original Figures 3 and 9 show image quality by inspection. This adaptation
replaces inspection with the experimentally measured fraction passing each
study's functionality criterion. It evaluates existing assayed designs; it does
not generate new sequences or new assay measurements.

**Definitions and calibration**

For an aligned sequence a with L=96 and q=21 (20 amino acids plus the gap),

```text
E(a) = −Σ_i h_i(a_i) − Σ_(i<j) J_ij(a_i,a_j)
P_i(b | a_−i) = softmax_b[h_i(b) + Σ_(j≠i) J_ij(b,a_j)]
S(a) = CDE_sum(a) = −Σ_i Σ_b P_i(b | a_−i) ln P_i(b | a_−i)
E_natural ≈ λ S_natural + C
F(a) = E(a) − λ S(a)
residual(a) = F(a) − C
```

All conditional probabilities use T=1. CDE is **summed over sites and measured
in nats**, following the AAAI protein example. The Netti paper describes average
CDE, and its archived mutability notebook uses base-2 entropies; copying those
values directly would change the scale. Converting between mean and sum, or bits
and nats, leaves F unchanged when λ is recalibrated consistently.

OLS is fitted independently for each frozen model using all 1,258 valid natural
alignment records, with no sequence weights and no activity labels. The source
FASTA contains 1,259 records; one has an X and is excluded, as in the authors'
filter for invalid residue symbols. Its identity is saved in
[excluded_natural_msa.tsv](results/excluded_natural_msa.tsv). All experimental
sequences retain the original 96 alignment columns, including gaps.

{fit_table}

E is the Potts Hamiltonian without log Z, which is constant within each model.
The intercept only changes the score origin, so ranking by F or its centered
residual is identical. Energy origins differ across models; scores are never
pooled across scoring models. CDE is a local mutational-permissiveness proxy,
not the model's global Shannon entropy and not a measured enzyme activity.

**Data and experimental comparisons**

All 5,758 local records are scored by each of the four models: 4,302 DCA designs,
326 Russ profile designs and 1,130 Russ natural variants. The primary comparison
uses the 2,684 Netti designs (367 active) because these share an experimental
classification procedure and were generated with the models supplied by the
linked paper. Russ's 1,618 DCA designs are analyzed separately; the combined
4,302-design comparison retains study-specific strata. Profile designs and
assayed natural controls are retained in score tables and separate comparison
rows. The profile designs have zero active labels, so they cannot establish a
within-library activity association.

Netti labels use the supplied null-mode 3-sigma functional classification.
Russ labels use the documented strict threshold on published rounded normalized
enrichment, >0.42. These thresholds are not assumed to define interchangeable
absolute activity scales. Variants absent from the measured dataset are never
counted as failures. Active fractions refer to this assay and its read-coverage
filter, rather than a universal property of an enzyme in every biological context.

**Matching and inference**

For Figure 3, split designs into six quantile bins of S. Within each bin and each
source stratum, take the bottom and top thirds of F. Match the two tails one to
one to minimize their S difference, with a maximum difference of 0.10 times the
cohort's SD of S. For Figure 9, repeat this procedure with E as the matching
coordinate. Hungarian assignment first maximizes the number of admissible
pairs, then minimizes the matching distance. Cells with fewer than six designs
are omitted; the middle third and unmatched candidates are not in the selected
tail comparison. Every sequence appears at most once within a comparison.

Netti strata are generating model × target divergence interval (20–25%, 40–45%,
60–65%). Russ strata additionally distinguish sampling temperature and training
regularization. Combined analyses keep the studies separate. Neither group
selection nor pair assignment uses activity or enrichment values. The selection
rules are fixed in code, but this is an exploratory analysis, not a preregistered
experiment.

Matching is approximate. For bmDCA the maximum accepted CDE difference is
{balance.loc['CDE','caliper']:.3f} nats (mean absolute difference
{balance.loc['CDE','mean_abs_match_distance']:.3f}); the energy caliper is
{balance.loc['E','caliper']:.3f} nats (mean absolute difference
{balance.loc['E','mean_abs_match_distance']:.3f}). Matching balance is included
in the result tables. At a stricter 0.02-SD caliper, the bmDCA effects remain
{100*tight.loc['CDE','difference']:+.1f} percentage points at matched CDE
(n={int(tight.loc['CDE','n_pairs'])} pairs) and
{100*tight.loc['E','difference']:+.1f} points at matched E
(n={int(tight.loc['E','n_pairs'])} pairs). Residual differences in the matching
coordinate therefore do not explain away the observed direction.

With λ>0, lower F at exactly fixed S is equivalent to lower E, while lower F at
exactly fixed E is equivalent to higher S. These are complementary controls.
Fixing **both** E and S fixes F and cannot test this ranking. The matched-S
control alone cannot demonstrate that F outperforms E; the matched-E control
tests the additional information in the entropy term.

Differences below are lower-F minus higher-F active fractions, in percentage
points. Their CIs resample complete matched pairs 10,000 times (seed 20261024).
P values are two-sided exact McNemar tests on discordant pairs, corrected by
Holm across the eight primary comparisons. These are sequence-level intervals;
they do not include uncertainty in learned parameters, λ, phylogenetic dependence
or biological replicate variation, and the CIs themselves are not multiplicity
adjusted.

{main_table}

**Global ranking is a separate question**

The following metrics use all 2,684 primary designs without tail selection.
Higher −E and −F predict activity; AP denotes average precision. The activity
prevalence is 13.7%. These descriptive metrics have no fitted activity parameters.

{ranking_table}

Only bmDCA improves both metrics in this pooled dataset. Positive effects within
matched groups do not imply that a fixed globally fitted correction is optimal
across every model, divergence interval and source distribution. The evidence
supports a conditional association between the corrected score and measured
function, and supports improved global ranking specifically for bmDCA here.
It does not establish a causal effect of mutability or uniform superiority of
F for all DCA models.

**Older designs and robustness**

{secondary_table}

Russ results are weaker and vary by scorer; bmDCA and edDCA retain positive
differences in both controls. Removing the three artificial Russ designs exactly
at the rounded 0.42 cutoff leaves the bmDCA effects positive. The other three
boundary records are natural controls. See
[russ_cutoff_sensitivity.tsv](results/russ_cutoff_sensitivity.tsv).

The matching sensitivity table varies the number of quantile bins (4, 6, 8)
and the caliper (0.02, 0.05, 0.10, 0.20 SD), without choosing settings by activity.
See [matching_sensitivity.tsv](results/matching_sensitivity.tsv) for pair counts,
effects and intervals. Target divergence is controlled by the supplied intervals;
exact divergence, sequence lineage, gap patterns and assay coverage can still
vary within them. Tail fractions describe the selected assayed designs, not an
unbiased estimate for every possible draw from each generative model.

**Provenance, validation and reuse**

The source of the target figures is the supplied
[AAAI_FreeEnergy-10.pdf](../AAAI_FreeEnergy-10.pdf), especially Eq. 9, Figure 3,
Appendix A.4 and Appendix E/Figure 9. CM models come from
[Netti et al.](https://arxiv.org/html/2605.03578v1) and
[the authors' repository](https://github.com/robertonetti/entropy-sparse-DCA/tree/85549bc66fa94f75dc5ba59ccbeba76430641bbf),
pinned to commit `85549bc66fa94f75dc5ba59ccbeba76430641bbf`.
The four `models/tested_models/*_params.zip` archives and
`data/naturals/CM_130530_MC.zip` are verified against their Git-LFS SHA-256 hashes.
The original local sequence/label provenance and cutoff caveats remain in
[README.txt](../README.txt) and [sequence_audit.tsv](../sequence_audit.tsv).

Checks confirm exact FASTA/label/audit agreement, one-to-one IDs and all original
counts; direct pairwise energy sums agree with the vectorized computation to
within 3×10⁻¹³; one-site conditional probabilities agree with exhaustive mutant
energies to within 3×10⁻¹⁴. Matching invariants and permutation of activity labels
verify phenotype-independent selection. See
[verification.json](results/verification.json).

The [README](README.md) gives commands to reproduce the scores, figures,
statistics and this report. Every selected sequence and partner is saved in
[matched_pairs.tsv](results/matched_pairs.tsv); all model scores and original
experimental metadata are in [scored_sequences.tsv](results/scored_sequences.tsv).
"""
    (ROOT / "REPORT.md").write_text(report)
    print("Wrote", ROOT / "REPORT.md")


if __name__ == "__main__":
    main()
