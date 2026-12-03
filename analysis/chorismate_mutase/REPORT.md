CM replication of Figures 3 and 9 from AAAI_FreeEnergy-10.pdf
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

| Scorer | λ | Intercept C | Natural E–CDE r | E P90−P10 | F P90−P10 |
| --- | --- | --- | --- | --- | --- |
| bmDCA | 1.0593 | -485.8368 | 0.9066 | 35.65 | 14.96 |
| meDCA | 1.1234 | -26.5964 | 0.9586 | 63.31 | 16.69 |
| eaDCA | 1.8658 | -123.3272 | 0.9092 | 50.52 | 20.77 |
| edDCA | 1.3892 | -509.8415 | 0.9474 | 72.65 | 20.51 |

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
2.779 nats (mean absolute difference
1.296); the energy caliper is
3.668 nats (mean absolute difference
1.333). Matching balance is included
in the result tables. At a stricter 0.02-SD caliper, the bmDCA effects remain
+11.4 percentage points at matched CDE
(n=508 pairs) and
+22.9 points at matched E
(n=593 pairs). Residual differences in the matching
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

| Scoring model | Matched variable | Pairs | Lower F active | Higher F active | Difference, pp [95% CI] | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| bmDCA | CDE | 738 | 146/738 (19.8%) | 56/738 (7.6%) | +12.2 [+9.1, +15.4] | 7e-13 |
| bmDCA | E | 771 | 197/771 (25.6%) | 33/771 (4.3%) | +21.3 [+18.0, +24.5] | 6.7e-35 |
| meDCA | CDE | 665 | 133/665 (20.0%) | 45/665 (6.8%) | +13.2 [+9.6, +16.8] | 2.1e-12 |
| meDCA | E | 827 | 185/827 (22.4%) | 42/827 (5.1%) | +17.3 [+14.1, +20.4] | 1.9e-25 |
| eaDCA | CDE | 602 | 117/602 (19.4%) | 57/602 (9.5%) | +10.0 [+6.3, +13.6] | 2.2e-07 |
| eaDCA | E | 803 | 162/803 (20.2%) | 72/803 (9.0%) | +11.2 [+7.8, +14.6] | 2.3e-10 |
| edDCA | CDE | 651 | 131/651 (20.1%) | 55/651 (8.4%) | +11.7 [+8.1, +15.2] | 5.7e-10 |
| edDCA | E | 807 | 194/807 (24.0%) | 35/807 (4.3%) | +19.7 [+16.6, +22.9] | 2e-31 |

**Global ranking is a separate question**

The following metrics use all 2,684 primary designs without tail selection.
Higher −E and −F predict activity; AP denotes average precision. The activity
prevalence is 13.7%. These descriptive metrics have no fitted activity parameters.

| Scorer | AUROC −E | AUROC −F | AP −E | AP −F |
| --- | --- | --- | --- | --- |
| bmDCA | 0.791 | 0.847 | 0.326 | 0.473 |
| meDCA | 0.786 | 0.738 | 0.323 | 0.261 |
| eaDCA | 0.787 | 0.667 | 0.332 | 0.190 |
| edDCA | 0.777 | 0.660 | 0.293 | 0.192 |

Only bmDCA improves both metrics in this pooled dataset. Positive effects within
matched groups do not imply that a fixed globally fitted correction is optimal
across every model, divergence interval and source distribution. The evidence
supports a conditional association between the corrected score and measured
function, and supports improved global ranking specifically for bmDCA here.
It does not establish a causal effect of mutability or uniform superiority of
F for all DCA models.

**Older designs and robustness**

| Cohort | Scorer | Matched | Pairs | Lower F | Higher F | Difference, pp [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| Russ_DCA | bmDCA | CDE | 445 | 36.4% | 29.0% | +7.4 [+2.0, +12.8] |
| Russ_DCA | bmDCA | E | 445 | 39.3% | 29.9% | +9.4 [+3.8, +15.1] |
| Russ_DCA | meDCA | CDE | 462 | 30.3% | 27.7% | +2.6 [-2.6, +7.8] |
| Russ_DCA | meDCA | E | 458 | 28.8% | 26.4% | +2.4 [-2.6, +7.4] |
| Russ_DCA | eaDCA | CDE | 444 | 31.8% | 27.5% | +4.3 [-0.9, +9.7] |
| Russ_DCA | eaDCA | E | 450 | 30.9% | 32.4% | -1.6 [-7.1, +3.8] |
| Russ_DCA | edDCA | CDE | 466 | 35.0% | 24.0% | +10.9 [+5.8, +15.9] |
| Russ_DCA | edDCA | E | 428 | 33.6% | 23.8% | +9.8 [+4.7, +15.0] |
| All_DCA | bmDCA | CDE | 1194 | 26.5% | 15.6% | +11.0 [+8.3, +13.7] |
| All_DCA | bmDCA | E | 1206 | 28.4% | 12.3% | +16.1 [+13.3, +19.0] |
| All_DCA | meDCA | CDE | 1109 | 24.3% | 15.8% | +8.6 [+5.6, +11.6] |
| All_DCA | meDCA | E | 1272 | 24.1% | 11.6% | +12.4 [+9.7, +15.2] |
| All_DCA | eaDCA | CDE | 1048 | 25.0% | 16.5% | +8.5 [+5.4, +11.5] |
| All_DCA | eaDCA | E | 1217 | 23.6% | 15.4% | +8.1 [+5.2, +11.1] |
| All_DCA | edDCA | CDE | 1054 | 26.9% | 15.1% | +11.9 [+8.9, +14.9] |
| All_DCA | edDCA | E | 1228 | 26.7% | 10.2% | +16.5 [+13.8, +19.3] |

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
