CHORISMATE MUTASE: TESTED SEQUENCES AND BINARY ACTIVITY LABELS
Retrieved and verified: 2026-10-22

FILES AND ORDER
artificial_designs.fasta: artificial designs from both studies, including Russ's
326 profile-model designs. Russ natural variants and Netti natural/standard-curve
controls are excluded from this file.
artificial_designs_labels.txt: one +1 or -1 per line, no heading or blank lines.
Line i labels FASTA record i (not physical FASTA line i).

russ_natural_variants.fasta: only the 1,130 tested natural variants in Russ Table S1.
russ_natural_variants_labels.txt: one label per FASTA record in the same order.

Each FASTA header names the paper, publication identifier, exact source file,
source row, model, label, and (for Russ) table and original construct number.
sequence_audit.tsv retains every original aligned sequence, ungapped sequence,
enrichment value, source URL, classification/rule, and output record number.
counts.json provides machine-readable totals and counts by model.
source_checksums.json records SHA-256 checksums of the five authoritative inputs.

COUNTS
                                      Sequences/labels      +1       -1
Russ 2020 bmDCA designs                          1618       482      1136
Russ 2020 profile designs                         326         0       326
Netti 2026 bmDCA designs                          712        99       613
Netti 2026 eaDCA designs                          719       109       610
Netti 2026 edDCA designs                          504        68       436
Netti 2026 meDCA designs                          749        91       658
ALL ARTIFICIAL DESIGNS                           4628       849      3779
RUSS NATURAL VARIANTS                            1130       414       716
TOTAL                                           5758      1263      4495

All 5,758 exported amino-acid sequences are distinct, including across files.
No deduplication, label averaging, or cross-study merging was necessary.

SEQUENCE REPRESENTATION
These are the original ALIGNED CM amino-acid domain sequences supplied in the
experimental tables, not full-length natural parent proteins or DNA sequences.
All records in both FASTA files have 96 alignment columns. Original alignment
gap characters '-' are retained exactly. No realignment was performed and no
residue was added, trimmed, corrected, or inferred. In particular, no initiator
methionine, vector sequence, affinity tag, or full-length parent protein was
appended. The audit file retains both aligned and ungapped versions. FASTA
sequences contain the 20 standard amino acids and alignment gaps.

LABEL DEFINITIONS AND IMPORTANT LIMITATION
+1 means functional according to the specified complementation-assay criterion;
-1 means not meeting that criterion under those experimental conditions.

Russ et al. (2020): labels were reconstructed from the original published
normalized relative enrichment ('norm r.e.') with the manuscript's strict rule:
  +1 if norm r.e. > 0.42; -1 otherwise.
The original spreadsheets contain values rounded to two decimal places and do
not provide a separate per-sequence functional/nonfunctional column. Thus these
are reproducible threshold labels from the published values, not recovered
unrounded Gaussian-mixture calls.

The strict rule yields 482 positive bmDCA designs, whereas the main text reports
481/1618. That one-sequence discrepancy cannot be resolved from the published
rounded values. No record or label was changed to force agreement with the text.
There are six records exactly at the rounded cutoff 0.42:
  Natural construct IDs: 114, 513, 531
  bmDCA construct IDs: 1514, 1688, 2100
All six are -1 under the strict rule and are explicitly flagged in FASTA headers
and in sequence_audit.tsv (at_rounded_cutoff=true). Their unrounded values and
original assay calls cannot be recovered with certainty from these tables.
All 326 profile designs are below the cutoff (maximum reported score 0.18).

Netti et al. (2026): the authors' explicit 'Null Mode 3Sigma Classification'
column was used directly: Functional => +1; Nonfunctional => -1. This is the
criterion in the paper's Methods/SI S3.3 and analysis notebook. The alternative
'Natural Gaussian Mixture Model Classification' column was not used. The CSVs
already exclude variants with fewer than 11 input reads. Only the artificial
model groups were retained. Designs missing from these measured-result files
were not labeled as failures or included as tested records.

AUTHORITATIVE SOURCES
1. Russ, W. P. et al. An evolution-based model for designing chorismate mutase
   enzymes. Science 369, 440-445 (2020). DOI: 10.1126/science.aba3304
   https://www.science.org/doi/10.1126/science.aba3304
   Original publisher downloads:
   https://www.science.org/doi/suppl/10.1126/science.aba3304/suppl_file/aba3304_table_s1.xlsx
   https://www.science.org/doi/suppl/10.1126/science.aba3304/suppl_file/aba3304_table_s2.xlsx
   https://www.science.org/doi/suppl/10.1126/science.aba3304/suppl_file/aba3304_table_s3.xlsx
   S1: 1,130 natural records; S2: 1,618 bmDCA records; S3: 326 profile records.
   Only numeric construct rows were read. Repeated headings, empty cells, and
   the inflated Excel used range in S2 were excluded.

2. Netti, R., Hinds, E., Calvanese, F., Ranganathan, R., Weigt, M., Zamponi, F.
   Expanding functional protein sequence space using high entropy generative
   models. arXiv:2605.03578v1 (2026).
   https://arxiv.org/abs/2605.03578v1
   https://arxiv.org/html/2605.03578v1
   Author repository: https://github.com/robertonetti/entropy-sparse-DCA
   Pinned commit: 85549bc66fa94f75dc5ba59ccbeba76430641bbf
   data/experiment/bmDCA_edDCA_eaDCA_CM_REdata.csv
   data/experiment/meDCA_CM_REdata.csv
   Validation: data_analysis/experiment.ipynb, plus original design FASTAs in
   data/artificial/tested_sequences/{bmDCA,eaDCA,edDCA,meDCA}.zip

CHECKS PERFORMED
- All Russ sequences and enrichment values were read from the original
  publisher XLSX files. S1/S2 also agree exactly with two independent CSV copies:
  PraljakReps/ProtWaveVAE (e8b6646d10c363369f7758844efc7bf100901c5e) and
  evedesignbio/evedesign (fa2bb93159815a533e433625e98c5379e3edc85f).
- All 3,074 Russ sequences also agree with the original sequences retained in
  the 'header' column of ProteinGym's archived raw Russ assay file. The archive
  was used only as a cross-check, never as the authoritative sequence or label
  source. Its 'mutant' and 'fullseq' columns alter some original domain sequences
  and were not used. Its binary labels also differ at the rounded cutoff.
  Archive: https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/indels_raw_DMS.zip
- All 2,684 Netti artificial sequences occur exactly (after gap removal) in the
  corresponding original author design FASTAs. Final CSV/manuscript model names
  were used; some older design filenames and headers use different internal names.
- All 12 model/divergence groups' labels match the literal functional vectors
  in the authors' experiment.ipynb, in the same order.
- Every output was reopened and checked for sequence/label order, exact source
  aligned sequence agreement, 96 alignment columns, valid amino-acid/gap
  alphabet, unique IDs, distinct sequences,
  valid labels, per-source totals, and absence of natural/assay controls in the
  artificial file.

The ZIP bundles the requested four files, this README, the audit/count/checksum
files, and copies of the five authoritative data inputs under sources/.
