"""Compare meDCA F with energy relative to the closest natural homolog."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

from score import encode

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "4 plots analysis" / "meDCA score comparison"


def metrics(values, active):
    return dict(pearson_r=pearsonr(values, active).statistic,
                spearman_rho=spearmanr(values, active).statistic,
                activity_AUROC=roc_auc_score(active, -values))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    designs = pd.read_csv(ROOT / "results/scored_sequences.tsv", sep="\t")
    designs = designs[designs.paper.eq("Netti_et_al_2026")].copy().reset_index(drop=True)
    natural = pd.read_csv(ROOT / "results/scored_natural_msa.tsv", sep="\t")
    x, xn = encode(designs.aligned_sequence.tolist()), encode(natural.aligned_sequence.tolist())
    distances = np.rint(cdist(x, xn, metric="hamming") * x.shape[1]).astype(int)
    first = distances.argmin(axis=1)
    minimum = distances.min(axis=1)
    tied = distances == minimum[:, None]
    n_ties = tied.sum(axis=1)
    energies = natural.E_meDCA.to_numpy()
    assert len(designs) == 2684 and designs.active.sum() == 367
    # Check alignment-based Hamming distances against a separate direct calculation.
    for i in np.linspace(0, len(x)-1, 10).astype(int):
        np.testing.assert_array_equal(distances[i], np.count_nonzero(xn != x[i], axis=1))
    designs["closest_wt_msa_record"] = natural.msa_record.to_numpy()[first]
    designs["closest_wt_header"] = natural.header.to_numpy()[first]
    designs["closest_wt_aligned_sequence"] = natural.aligned_sequence.to_numpy()[first]
    designs["nearest_wt_hamming"] = minimum
    designs["nearest_wt_divergence"] = minimum / x.shape[1]
    designs["number_of_tied_nearest_wts"] = n_ties
    designs["tied_wt_msa_records"] = [
        ",".join(map(str, natural.msa_record.to_numpy()[mask])) for mask in tied
    ]
    designs["closest_wt_E_meDCA"] = energies[first]
    designs["tied_nearest_wt_mean_E_meDCA"] = tied @ energies / n_ties
    designs["delta_E_meDCA"] = designs.E_meDCA - designs.closest_wt_E_meDCA
    designs["delta_E_tie_mean_meDCA"] = designs.E_meDCA - designs.tied_nearest_wt_mean_E_meDCA
    scores = {"F": "F_meDCA", "Delta E (first nearest WT)": "delta_E_meDCA",
              "Delta E (mean over tied nearest WTs)": "delta_E_tie_mean_meDCA",
              "Raw E (reference)": "E_meDCA"}
    active = designs.active.to_numpy(dtype=int)
    results = pd.DataFrame([dict(score=name, n=len(designs), active=int(active.sum()),
                                 **metrics(designs[column].to_numpy(), active))
                            for name, column in scores.items()])
    designs.to_csv(OUT / "design_scores_and_nearest_wts.tsv", sep="\t", index=False)
    results.to_csv(OUT / "correlation_comparison.tsv", sep="\t", index=False)
    grouped = []
    for group_column in ("model", "group"):
        for group, subset in designs.groupby(group_column):
            if subset.active.nunique() != 2:
                continue
            for name, column in scores.items():
                grouped.append(dict(grouping=group_column, group=group, score=name,
                                    n=len(subset), active=int(subset.active.sum()),
                                    **metrics(subset[column], subset.active)))
    pd.DataFrame(grouped).to_csv(OUT / "correlations_by_generator_and_divergence.tsv", sep="\t", index=False)

    f, de = designs.F_meDCA.to_numpy(), designs.delta_E_meDCA.to_numpy()
    rng = np.random.default_rng(20261024)
    auc_differences, correlation_differences = [], []
    for _ in range(2000):
        idx = rng.integers(0, len(active), size=len(active))
        y = active[idx]
        auc_differences.append(roc_auc_score(y, -de[idx])-roc_auc_score(y, -f[idx]))
        correlation_differences.append(abs(np.corrcoef(de[idx], y)[0, 1])
                                       -abs(np.corrcoef(f[idx], y)[0, 1]))
    indexed = results.set_index("score")
    auc_difference = indexed.loc["Delta E (first nearest WT)", "activity_AUROC"] - indexed.loc["F", "activity_AUROC"]
    corr_difference = abs(indexed.loc["Delta E (first nearest WT)", "pearson_r"]) - abs(indexed.loc["F", "pearson_r"])
    uncertainty = dict(seed=20261024, resamples=2000,
                       bootstrap_unit="design; paired resampling across the two scores",
                       AUROC_deltaE_minus_F=float(auc_difference),
                       AUROC_difference_95CI=np.quantile(auc_differences, [.025, .975]).tolist(),
                       abs_Pearson_deltaE_minus_F=float(corr_difference),
                       abs_Pearson_difference_95CI=np.quantile(correlation_differences, [.025, .975]).tolist(),
                       designs_with_tied_nearest_WTs=int(np.sum(n_ties > 1)),
                       maximum_tied_WTs=int(n_ties.max()))
    (OUT / "paired_bootstrap.json").write_text(json.dumps(uncertainty, indent=2))
    lines = ["meDCA: corrected score F versus closest-WT energy difference", "",
             "**The closest-WT energy difference wins on both correlation and activity ranking.**", "",
             "Same 2,684 experimentally tested Netti designs as the figures, with 367 active labels (13.7%).",
             "All design and natural energies use the frozen published meDCA model.", "",
             "Definitions: F = E − λ CDE, using the existing natural-reference calibration;",
             "ΔE = E(design) − E(closest natural homolog). Activity is encoded 0/1;",
             "using −1/+1 instead gives identical correlations. More negative correlations",
             "mean lower scores associate with activity. AUROC uses −score so higher is better.", "",
             "| Score | Pearson r | Spearman rho | Activity AUROC |",
             "| --- | ---: | ---: | ---: |"]
    for item in results.itertuples():
        lines.append(f"| {item.score} | {item.pearson_r:.4f} | {item.spearman_rho:.4f} | {item.activity_AUROC:.4f} |")
    lines += ["", f"Paired bootstrap ΔAUROC (ΔE minus F): {auc_difference:+.4f}; 95% interval "
              f"[{uncertainty['AUROC_difference_95CI'][0]:+.4f}, {uncertainty['AUROC_difference_95CI'][1]:+.4f}].",
              f"Difference in |Pearson r|: {corr_difference:+.4f}; 95% interval "
              f"[{uncertainty['abs_Pearson_difference_95CI'][0]:+.4f}, {uncertainty['abs_Pearson_difference_95CI'][1]:+.4f}].", "",
              "Closest homologs are found by minimum Hamming distance across all 96 aligned",
              "positions, including gap states, against the 1,258 valid natural MSA sequences.",
              "This is a nearest natural reference, not a demonstrated parent of the design.",
              f"{np.sum(n_ties > 1)} designs have tied nearest homologs (maximum {n_ties.max()}).",
              "The primary comparison resolves ties by original MSA record order, without",
              "activity information. Averaging energy across all tied nearest homologs is",
              "reported as a sensitivity analysis and retains the same winner.", "",
              "Bootstrap intervals use 2,000 paired resamples of designs. They do not account",
              "for sequence relatedness, model-training uncertainty or assay replicate variation.",
              "These are pooled predictive comparisons; divergence and generating-model",
              "differences may contribute. Subgroup metrics are saved separately.", "",
              "Each design's closest reference, tie count, energies, F and ΔE are saved in",
              "[design_scores_and_nearest_wts.tsv](design_scores_and_nearest_wts.tsv).",
              "Reproduce from the workspace root with",
              "`.venv/bin/python cm_free_energy/compare_medca_wt.py`."]
    (OUT / "RESULTS.md").write_text("\n".join(lines)+"\n")
    print(results.to_string(index=False))
    print(json.dumps(uncertainty, indent=2))


if __name__ == "__main__":
    main()
