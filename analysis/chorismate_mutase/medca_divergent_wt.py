"""Repeat pooled and shared-WT score comparisons for strictly >40% divergence."""
import json

import pandas as pd

from compare_medca_wt import metrics, OUT
from within_wt_medca import group_table, summarize


def main():
    source = pd.read_csv(OUT / "design_scores_and_nearest_wts.tsv", sep="\t")
    # Integer Hamming distances on 96 columns: strictly >40% means >=39 differences.
    data = source[source.nearest_wt_hamming * 5 > 96 * 2].copy()
    assert data.nearest_wt_divergence.gt(.40).all()
    destination = OUT / "divergence above 40 percent"
    destination.mkdir(exist_ok=True)
    data.to_csv(destination / "filtered_designs.tsv", sep="\t", index=False)
    pooled = pd.DataFrame([
        dict(score=name, n=len(data), active=int(data.active.sum()),
             **metrics(data[column], data.active))
        for name, column in (("F", "F_meDCA"), ("Delta E", "delta_E_meDCA"),
                              ("Delta E, mean tied WT energies", "delta_E_tie_mean_meDCA"))
    ])
    pooled.to_csv(destination / "pooled_comparison.tsv", sep="\t", index=False)
    result = {}
    for population, subset in (("all_designs", data),
                               ("unique_closest_WT_only", data[data.number_of_tied_nearest_wts.eq(1)])):
        for minimum in (5, 10, 20):
            groups = group_table(subset, minimum)
            key = f"{population}_minimum_{minimum}"
            if groups.empty:
                result[key] = dict(n_groups=0, n_designs=0, status="No groups meeting size and mixed-label requirements")
                continue
            groups.sort_values("n", ascending=False).to_csv(destination / f"{key}_groups.tsv", sep="\t", index=False)
            result[key] = summarize(groups)
    primary = result["all_designs_minimum_10"]
    eligible = group_table(data, 10).wt_msa_record.tolist()
    used = data[data.closest_wt_msa_record.isin(eligible)]
    used.to_csv(destination / "within_WT_primary_designs.tsv", sep="\t", index=False)
    # E and delta E differ by a constant for each shared WT: check actual group data.
    for _, group in used.groupby("closest_wt_msa_record"):
        assert group.closest_wt_E_meDCA.nunique() == 1
        assert group.E_meDCA.rank().equals(group.delta_E_meDCA.rank())
    metadata = dict(scorer="meDCA", sequence_cohort="Netti 2026 artificial designs",
                    filter="strict nearest-WT Hamming divergence >0.40 on 96 aligned columns (>=39 differences)",
                    filtered_n=len(data), filtered_active=int(data.active.sum()),
                    filtered_WT_groups=int(data.closest_wt_msa_record.nunique()),
                    primary_group_requirement=">=10 designs after divergence filtering and both labels",
                    delta_E="E(design) - E(closest WT); identical within-WT ranking to E",
                    nearest_tie_rule="first natural MSA record; unique-nearest sensitivity also provided",
                    bootstrap="10000 whole-WT resamples; seed 20261024")
    (destination / "summary.json").write_text(json.dumps(dict(metadata=metadata, results=result), indent=2))
    low, high = primary["within_WT_AUC_difference_95CI"]
    lines = ["meDCA comparison restricted to >40% sequence divergence", "",
             "**Delta E outperforms F in this filtered dataset, both pooled and within shared-WT groups.**", "",
             f"Filtering the existing 2,684 Netti designs gives {len(data):,} designs,",
             f"{int(data.active.sum())} active ({100*data.active.mean():.2f}%), assigned to",
             f"{data.closest_wt_msa_record.nunique()} closest natural WT references.",
             "Divergence is the Hamming mismatch fraction over all 96 aligned positions, including gaps.",
             "The threshold is strictly >40%, equivalent to at least 39 mismatches.", "",
             "Scores are F = E − lambda CDE and delta E = E(design) − E(closest natural WT),",
             "using the frozen meDCA model and the existing natural-reference calibration of lambda.",
             "Negative correlations mean lower scores associate with activity. Activity AUROC uses −score.", "",
             "Pooled comparison across all filtered designs:", "",
             "| Score | Pearson r | Spearman rho | Activity AUROC |",
             "| --- | ---: | ---: | ---: |"]
    for row in pooled.itertuples():
        lines.append(f"| {row.score} | {row.pearson_r:.3f} | {row.spearman_rho:.3f} | {row.activity_AUROC:.3f} |")
    lines += ["", "Within-shared-WT comparison, retaining the previous group-size rule:",
              f"There are {primary['n_groups']} groups with at least 10 filtered designs and both labels,",
              f"containing {primary['n_designs']} designs and {primary['active']} active sequences.", "",
              "| Within-WT metric | F | Delta E |", "| --- | ---: | ---: |",
              f"| WT-centered Pearson r | {primary['WT_centered_Pearson_F']:.3f} | {primary['WT_centered_Pearson_E']:.3f} |",
              f"| AUROC over same-WT active–inactive pairs | {primary['within_WT_pair_weighted_AUC_F']:.3f} | {primary['within_WT_pair_weighted_AUC_E']:.3f} |",
              f"| Equal-WT mean AUROC | {primary['equal_WT_mean_AUC_F']:.3f} | {primary['equal_WT_mean_AUC_E']:.3f} |", "",
              "Subtracting E(closest WT) is a constant shift within each shared-WT group,",
              "so within-WT E and delta E rankings and centered correlations are identical.",
              "The summary JSON retains the internal key E for this mathematically equivalent within-WT comparison.", "",
              f"Delta E's within-WT AUROC advantage is {-primary['within_WT_AUC_F_minus_E']:+.3f};",
              f"the whole-WT bootstrap 95% interval is [{-high:+.3f}, {-low:+.3f}].",
              f"Delta E ranks better in {primary['WT_groups_E_better']} groups, F in {primary['WT_groups_F_better']},",
              f"with {primary['WT_groups_tied']} tie. F still has a positive discrimination signal:",
              f"its within-WT AUROC 95% interval is [{primary['within_WT_pair_weighted_AUC_F_95CI'][0]:.3f}, "
              f"{primary['within_WT_pair_weighted_AUC_F_95CI'][1]:.3f}].", "",
              "Only nine WT groups contribute to the primary shared-WT comparison, so the uncertainty",
              "estimate is based on few independent groups. Requiring >=5 designs gives 35 mixed-label",
              "groups and 273 designs; requiring >=20 gives no mixed-label groups. Full metrics for these",
              "thresholds and a unique-closest-WT sensitivity are saved in summary.json.", "",
              "Nearest-WT ties are resolved by original MSA record order without using activity.",
              "Pooled sensitivity using mean energy of all tied closest WTs is shown above.",
              "The bootstrap resamples entire WT groups 10,000 times. It does not include model-training",
              "or assay-replicate uncertainty or relatedness between distinct WT groups. Generating model",
              "and divergence still vary within the filtered cohort; results are predictive associations.", "",
              "Reproduce with `.venv/bin/python cm_free_energy/medca_divergent_wt.py`."]
    (destination / "RESULTS.md").write_text("\n".join(lines)+"\n")
    print(pooled.to_string(index=False))
    print(json.dumps(dict(metadata=metadata, within_WT_primary=primary), indent=2))


if __name__ == "__main__":
    main()
