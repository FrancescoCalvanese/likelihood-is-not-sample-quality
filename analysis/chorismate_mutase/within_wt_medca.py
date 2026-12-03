"""Activity association of meDCA scores within shared closest-natural-WT groups."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "4 plots analysis" / "meDCA score comparison"


def group_table(data, minimum=10):
    records = []
    for wt, g in data.groupby("closest_wt_msa_record"):
        if len(g) < minimum or g.active.nunique() != 2:
            continue
        y = g.active.to_numpy(dtype=float)
        yc = y-y.mean()
        item = dict(wt_msa_record=int(wt), header=g.closest_wt_header.iloc[0],
                    n=len(g), active=int(y.sum()), inactive=int((1-y).sum()),
                    n_active_inactive_pairs=int(y.sum()*(1-y).sum()),
                    y_square_sum=float(yc@yc))
        for tag, col in (("F", "F_meDCA"), ("E", "E_meDCA")):
            v = g[col].to_numpy()
            vc = v-v.mean()
            item[f"AUC_{tag}"] = roc_auc_score(y, -v)
            item[f"pearson_{tag}"] = pearsonr(v, y).statistic
            item[f"spearman_{tag}"] = spearmanr(v, y).statistic
            item[f"cross_sum_{tag}"] = float(vc@yc)
            item[f"square_sum_{tag}"] = float(vc@vc)
        records.append(item)
    return pd.DataFrame(records)


def summarize(groups, bootstrap=10000):
    w = groups.n_active_inactive_pairs.to_numpy()
    rng = np.random.default_rng(20261024)
    indices = rng.integers(0, len(groups), (bootstrap, len(groups)))
    result = dict(n_groups=len(groups), n_designs=int(groups.n.sum()),
                  active=int(groups.active.sum()), active_inactive_pairs=int(w.sum()))
    auc_boot, mean_boot, corr_boot = {}, {}, {}
    for tag in ("F", "E"):
        auc = groups[f"AUC_{tag}"].to_numpy()
        numerator = groups[f"cross_sum_{tag}"].to_numpy()
        xx = groups[f"square_sum_{tag}"].to_numpy()
        yy = groups.y_square_sum.to_numpy()
        auc_boot[tag] = (auc[indices]*w[indices]).sum(1)/w[indices].sum(1)
        mean_boot[tag] = auc[indices].mean(1)
        corr_boot[tag] = numerator[indices].sum(1)/np.sqrt(xx[indices].sum(1)*yy[indices].sum(1))
        result[f"within_WT_pair_weighted_AUC_{tag}"] = float(np.average(auc, weights=w))
        result[f"within_WT_pair_weighted_AUC_{tag}_95CI"] = np.quantile(auc_boot[tag], [.025, .975]).tolist()
        result[f"equal_WT_mean_AUC_{tag}"] = float(auc.mean())
        result[f"equal_WT_mean_AUC_{tag}_95CI"] = np.quantile(mean_boot[tag], [.025, .975]).tolist()
        result[f"WT_centered_Pearson_{tag}"] = float(numerator.sum()/np.sqrt(xx.sum()*yy.sum()))
        result[f"WT_centered_Pearson_{tag}_95CI"] = np.quantile(corr_boot[tag], [.025, .975]).tolist()
    result["within_WT_AUC_F_minus_E"] = result["within_WT_pair_weighted_AUC_F"] - result["within_WT_pair_weighted_AUC_E"]
    result["within_WT_AUC_difference_95CI"] = np.quantile(auc_boot["F"]-auc_boot["E"], [.025, .975]).tolist()
    result["WT_groups_F_better"] = int(sum(groups.AUC_F > groups.AUC_E))
    result["WT_groups_E_better"] = int(sum(groups.AUC_F < groups.AUC_E))
    result["WT_groups_tied"] = int(sum(groups.AUC_F == groups.AUC_E))
    return result


def main():
    data = pd.read_csv(OUT / "design_scores_and_nearest_wts.tsv", sep="\t")
    summaries = {}
    for population, d in (("all_designs", data),
                          ("unique_nearest_WT_only", data[data.number_of_tied_nearest_wts.eq(1)])):
        for minimum in (5, 10, 20):
            g = group_table(d, minimum)
            key = f"{population}_minimum_{minimum}"
            summaries[key] = summarize(g)
            g.sort_values("n", ascending=False).to_csv(OUT / f"within_WT_{key}.tsv", sep="\t", index=False)
    metadata = dict(scorer="meDCA", cohort="2684 Netti designs",
                    WT_definition="closest natural MSA sequence by 96-column Hamming distance",
                    primary_tie_rule="first original MSA record, phenotype independent",
                    eligible="at least 10 designs, with both activity labels",
                    bootstrap="10000 resamples of whole WT groups; seed 20261024",
                    reference_energy="constant within a WT group, so E and delta E have identical within-group ranks")
    (OUT / "within_WT_summary.json").write_text(json.dumps(dict(metadata=metadata, results=summaries), indent=2))
    primary = summaries["all_designs_minimum_10"]
    unique = summaries["unique_nearest_WT_only_minimum_10"]
    g = group_table(data).sort_values("n", ascending=False)
    # Illustrative groups are chosen by size and assay-label balance, never by score performance.
    examples = g[(g.active >= 5) & (g.inactive >= 5)].head(3)
    lines = ["meDCA activity prediction within shared closest-WT groups", "",
             "**F retains activity information within shared-WT groups, but its superiority over E is uncertain.**", "",
             f"The 2,684 designs map to {data.closest_wt_msa_record.nunique()} closest-WT groups.",
             f"There are {primary['n_groups']} eligible groups (at least 10 designs and both labels),",
             f"containing {primary['n_designs']} designs, including {primary['active']} active examples.", "",
             "All scores use meDCA. Closest natural references and tie handling match the earlier comparison.",
             "Within one WT group, E(WT) is constant: E and delta E have identical rankings and correlations.",
             "Lower F or E predicts activity; AUROC is computed using the negative score.", "",
             "| Within-WT metric | F | E / delta E |",
             "| --- | ---: | ---: |",
             f"| WT-centered Pearson r | {primary['WT_centered_Pearson_F']:.3f} | {primary['WT_centered_Pearson_E']:.3f} |",
             f"| AUROC over same-WT active–inactive pairs | {primary['within_WT_pair_weighted_AUC_F']:.3f} | {primary['within_WT_pair_weighted_AUC_E']:.3f} |",
             f"| Mean per-WT AUROC, equal WT weights | {primary['equal_WT_mean_AUC_F']:.3f} | {primary['equal_WT_mean_AUC_E']:.3f} |", "",
             "The pair-based AUROC compares active and inactive designs only when their closest WT is identical.",
             "It is weighted by the number of possible active–inactive pairs per WT; it never compares scores",
             "across different WTs. The centered correlation subtracts each WT group's mean from both the",
             "score and the binary label before calculating Pearson correlation, removing WT-specific offsets.", "",
             f"F's within-WT AUROC has a whole-WT bootstrap 95% interval of "
             f"[{primary['within_WT_pair_weighted_AUC_F_95CI'][0]:.3f}, {primary['within_WT_pair_weighted_AUC_F_95CI'][1]:.3f}], above chance (0.5).",
             f"Its AUROC advantage over E is {primary['within_WT_AUC_F_minus_E']:+.3f}, with a 95% interval "
             f"[{primary['within_WT_AUC_difference_95CI'][0]:.4f}, {primary['within_WT_AUC_difference_95CI'][1]:.3f}], which includes zero.",
             "Therefore F is informative, but the data do not establish a consistent winner over E within WTs.",
             f"F ranks better in {primary['WT_groups_F_better']} groups, E in {primary['WT_groups_E_better']}, "
             f"with {primary['WT_groups_tied']} tie. Equal weighting of WTs slightly favors E, as does centered Pearson correlation.", "",
             "Three largest groups having at least five active and five inactive examples:", "",
             "| Natural MSA record | Designs | Active | AUC F | AUC E |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for row in examples.itertuples():
        lines.append(f"| {row.wt_msa_record} | {row.n} | {row.active} | {row.AUC_F:.3f} | {row.AUC_E:.3f} |")
    lines += ["", "Record numbers identify sequences in the published natural alignment, not construct IDs.",
              "Their full headers and group-level correlations appear in the accompanying TSV files.", "",
              "Sensitivity to nearest-WT ambiguity:",
              f"Restricting to uniquely closest references leaves {unique['n_groups']} eligible groups and {unique['n_designs']} designs.",
              f"Within-WT pair-based AUROC is {unique['within_WT_pair_weighted_AUC_F']:.3f} for F "
              f"versus {unique['within_WT_pair_weighted_AUC_E']:.3f} for E.",
              "Minimum group sizes of 5 and 20 are also reported in within_WT_summary.json.", "",
              "Uncertainty uses 10,000 resamples of entire WT groups. This accounts for dependence within",
              "each chosen WT group, but not relatedness between WTs, model-fitting uncertainty, or assay",
              "replicate variability. Generating model and divergence may still vary within a WT group.",
              "These are predictive associations; sharing a nearest homolog does not establish that a design",
              "is an experimentally derived mutant of that homolog. Groups containing only one activity",
              "label cannot estimate discrimination and are excluded from the AUROC comparisons.", "",
              "Reproduce with `.venv/bin/python cm_free_energy/within_wt_medca.py`."]
    (OUT / "WITHIN_WT_RESULTS.md").write_text("\n".join(lines)+"\n")
    print(json.dumps(dict(primary=primary, unique_nearest=unique), indent=2))


if __name__ == "__main__":
    main()
