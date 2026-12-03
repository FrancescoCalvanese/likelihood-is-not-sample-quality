"""Compare meDCA scores after filtering strictly above a divergence threshold."""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from compare_medca_wt import OUT, metrics
from within_wt_medca import group_table, summarize


def main(threshold):
    source = pd.read_csv(OUT / "design_scores_and_nearest_wts.tsv", sep="\t")
    data = source[source.nearest_wt_divergence.gt(threshold)].copy()
    percent = f"{100*threshold:g}"
    destination = OUT / f"divergence above {percent} percent"
    destination.mkdir(exist_ok=True)
    data.to_csv(destination / "filtered_designs.tsv", sep="\t", index=False)
    pooled = pd.DataFrame([
        dict(score=name, n=len(data), active=int(data.active.sum()),
             **metrics(data[col], data.active))
        for name, col in (("F", "F_meDCA"), ("Delta E", "delta_E_meDCA"),
                          ("Delta E, mean tied WT energies", "delta_E_tie_mean_meDCA"))
    ])
    pooled.to_csv(destination / "pooled_comparison.tsv", sep="\t", index=False)
    within = {}
    for minimum in (5, 10, 20):
        groups = group_table(data, minimum)
        if groups.empty:
            within[f"minimum_{minimum}"] = dict(n_groups=0, n_designs=0,
                                                status="No mixed-label groups meeting the minimum size")
        else:
            groups.to_csv(destination / f"within_WT_minimum_{minimum}_groups.tsv", sep="\t", index=False)
            within[f"minimum_{minimum}"] = summarize(groups)

    y = data.active.to_numpy(dtype=int)
    f, de = data.F_meDCA.to_numpy(), data.delta_E_meDCA.to_numpy()
    positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rng = np.random.default_rng(20261024)
    boot_f, boot_de = [], []
    for _ in range(2000):
        idx = np.concatenate([rng.choice(positive, len(positive), replace=True),
                              rng.choice(negative, len(negative), replace=True)])
        boot_f.append(roc_auc_score(y[idx], -f[idx]))
        boot_de.append(roc_auc_score(y[idx], -de[idx]))
    boot_f, boot_de = np.array(boot_f), np.array(boot_de)
    uncertainty = dict(bootstrap="2000 paired stratified resamples of designs; fixed active/inactive counts",
                       seed=20261024, F_AUROC_95CI=np.quantile(boot_f, [.025, .975]).tolist(),
                       DeltaE_AUROC_95CI=np.quantile(boot_de, [.025, .975]).tolist(),
                       F_minus_DeltaE_AUROC_95CI=np.quantile(boot_f-boot_de, [.025, .975]).tolist())
    info = dict(threshold_strictly_greater_than=threshold, scorer="meDCA", designs=len(data),
                active=int(y.sum()), closest_WT_groups=int(data.closest_wt_msa_record.nunique()),
                primary_WT_requirement="at least 10 filtered designs and both labels",
                closest_WT_definition="minimum 96-column Hamming divergence, including gaps",
                tie_rule="first original natural MSA record; mean tied-energy sensitivity included")
    (destination / "summary.json").write_text(json.dumps(dict(metadata=info, pooled_uncertainty=uncertainty,
                                                             within_WT=within), indent=2))
    lines = [f"meDCA comparison above {percent}% sequence divergence", "",
             f"{len(data)} Netti designs remain, including {int(y.sum())} active ({100*y.mean():.2f}%).",
             "Divergence is measured against the closest natural reference over the 96 aligned positions.",
             "All model scores and reference energies use meDCA. Delta E = E(design) − E(closest WT).",
             "Lower scores predict activity; AUROC uses the negative score.", "",
             "Pooled metrics across all filtered designs:", "",
             "| Score | Pearson r | Spearman rho | Activity AUROC |",
             "| --- | ---: | ---: | ---: |"]
    for row in pooled.itertuples():
        lines.append(f"| {row.score} | {row.pearson_r:.3f} | {row.spearman_rho:.3f} | {row.activity_AUROC:.3f} |")
    lines += ["", f"F AUROC bootstrap 95% interval: [{uncertainty['F_AUROC_95CI'][0]:.3f}, {uncertainty['F_AUROC_95CI'][1]:.3f}].",
              f"Delta E AUROC bootstrap 95% interval: [{uncertainty['DeltaE_AUROC_95CI'][0]:.3f}, {uncertainty['DeltaE_AUROC_95CI'][1]:.3f}].",
              f"F minus Delta E AUROC difference 95% interval: [{uncertainty['F_minus_DeltaE_AUROC_95CI'][0]:+.3f}, "
              f"{uncertainty['F_minus_DeltaE_AUROC_95CI'][1]:+.3f}].", "",
              "Shared-WT analysis:"]
    for minimum, key in ((10, "minimum_10"), (5, "minimum_5")):
        s = within[key]
        if not s["n_groups"]:
            lines.append(f"No shared-WT groups have >={minimum} filtered designs and both activity labels.")
        else:
            lines.append(f"At >={minimum} designs: {s['n_groups']} mixed-label groups, {s['n_designs']} designs, "
                         f"{s['active']} active; within-WT pair-based AUROC F={s['within_WT_pair_weighted_AUC_F']:.3f}, "
                         f"Delta E={s['within_WT_pair_weighted_AUC_E']:.3f}.")
    lines += ["", "The main pooled comparison cannot be interpreted as a shared-WT comparison.",
              "The few positive labels substantially limit confidence in performance estimates and",
              "generalization. Resampling cannot supply additional independent functional examples.",
              "Pooled bootstrap intervals are conditional on this dataset and do not account for sequence",
              "relatedness, learned-model uncertainty or assay-replicate uncertainty. The same lambda",
              "calibrated on natural sequences is retained; no activity labels are used to refit scores.", "",
              f"Reproduce with `.venv/bin/python cm_free_energy/compare_divergence_subset.py --threshold {threshold}`."]
    (destination / "RESULTS.md").write_text("\n".join(lines)+"\n")
    print(pooled.to_string(index=False))
    print(json.dumps(dict(metadata=info, pooled_uncertainty=uncertainty, within_WT=within), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, default=.6)
    args = parser.parse_args()
    if not 0 <= args.threshold < 1:
        parser.error("threshold must be in [0, 1)")
    main(args.threshold)
