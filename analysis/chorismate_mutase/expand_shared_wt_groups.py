"""Expand WT groups in the divergent subset with closer designs sharing that WT."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from compare_medca_wt import OUT
from within_wt_medca import group_table, summarize


def main():
    source = pd.read_csv(OUT / "design_scores_and_nearest_wts.tsv", sep="\t")
    anchor_wts = set(source.loc[source.nearest_wt_hamming.ge(42), "closest_wt_msa_record"])
    expanded = source[source.closest_wt_msa_record.isin(anchor_wts)].copy()
    groups = group_table(expanded, 10).sort_values("n", ascending=False)
    used = expanded[expanded.closest_wt_msa_record.isin(groups.wt_msa_record)].copy()
    destination = OUT / "shared WT groups including closer designs"
    destination.mkdir(exist_ok=True)
    summary = summarize(groups)
    alternative = summarize(group_table(source, 10))
    unique = group_table(expanded[expanded.number_of_tied_nearest_wts.eq(1)], 10)
    sensitivity = dict(all_WTs_without_divergent_anchor_requirement=alternative,
                       minimum_group_size_5=summarize(group_table(expanded, 5)),
                       unique_nearest_WT_only=summarize(unique) if len(unique) else dict(n_groups=0))
    groups.to_csv(destination / "per_WT_correlations.tsv", sep="\t", index=False)
    used.sort_values(["closest_wt_msa_record", "id"]).to_csv(destination / "shared_WT_designs.tsv", sep="\t", index=False)
    all_groups = group_table(source, 10).sort_values("n", ascending=False)
    all_groups.to_csv(destination / "all_WTs_without_anchor_requirement.tsv", sep="\t", index=False)
    reference_records, design_records = [], []
    for wt, g in used.groupby("closest_wt_msa_record"):
        assert g.closest_wt_E_meDCA.nunique() == 1
        g.to_csv(destination / f"WT_{int(wt)}_designs.tsv", sep="\t", index=False)
        first = g.iloc[0]
        reference_records.append(f">WT_{int(wt)} {first.closest_wt_header}\n{first.closest_wt_aligned_sequence}\n")
        for item in g.itertuples():
            design_records.append(f">{item.id} closest_WT={int(wt)} active={item.active} "
                                  f"divergence={item.nearest_wt_divergence:.6f} E_meDCA={item.E_meDCA:.8f} "
                                  f"F_meDCA={item.F_meDCA:.8f}\n{item.aligned_sequence}\n")
    (destination / "closest_WTs.fasta").write_text("".join(reference_records))
    (destination / "shared_WT_designs.fasta").write_text("".join(design_records))
    metadata = dict(scorer="meDCA", anchor="WT occurs as closest reference of at least one design >=43.75% divergent",
                    expansion="include every closer design sharing the same closest WT",
                    eligible="at least 10 designs in enlarged group and both activity labels",
                    expanded_n=len(expanded), expanded_active=int(expanded.active.sum()),
                    primary_n=len(used), primary_active=int(used.active.sum()),
                    closest_WT_ties="first original MSA record; no activity used in tie resolution")
    (destination / "summary.json").write_text(json.dumps(dict(metadata=metadata, primary=summary, sensitivity=sensitivity), indent=2))

    blue, green = "#376aa3", "#14866d"
    with plt.rc_context({"font.size": 10, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(1, 2, figsize=(11.4, 8), gridspec_kw={"width_ratios": [1.7, 1]}, layout="constrained")
        ax, aggregate = axes
        yy = np.arange(len(groups))
        for i, item in enumerate(groups.itertuples()):
            ax.plot([item.pearson_E, item.pearson_F], [i, i], color="#b9c0ca", lw=1)
        ax.scatter(groups.pearson_E, yy-.07, color=blue, s=32, label="E", zorder=3)
        ax.scatter(groups.pearson_F, yy+.07, color=green, s=32, label="F", zorder=3)
        ax.set_yticks(yy, [f"WT {int(g.wt_msa_record)}  (n={int(g.n)}, active={int(g.active)})" for g in groups.itertuples()])
        ax.invert_yaxis()
        ax.axvline(0, color="#9ba4ae", ls="--", lw=.8)
        ax.set(xlim=(-1.02, .40), xlabel="Pearson correlation with activity", title="Within each shared-WT group")
        ax.legend(frameon=False, loc="lower right")
        for pos, tag, color in ((0, "E", blue), (1, "F", green)):
            value = summary[f"WT_centered_Pearson_{tag}"]
            low, high = summary[f"WT_centered_Pearson_{tag}_95CI"]
            aggregate.errorbar(value, pos, xerr=[[value-low], [high-value]], fmt="o", color=color, capsize=4, ms=8)
            aggregate.text(value, pos-.16, f"r = {value:.3f}", ha="center", va="bottom", color=color)
        aggregate.set_yticks([0, 1], ["E", "F"])
        aggregate.set(xlim=(-.65, .08), ylim=(-.55, 1.5), xlabel="WT-centered Pearson correlation", title="Combined within-WT association")
        aggregate.invert_yaxis()
        aggregate.axvline(0, color="#9ba4ae", ls="--", lw=.8)
        aggregate.text(.03, .04, f"{len(groups)} WT groups\n{len(used)} designs, {int(used.active.sum())} active\n95% intervals: whole-WT bootstrap",
                       transform=aggregate.transAxes, fontsize=9, va="bottom")
        for item in axes:
            item.spines[["top", "right"]].set_visible(False)
        fig.suptitle("meDCA · shared closest-WT groups expanded with closer designs", fontsize=13)
        for ext in ("png", "pdf", "svg"):
            fig.savefig(destination / f"within_WT_E_vs_F.{ext}", dpi=250, bbox_inches="tight")
        plt.close(fig)

    lines = ["Shared-WT groups expanded with closer designs", "",
             "**Including closer designs strengthens the evidence for E over F in the WT groups represented by the divergent subset.**", "",
             "The starting subset consists of Netti designs >=43.75% divergent from their closest natural WT.",
             "For every WT represented in that subset, all available closer Netti designs sharing the same",
             "closest WT are added back. Groups must then contain >=10 designs and both activity labels.",
             f"This gives {len(groups)} groups, {len(used)} designs and {int(used.active.sum())} active examples.",
             "All score calculations use the frozen meDCA model and the original natural-reference lambda.", "",
             "| Aggregate metric | E / Delta E | F |", "| --- | ---: | ---: |",
             f"| WT-centered Pearson correlation | {summary['WT_centered_Pearson_E']:.3f} | {summary['WT_centered_Pearson_F']:.3f} |",
             f"| Within-WT pair-weighted AUROC | {summary['within_WT_pair_weighted_AUC_E']:.3f} | {summary['within_WT_pair_weighted_AUC_F']:.3f} |",
             f"| Equal-WT mean AUROC | {summary['equal_WT_mean_AUC_E']:.3f} | {summary['equal_WT_mean_AUC_F']:.3f} |", "",
             "Pearson correlation is computed after subtracting each group's mean from both score and label.",
             "AUROC compares active–inactive pairs only within the same WT, using lower scores as activity predictions.",
             "Within a WT group, E(WT) is constant, so E and E−E(WT) have identical rankings and correlations.",
             f"E has higher AUROC in {summary['WT_groups_E_better']} groups, F in {summary['WT_groups_F_better']}, with {summary['WT_groups_tied']} tie.",
             f"The E-minus-F AUROC difference is {-summary['within_WT_AUC_F_minus_E']:+.3f}, with a whole-WT bootstrap 95% interval",
             f"[{-summary['within_WT_AUC_difference_95CI'][1]:+.3f}, {-summary['within_WT_AUC_difference_95CI'][0]:+.3f}].", "",
             "| Natural MSA record | Designs | Active | Pearson E | Pearson F | AUC E | AUC F |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for g in groups.itertuples():
        lines.append(f"| {g.wt_msa_record} | {g.n} | {g.active} | {g.pearson_E:.3f} | {g.pearson_F:.3f} | {g.AUC_E:.3f} | {g.AUC_F:.3f} |")
    lines += ["", "The plot [within_WT_E_vs_F.png](within_WT_E_vs_F.png) shows all groups.",
              "Individual WT reference sequences and every associated design are saved in FASTA and TSV files.",
              "Natural MSA record numbers identify the exact WT references in the original alignment.", "",
              "Scope sensitivity matters: dropping the requirement that the WT be represented in the",
              "divergent subset admits the previously analyzed 30 mixed-label groups (654 designs, 143 active).",
              f"In that broader set, pair-weighted AUROC is F={alternative['within_WT_pair_weighted_AUC_F']:.3f} versus E={alternative['within_WT_pair_weighted_AUC_E']:.3f},",
              "while equal-WT AUROC and WT-centered Pearson favor E. Those results answer a broader question.",
              "The per-WT metrics for that alternative are saved in all_WTs_without_anchor_requirement.tsv.", "",
              "Nearest-WT ties use the first original MSA record without phenotype information. Sensitivities",
              "restricted to uniquely closest references and groups >=5 designs are in summary.json.",
              "Intervals use 10,000 resamples of whole WT groups. Group sizes and positive counts remain",
              "modest, and this analysis does not hold generating model or exact divergence constant within WT.",
              "It measures predictive association, not a causal effect of local entropy.", "",
              "Reproduce with `.venv/bin/python cm_free_energy/expand_shared_wt_groups.py`."]
    (destination / "RESULTS.md").write_text("\n".join(lines)+"\n")
    print(json.dumps(dict(metadata=metadata, primary=summary), indent=2))


if __name__ == "__main__":
    main()
