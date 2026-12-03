"""Compute performance separately per WT, then take normalized weighted sums."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from compare_medca_wt import OUT

DESTINATION = OUT / "per WT weighted performance"


def aggregate(groups, cohort):
    rng = np.random.default_rng(20261024)
    indices = rng.integers(0, len(groups), (10000, len(groups)))
    rows = []
    schemes = {"n_designs": groups.n.to_numpy(dtype=float),
               "active_inactive_pairs": groups.n_active_inactive_pairs.to_numpy(dtype=float),
               "equal_WT": np.ones(len(groups))}
    for weight_name, w in schemes.items():
        weights = w / w.sum()
        np.testing.assert_allclose(weights.sum(), 1)
        groups[f"weight_{weight_name}"] = weights
        for name in ("pearson", "spearman", "AUC"):
            e, f = groups[f"{name}_E"].to_numpy(), groups[f"{name}_F"].to_numpy()
            mean_e, mean_f = np.dot(weights, e), np.dot(weights, f)
            boot_w = w[indices]
            boot_w = boot_w / boot_w.sum(axis=1, keepdims=True)
            boot_e = (e[indices]*boot_w).sum(axis=1)
            boot_f = (f[indices]*boot_w).sum(axis=1)
            # Higher quality means higher AUC or more negative score-label correlation.
            quality_direction = 1 if name == "AUC" else -1
            ci = np.quantile(quality_direction*(boot_f-boot_e), [.025, .975])
            rows.append(dict(cohort=cohort, weighting=weight_name, metric=name,
                             n_WTs=len(groups), n_designs=int(groups.n.sum()), active=int(groups.active.sum()),
                             E=mean_e, F=mean_f,
                             E_ci_lower=np.quantile(boot_e,.025), E_ci_upper=np.quantile(boot_e,.975),
                             F_ci_lower=np.quantile(boot_f,.025), F_ci_upper=np.quantile(boot_f,.975),
                             F_quality_minus_E_quality=quality_direction*(mean_f-mean_e),
                             quality_difference_ci_lower=ci[0], quality_difference_ci_upper=ci[1]))
            groups[f"{weight_name}_{name}_contribution_E"] = weights*e
            groups[f"{weight_name}_{name}_contribution_F"] = weights*f
    return pd.DataFrame(rows), groups


def plot(groups, summary, cohort):
    with plt.rc_context({"font.size":10, "pdf.fonttype":42}):
        fig, axes = plt.subplots(1,2,figsize=(10.6,4.9),layout="constrained")
        for ax, metric, label, limits in ((axes[0],"pearson","Pearson correlation",(-1.02,.4)),
                                          (axes[1],"AUC","Activity AUROC",(-.02,1.02))):
            values_e, values_f = groups[f"{metric}_E"], groups[f"{metric}_F"]
            ax.plot(limits, limits, "--", color="#8c96a3", lw=1)
            ax.scatter(values_e, values_f, s=groups.n*5, alpha=.60,
                       facecolor="#487ca7", edgecolor="white", lw=.7, label="Individual WTs (size ∝ n)")
            stat = summary[(summary.weighting=="n_designs") & (summary.metric==metric)].iloc[0]
            ax.scatter([stat.E], [stat.F], marker="*", s=230, color="#d18b1b",
                       edgecolor="#513d21", lw=.6, zorder=5, label="n-weighted performance")
            for item in groups.nlargest(5,"n").itertuples():
                ax.annotate(str(item.wt_msa_record),
                            (getattr(item,f"{metric}_E"),getattr(item,f"{metric}_F")),
                            xytext=(4,5),textcoords="offset points",fontsize=7)
            ax.set(xlim=limits,ylim=limits,xlabel=f"E: {label}",ylabel=f"F: {label}")
            ax.set_aspect("equal",adjustable="box")
            ax.spines[["top","right"]].set_visible(False)
        axes[0].set_title("More negative correlation is better")
        axes[1].set_title("Higher AUROC is better")
        axes[1].legend(frameon=False,fontsize=8,loc="lower right")
        fig.suptitle(f"meDCA · per-WT E versus F · {len(groups)} groups, {int(groups.n.sum())} designs",fontsize=12)
        for ext in ("png","pdf","svg"):
            fig.savefig(DESTINATION/f"{cohort}_E_vs_F.{ext}",dpi=250,bbox_inches="tight")
        plt.close(fig)


def main():
    DESTINATION.mkdir(exist_ok=True)
    sources = {"previous_17_WTs": OUT/"shared WT groups including closer designs/per_WT_correlations.tsv",
               "all_30_eligible_WTs": OUT/"within_WT_all_designs_minimum_10.tsv"}
    results = []
    for cohort, filename in sources.items():
        groups = pd.read_csv(filename,sep="\t")
        summary, contributions = aggregate(groups,cohort)
        contributions.to_csv(DESTINATION/f"{cohort}_per_WT_performance_and_weights.tsv",sep="\t",index=False)
        plot(groups,summary,cohort)
        results.append(summary)
    result = pd.concat(results,ignore_index=True)
    result.to_csv(DESTINATION/"weighted_summary.tsv",sep="\t",index=False)
    metadata = dict(scorer="meDCA", group_minimum_n=10, labels="both activity classes required per WT",
                    primary_weight="n_WT / sum(n_WT)", other_weights=["equal WT", "n_active*n_inactive / sum(n_active*n_inactive)"],
                    operation="calculate each WT's performance first; average performances, never scores",
                    primary_cohort="same 17 WTs as the last comparison; includes closer designs for WTs represented in >=43.75% subset",
                    broad_cohort="all 30 eligible WTs without divergent-anchor requirement",
                    correlation="arithmetic weighted mean of per-WT score-label correlations, not pooled Pearson r",
                    uncertainty="10000 paired resamples of WT groups, recomputing normalized weights; seed 20261024")
    (DESTINATION/"parameters.json").write_text(json.dumps(metadata,indent=2))
    lines = ["Per-WT E versus F, followed by weighted performance aggregation", "",
             "Each WT is evaluated independently using meDCA scores and binary activity labels.",
             "The same WT-specific test sequences are used for E and F. The main comparison preserves",
             "the previous 17 WT groups; the broader 30-group cohort is reported separately.", "",
             "```text", "r_E,g = corr(E, activity) within WT g", "r_F,g = corr(F, activity) within WT g",
             "w_g = n_g / sum_h(n_h)", "weighted r_E = sum_g w_g * r_E,g",
             "weighted r_F = sum_g w_g * r_F,g", "weighted AUC_E = sum_g w_g * AUC_E,g",
             "weighted AUC_F = sum_g w_g * AUC_F,g", "```", "",
             "These are weighted averages of per-WT performances, not performances of pooled raw scores.",
             "The weighted average correlation also differs from Pearson correlation after group-mean removal.",
             "Correlations use raw E/F: more negative is better. Activity AUROC uses -E/-F: higher is better.", "",
             "Main n-weighted results:", "",
             "| Cohort | WTs | Designs | Active | Mean r(E) | Mean r(F) | Mean AUC(E) | Mean AUC(F) |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    confidence_lines = []
    for cohort in sources:
        s=result[(result.cohort==cohort)&result.weighting.eq("n_designs")].set_index("metric")
        r,a=s.loc["pearson"],s.loc["AUC"]
        lines.append(f"| {cohort} | {int(r.n_WTs)} | {int(r.n_designs)} | {int(r.active)} | {r.E:.3f} | {r.F:.3f} | {a.E:.3f} | {a.F:.3f} |")
        low,high=a.quality_difference_ci_lower,a.quality_difference_ci_upper
        confidence_lines.append(f"{cohort}: n-weighted AUC(F)−AUC(E) = {a.F-a.E:+.3f}; 95% whole-WT bootstrap interval [{low:+.3f}, {high:+.3f}].")
    lines += ["", *confidence_lines, "", "The previous 17-WT set favors E. Including all eligible WT backgrounds changes the point",
              "estimate in favor of F under n-weighting; this is a different cohort and should not be",
              "mixed with the previous result. Check the bootstrap intervals before declaring a winner.", "",
              "Sensitivity to weighting:", "",
              "| Cohort | Weighting | r(E) | r(F) | AUC(E) | AUC(F) |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    for cohort in sources:
        for scheme in ("n_designs","active_inactive_pairs","equal_WT"):
            s=result[(result.cohort==cohort)&result.weighting.eq(scheme)].set_index("metric")
            r,a=s.loc["pearson"],s.loc["AUC"]
            lines.append(f"| {cohort} | {scheme} | {r.E:.3f} | {r.F:.3f} | {a.E:.3f} | {a.F:.3f} |")
    lines += ["", "n-weighting gives more influence to WTs with more tested designs. Pair weighting gives",
              "more influence to groups with more active–inactive pairs; equal weighting targets an average",
              "WT regardless of assay coverage. None of these weights is fitted to favor a score.",
              "Weighted sums are normalized by total weight so results stay on their original scales.", "",
              "All groups contain >=10 designs and both activity labels; groups with no class contrast",
              "cannot estimate within-WT discrimination. E and E−E(WT) give identical within-WT metrics.",
              "Closest-WT ties are resolved by original MSA order, as in the earlier calculations.",
              "WT bootstrap intervals preserve paired E/F performance comparisons and recompute weights",
              "after each resample. They omit relatedness across WTs, model-fitting and assay-replicate uncertainty.", "",
              "Per-WT performance tables include WT identities, sample counts, normalized weights and",
              "each group's contribution to every aggregate. The E-vs-F plots show one point per WT,",
              "with point size proportional to n; the star marks n-weighted performance.", "",
              "Reproduce with `.venv/bin/python cm_free_energy/weighted_wt_performance.py`."]
    (DESTINATION/"RESULTS.md").write_text("\n".join(lines)+"\n")
    print(result[result.weighting.eq("n_designs")][["cohort","metric","E","F","F_quality_minus_E_quality","quality_difference_ci_lower","quality_difference_ci_upper"]].to_string(index=False))


if __name__=="__main__":
    main()
