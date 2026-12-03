"""Experimental CM adaptation of AAAI Figures 3 and 9; no phenotype-fitted scores."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import binomtest, spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parent
MODELS = ("bmDCA", "meDCA", "eaDCA", "edDCA")
GREEN, RED, GRAY = "#14866d", "#cf5262", "#b4bbc5"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 180})


def wilson(k, n):
    if not n:
        return np.nan, np.nan
    z = 1.95996398454
    p = k / n
    c = (p + z*z/(2*n)) / (1 + z*z/n)
    d = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return c-d, c+d


def strata(df):
    # Netti group encodes generating model and experimentally selected divergence bin.
    # Russ additionally contains generation temperature and training regularization.
    return (df.paper + "|" + df.model + "|" + df.group + "|"
            + df["T"].astype(str) + "|" + df.regularization.astype(str))


def match(df, scorer, coordinate, bins=6, tail_fraction=1/3, caliper_sd=.10):
    """Select tails by F, then match coordinate without consulting activity labels."""
    key = f"{coordinate}_{scorer}"
    df = df.copy()
    df["stratum"] = strata(df)
    df["bin"] = pd.qcut(df[key], bins, labels=False, duplicates="drop")
    sd = df[key].std(ddof=1)
    caliper = caliper_sd * sd
    edges = np.quantile(df[key], np.linspace(0, 1, bins+1))
    rows = []
    for (stratum, b), cell in df.groupby(["stratum", "bin"], sort=True):
        k = int(np.floor(len(cell)*tail_fraction))
        if k < 2:
            continue
        ordered = cell.sort_values([f"F_{scorer}", "id"])
        low, high = ordered.iloc[:k], ordered.iloc[-k:]
        distances = np.abs(low[key].to_numpy()[:, None] - high[key].to_numpy()[None, :])
        # Penalize inadmissible edges enough to first maximize admissible matches.
        cost = np.where(distances <= caliper, distances, (k+1)*(sd+1))
        ii, jj = linear_sum_assignment(cost)
        for i, j in zip(ii, jj):
            if distances[i, j] > caliper:
                continue
            lo, hi = low.iloc[i], high.iloc[j]
            if lo[f"F_{scorer}"] >= hi[f"F_{scorer}"]:
                continue
            row = dict(scorer=scorer, coordinate=coordinate, stratum=stratum,
                       bin=int(b)+1, bin_left=edges[int(b)], bin_right=edges[int(b)+1],
                       generator=lo.model, paper=lo.paper, group=lo.group,
                       coordinate_sd=sd, caliper=caliper,
                       coordinate_difference=abs(lo[key]-hi[key]))
            for label, item in (("low", lo), ("high", hi)):
                for col in ("id", "active"):
                    row[f"{label}_{col}"] = item[col]
                for score in ("E", "CDE", "F"):
                    row[f"{label}_{score}"] = item[f"{score}_{scorer}"]
            rows.append(row)
    result = pd.DataFrame(rows)
    if len(result):
        assert result.low_id.is_unique and result.high_id.is_unique
        assert set(result.low_id).isdisjoint(result.high_id)
        assert (result.coordinate_difference <= result.caliper + 1e-12).all()
        assert (result.low_F < result.high_F).all()
    return result


def summary(pairs, bootstrap=10000):
    n = len(pairs)
    if not n:
        return dict(n_pairs=0)
    lo, hi = pairs.low_active.to_numpy(dtype=int), pairs.high_active.to_numpy(dtype=int)
    difference = lo-hi
    rng = np.random.default_rng(20261024)
    # Resample complete pairs, preserving the two observations' dependence.
    boot = difference[rng.integers(0, n, size=(bootstrap, n))].mean(axis=1)
    ci = np.quantile(boot, [.025, .975])
    wins, losses = int(np.sum(difference == 1)), int(np.sum(difference == -1))
    p = binomtest(wins, wins+losses, .5).pvalue if wins+losses else 1.
    wl, wh = wilson(lo.sum(), n), wilson(hi.sum(), n)
    coord = pairs.coordinate.iloc[0]
    return dict(n_pairs=n, low_active=int(lo.sum()), high_active=int(hi.sum()),
                low_fraction=float(lo.mean()), high_fraction=float(hi.mean()),
                low_ci_lower=wl[0], low_ci_upper=wl[1],
                high_ci_lower=wh[0], high_ci_upper=wh[1],
                difference=float(difference.mean()), difference_ci_lower=ci[0],
                difference_ci_upper=ci[1], discordant_low_only=wins,
                discordant_high_only=losses, mcnemar_exact_p=float(p),
                mean_abs_match_distance=float(pairs.coordinate_difference.mean()),
                max_abs_match_distance=float(pairs.coordinate_difference.max()),
                caliper=float(pairs.caliper.iloc[0]),
                mean_low_coordinate=float(pairs[f"low_{coord}"].mean()),
                mean_high_coordinate=float(pairs[f"high_{coord}"].mean()),
                mean_F_gap=float((pairs.high_F-pairs.low_F).mean()))


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adjusted = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    result = np.empty_like(p)
    result[order] = adjusted
    return result


def save(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / "figures" / f"{stem}.{ext}", bbox_inches="tight")
    plt.close(fig)


def fraction_plot(ax, pairs, by):
    values = sorted(pairs[by].unique())
    for side, offset, color, label in (("low", -.10, GREEN, "Lower F"),
                                      ("high", .10, RED, "Higher F")):
        for i, value in enumerate(values):
            subset = pairs[pairs[by] == value]
            n, k = len(subset), subset[f"{side}_active"].sum()
            ci = wilson(k, n)
            ax.errorbar(i+offset, k/n, yerr=[[max(0, k/n-ci[0])], [max(0, ci[1]-k/n)]],
                        fmt="o", color=color, capsize=3, ms=5,
                        label=label if i == 0 else None)
    labels = [f"{v}\n(n={sum(pairs[by] == v)}/arm)" for v in values]
    ax.set_xticks(range(len(values)), labels, fontsize=8)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylim(0, max(.15, ax.get_ylim()[1]*1.08))
    ax.set_ylabel("Measured active fraction")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=.15)


def plot_controls(df, natural, fits, pairs, summaries, coordinate, models=MODELS,
                  cohort="Netti_DCA", suffix_override=None):
    fig, axes = plt.subplots(len(models), 3, figsize=(16, 4.3*len(models)),
                             layout="constrained", squeeze=False)
    which = "3" if coordinate == "CDE" else "9"
    cohort_text = ("Netti 2026 designs; paired within generating model and divergence group"
                   if cohort == "Netti_DCA" else
                   "Russ 2020 DCA designs; paired within temperature and regularization group")
    fig.suptitle(f"Chorismate mutase · Figure {which} adaptation · matched {coordinate}\n"
                 + cohort_text, fontsize=16)
    for r, scorer in enumerate(models):
        ax, fractions, sources = axes[r]
        p = pairs[(pairs.scorer == scorer) & (pairs.coordinate == coordinate)]
        fit = fits[fits.scorer == scorer].iloc[0]
        for active, color, label, size, alpha in ((0, GRAY, "Inactive design", 6, .35),
                                                  (1, "#e0a323", "Active design", 10, .65)):
            d = df[df.active == active]
            ax.scatter(d[f"CDE_{scorer}"], d[f"E_{scorer}"], s=size,
                       c=color, alpha=alpha, label=label, rasterized=True, linewidths=0)
        ax.scatter(natural[f"CDE_{scorer}"], natural[f"E_{scorer}"], s=4,
                   color="#486aa3", alpha=.10, label="Natural reference", rasterized=True)
        xx = np.array(ax.get_xlim())
        ax.plot(xx, fit.lambda_ * xx + fit.intercept, "--", color="#34445b", lw=1.5,
                label=f"Natural band (r={fit.pearson_r:.2f})")
        for side, color, marker in (("low", GREEN, "*"), ("high", RED, "D")):
            if len(p):
                ax.scatter(p[f"{side}_CDE"], p[f"{side}_E"], s=12 if side == "low" else 7,
                           color=color, marker=marker, alpha=.4, linewidths=0, rasterized=True)
        ax.set(xlabel="Summed CDE (nats)", ylabel="Potts energy E (nats)",
               title=f"{scorer} scoring model")
        if r == 0:
            ax.legend(fontsize=7, frameon=False, loc="best")
        fraction_plot(fractions, p, "bin")
        fractions.set_xlabel(f"{coordinate} quantile bin (low → high)")
        stat = summaries[(summaries.scorer == scorer) & (summaries.coordinate == coordinate)
                         & (summaries.cohort == cohort)].iloc[0]
        fractions.set_title(f"Lower − higher F: {100*stat.difference:+.1f} pp\n"
                            f"95% paired CI [{100*stat.difference_ci_lower:+.1f}, "
                            f"{100*stat.difference_ci_upper:+.1f}] pp; n={int(stat.n_pairs)} pairs", fontsize=10)
        fraction_plot(sources, p, "generator")
        sources.set_xlabel("Generating model")
        sources.set_title("Same matched pairs, separated by generator", fontsize=10)
    suffix = suffix_override if suffix_override is not None else ("" if len(models) > 1 else f"_{models[0]}")
    save(fig, f"fig{which}_cm{suffix}")


def plot_overview(df, fits):
    fig, axes = plt.subplots(2, 4, figsize=(17, 8), layout="constrained")
    fig.suptitle("Measured CM sequences in the energy–CDE plane", fontsize=16)
    for j, scorer in enumerate(MODELS):
        fit = fits[fits.scorer == scorer].iloc[0]
        for i, (paper, title) in enumerate((("Netti_et_al_2026", "Netti designs"),
                                          ("Russ_et_al_2020", "Russ designs"))):
            ax = axes[i,j]
            d = df[(df.paper == paper) & (df.category == "artificial")]
            for active, color, label in ((0, GRAY, "Inactive"), (1, GREEN, "Active")):
                g = d[d.active == active]
                ax.scatter(g[f"CDE_{scorer}"], g[f"E_{scorer}"], s=8, c=color,
                           alpha=.40, label=label, linewidths=0, rasterized=True)
            xx = np.array(ax.get_xlim())
            ax.plot(xx, fit.lambda_*xx + fit.intercept, "--", c="#34445b", lw=1.5)
            ax.set(title=f"{title} · {scorer}", xlabel="Summed CDE (nats)", ylabel="E (nats)")
            if i == j == 0:
                ax.legend(frameon=False)
    save(fig, "energy_cde_by_study")


def main():
    (ROOT / "figures").mkdir(exist_ok=True)
    df = pd.read_csv(ROOT / "results/scored_sequences.tsv", sep="\t", keep_default_na=False)
    natural = pd.read_csv(ROOT / "results/scored_natural_msa.tsv", sep="\t")
    fits = pd.read_csv(ROOT / "results/natural_band_fits.tsv", sep="\t")
    netti = df[df.paper == "Netti_et_al_2026"].copy()
    russ = df[(df.paper == "Russ_et_al_2020") & (df.model == "bmDCA")].copy()
    cohorts = {"Netti_DCA": netti, "Russ_DCA": russ,
               "All_DCA": pd.concat([netti, russ]),
               "Russ_profile_control": df[df.model == "profile"],
               "Russ_natural_control": df[df.category == "natural"]}
    for m in MODELS:
        cohorts[f"Netti_generated_{m}"] = netti[netti.model == m]
    all_pairs, all_stats, bin_stats, metrics = [], [], [], []
    for cohort, d in cohorts.items():
        for scorer in MODELS:
            for coordinate in ("CDE", "E"):
                p = match(d, scorer, coordinate)
                p["cohort"] = cohort
                all_pairs.append(p)
                stat = summary(p)
                all_stats.append(dict(cohort=cohort, scorer=scorer, coordinate=coordinate, **stat))
                if len(p):
                    for b, subset in p.groupby("bin"):
                        bin_stats.append(dict(cohort=cohort, scorer=scorer, coordinate=coordinate,
                                              bin=b, **summary(subset, bootstrap=2000)))
            if d.active.nunique() == 2:
                for score, direction in (("E", -1), ("F", -1), ("CDE", 1)):
                    values = d[f"{score}_{scorer}"] * direction
                    metrics.append(dict(cohort=cohort, scorer=scorer, score=score, n=len(d),
                                        active=int(d.active.sum()), prevalence=d.active.mean(),
                                        activity_AUROC=roc_auc_score(d.active, values),
                                        average_precision=average_precision_score(d.active, values),
                                        spearman_enrichment=spearmanr(
                                            values, d.normalized_enrichment.astype(float)).statistic))
    pairs = pd.concat(all_pairs, ignore_index=True)
    stats = pd.DataFrame(all_stats)
    # Eight primary tests: four frozen scoring models by two matched coordinates.
    primary = stats.cohort == "Netti_DCA"
    stats.loc[primary, "primary_holm_p"] = holm(stats.loc[primary, "mcnemar_exact_p"])
    pairs.to_csv(ROOT / "results/matched_pairs.tsv", sep="\t", index=False)
    stats.to_csv(ROOT / "results/matched_summary.tsv", sep="\t", index=False)
    pd.DataFrame(bin_stats).to_csv(ROOT / "results/matched_by_bin.tsv", sep="\t", index=False)
    pd.DataFrame(metrics).to_csv(ROOT / "results/ranking_metrics.tsv", sep="\t", index=False)
    sensitivity = []
    for scorer in MODELS:
        for coord in ("CDE", "E"):
            for bins in (4, 6, 8):
                for caliper in (.02, .05, .10, .20):
                    p = match(netti, scorer, coord, bins=bins, caliper_sd=caliper)
                    sensitivity.append(dict(scorer=scorer, coordinate=coord, bins=bins,
                                            caliper_sd=caliper, **summary(p, bootstrap=2000)))
    pd.DataFrame(sensitivity).to_csv(ROOT / "results/matching_sensitivity.tsv", sep="\t", index=False)
    # Rounded Russ labels have a documented boundary ambiguity; remove all six boundaries.
    boundary = russ[~russ.at_rounded_cutoff.astype(str).str.lower().eq("true")]
    boundary_stats = []
    for scorer in MODELS:
        for coord in ("CDE", "E"):
            p = match(boundary, scorer, coord)
            boundary_stats.append(dict(scorer=scorer, coordinate=coord, **summary(p)))
    pd.DataFrame(boundary_stats).to_csv(ROOT / "results/russ_cutoff_sensitivity.tsv", sep="\t", index=False)
    primary_pairs = pairs[pairs.cohort == "Netti_DCA"]
    for coordinate in ("CDE", "E"):
        plot_controls(netti, natural, fits, primary_pairs, stats, coordinate)
        plot_controls(netti, natural, fits, primary_pairs, stats, coordinate, models=("bmDCA",))
        plot_controls(russ, natural, fits, pairs[pairs.cohort == "Russ_DCA"], stats,
                      coordinate, models=("bmDCA",), cohort="Russ_DCA",
                      suffix_override="_russ_bmDCA")
    plot_overview(df, fits)
    params = dict(seed=20261024, bins=6, tail_fraction=1/3, caliper_sd=.10,
                  bootstrap_resamples=10000, primary_cohort="Netti_DCA",
                  score_calibration="unweighted OLS on 1258 valid natural MSA sequences",
                  entropy="sum over 96 columns, 21 states, natural logarithms, T=1",
                  matching="within paper, generator, divergence group, temperature, regularization",
                  p_value="two-sided exact McNemar; Holm across 8 primary comparisons")
    (ROOT / "results/analysis_parameters.json").write_text(json.dumps(params, indent=2))
    print(stats[primary].to_string(index=False), flush=True)
    print("Analysis and figures complete", flush=True)


if __name__ == "__main__":
    main()
