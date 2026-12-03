"""Fast package validation; use --model-check to load and rescore two sequences."""

from __future__ import annotations

import argparse

from protein_analysis import (
    PackagePaths,
    check_package,
    dms_correlations,
    evaluate_random_mutants,
    fit_energy_entropy,
    load_dms_scores,
    load_mutant_scores,
    load_natural_scores,
    load_potts_model,
    paper_checks,
    prepare_ctx_mid,
    save_tables,
    verify_model_cache,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-check",
        action="store_true",
        help="Load the large Potts checkpoint and rescore two cached sequences.",
    )
    args = parser.parse_args()

    paths = PackagePaths()
    inventory = check_package(paths, require_model=args.model_check)
    natural, fit_summary = fit_energy_entropy(load_natural_scores(paths))
    mutants = load_mutant_scores(paths, natural)
    auroc_table, _, _ = evaluate_random_mutants(
        natural, mutants, fit_summary["lambda"]
    )
    ctx_mid = prepare_ctx_mid(load_dms_scores(paths, fit_summary["lambda"]))
    correlations = dms_correlations(ctx_mid)
    checks = paper_checks(fit_summary, auroc_table, correlations)
    save_tables(paths, fit_summary, auroc_table, correlations, checks)

    print(inventory.to_string(index=False))
    print("\nBand summary:")
    print(fit_summary)
    print("\nPaper checks:")
    print(checks.groupby("Section")["Pass at paper precision"].agg(["sum", "count"]))
    if not checks["Pass at paper precision"].all():
        print(checks.loc[~checks["Pass at paper precision"]].to_string(index=False))
        raise SystemExit("One or more paper-value checks failed.")

    if args.model_check:
        params, device = load_potts_model(paths)
        model_check = verify_model_cache(natural, params, device)
        print("\nModel/cache check:")
        print(model_check.to_string(index=False))
        maximum_error = model_check.filter(like="abs_error").to_numpy().max()
        if maximum_error >= 1e-3:
            raise SystemExit(f"Model/cache maximum error is too large: {maximum_error}")

    print("\nPackage verification passed.")


if __name__ == "__main__":
    main()
