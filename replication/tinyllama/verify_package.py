"""Fast cached-mode validation; use --model-check for two TinyLlama rescores."""

from __future__ import annotations

import argparse

from tinyllama_analysis import (
    PackagePaths,
    check_package,
    evaluate_corruptions,
    fit_energy_entropy,
    load_corrupted_scores,
    load_natural_scores,
    paper_checks,
    prepare_recompute_runtime,
    save_outputs,
    verify_model_cache,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-check",
        action="store_true",
        help="Download/load TinyLlama and rescore two cached continuations.",
    )
    parser.add_argument(
        "--run-name",
        default="",
        help=(
            "Validate a named run under custom_runs/. "
            "The default empty value validates the bundled paper caches."
        ),
    )
    args = parser.parse_args()

    paths = PackagePaths(run_name=args.run_name)
    inventory = check_package(paths, require_unigram=args.model_check)
    natural, fit_summary = fit_energy_entropy(load_natural_scores(paths))
    _, corrupted, invariance = load_corrupted_scores(
        paths,
        natural,
        fit_summary["lambda"],
    )
    results = evaluate_corruptions(
        natural,
        corrupted,
        fit_summary["lambda"],
    )
    checks = paper_checks(fit_summary, results)
    save_outputs(paths, fit_summary, results, checks)

    print(inventory.to_string(index=False))
    print("\nBand summary:")
    print(fit_summary)
    print("\nWord-swap invariance:")
    print(invariance)
    print("\nPaper checks:")
    print(
        checks.groupby("Section")["Pass at paper precision"]
        .agg(["sum", "count"])
        .to_string()
    )
    if not paths.run_name and not checks["Pass at paper precision"].all():
        print(checks.loc[~checks["Pass at paper precision"]].to_string(index=False))
        raise SystemExit("One or more paper-value checks failed.")
    if paths.run_name:
        print(
            "\nCustom run selected; bundled paper-value assertions were skipped."
        )

    if args.model_check:
        runtime = prepare_recompute_runtime(paths)
        model_check = verify_model_cache(natural, runtime)
        print("\nModel/cache check:")
        print(model_check.to_string(index=False))
        maximum_error = model_check.filter(like="abs_error").to_numpy().max()
        if maximum_error >= 1e-3:
            raise SystemExit(
                f"Model/cache maximum error is too large: {maximum_error}"
            )

    print("\nPackage verification passed.")


if __name__ == "__main__":
    main()
