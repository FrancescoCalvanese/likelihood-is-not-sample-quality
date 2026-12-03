"""Checks for provenance, score mathematics, phenotype-blind matching and saved results."""
import hashlib
import json
import numpy as np
import pandas as pd
from analyze import ROOT, MODELS, match
from score import encode, load_model, verify_math


def main():
    checks = {}
    manifest = json.loads((ROOT / "sources/download_manifest.json").read_text())
    for item in manifest["files"]:
        filename = item["repository_path"].split("/")[-1]
        assert hashlib.sha256((ROOT / "sources" / filename).read_bytes()).hexdigest() == item["sha256"]
    checks["five_upstream_checksums"] = "passed"
    scored = pd.read_csv(ROOT / "results/scored_sequences.tsv", sep="\t", keep_default_na=False)
    assert len(scored) == 5758 and scored.id.is_unique
    assert scored.active.sum() == 1263
    checks["input_counts"] = "5758 sequences, 1263 active, unique IDs"
    fits = pd.read_csv(ROOT / "results/natural_band_fits.tsv", sep="\t")
    netti = scored[scored.paper == "Netti_et_al_2026"].copy()
    for model in MODELS:
        h, J = load_model(model)
        checks[f"math_{model}"] = verify_math(encode(scored.aligned_sequence.tolist()[:3]), h, J)
        fit = fits[fits.scorer == model].iloc[0]
        np.testing.assert_allclose(scored[f"F_{model}"],
                                   scored[f"E_{model}"]-fit.lambda_*scored[f"CDE_{model}"], atol=1e-10)
        for coordinate in ("CDE", "E"):
            p = match(netti, model, coordinate)
            shuffled = netti.copy()
            shuffled["active"] = np.random.default_rng(22).permutation(shuffled.active)
            q = match(shuffled, model, coordinate)
            assert p[["low_id", "high_id"]].equals(q[["low_id", "high_id"]])
    checks["phenotype_blind_matching"] = "all 8 primary comparisons unchanged after label permutation"
    pairs = pd.read_csv(ROOT / "results/matched_pairs.tsv", sep="\t")
    lookup = scored.set_index("id")
    for side in ("low", "high"):
        np.testing.assert_array_equal(pairs[f"{side}_active"], lookup.loc[pairs[f"{side}_id"], "active"])
    for (cohort, model, coordinate), p in pairs.groupby(["cohort", "scorer", "coordinate"]):
        assert p.low_id.is_unique and p.high_id.is_unique
        assert set(p.low_id).isdisjoint(p.high_id)
        assert (p.low_F < p.high_F).all()
        assert (p.coordinate_difference <= p.caliper + 1e-10).all()
        for col in ("paper", "model", "group", "T", "regularization"):
            assert (lookup.loc[p.low_id, col].to_numpy() == lookup.loc[p.high_id, col].to_numpy()).all()
    checks["saved_pairs"] = "labels, source strata, disjointness, score ordering and calipers passed"
    (ROOT / "results/verification.json").write_text(json.dumps(checks, indent=2))
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
