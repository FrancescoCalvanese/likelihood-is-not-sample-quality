"""Score aligned CM sequences with the four published, frozen Potts models."""
from pathlib import Path
import hashlib
import json
import zipfile

import numpy as np
import pandas as pd
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent
TOKENS = "-ACDEFGHIKLMNPQRSTVWY"
MODELS = ("bmDCA", "meDCA", "eaDCA", "edDCA")


def read_fasta(text):
    ids, sequences = [], []
    for line in text.splitlines():
        if line.startswith(">"):
            ids.append(line[1:])
            sequences.append("")
        elif line.strip():
            sequences[-1] += line.strip()
    return ids, sequences


def encode(sequences):
    assert set(map(len, sequences)) == {96}, "All inputs must retain the 96 aligned columns"
    mapping = {a: i for i, a in enumerate(TOKENS)}
    return np.array([[mapping[a] for a in s] for s in sequences], dtype=np.int64)


def load_model(name):
    archive = ROOT / "sources" / f"{name}_params.zip"
    manifest = json.loads((ROOT / "sources/download_manifest.json").read_text())
    entry = next(x for x in manifest["files"] if x["repository_path"].endswith(archive.name))
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == entry["sha256"]
    cache = archive.with_suffix(".npz")
    if cache.exists():
        with np.load(cache) as v:
            return v["h"], v["J"]
    h = np.zeros((96, 21), dtype=np.float64)
    J = np.zeros((96, 21, 96, 21), dtype=np.float64)
    aa = {a: i for i, a in enumerate(TOKENS)}
    n_fields = 0
    with zipfile.ZipFile(archive) as z:
        filename = next(n for n in z.namelist() if n.endswith(".dat"))
        with z.open(filename) as f:
            for line in f:
                p = line.decode().split()
                if not p:
                    continue
                if p[0] == "J":
                    i, j = int(p[1]), int(p[2])
                    a, b = aa[p[3]], aa[p[4]]
                    assert i < j, "Expected one entry per upper-triangular coupling"
                    J[i, a, j, b] = J[j, b, i, a] = float(p[5])
                elif p[0] == "h":
                    h[int(p[1]), aa[p[2]]] = float(p[3])
                    n_fields += 1
                else:
                    raise ValueError(f"Unknown parameter line: {p}")
    assert n_fields == 96 * 21
    np.savez_compressed(cache, h=h, J=J)
    return h, J


def score(x, h, J, batch_size=128):
    """Exact T=1 energy and SUM of conditional entropies, using natural logs."""
    energies, entropies = [], []
    for start in range(0, len(x), batch_size):
        a = x[start:start + batch_size]
        local = np.broadcast_to(h, (len(a), *h.shape)).copy()
        for j in range(a.shape[1]):
            local += J[:, :, j, a[:, j]].transpose(2, 0, 1)
        selected = np.take_along_axis(local, a[:, :, None], axis=2).squeeze(2)
        # local includes both directions of each interaction; count pairs once.
        e = -0.5 * (selected.sum(axis=1) + h[np.arange(96), a].sum(axis=1))
        logp = local - logsumexp(local, axis=2, keepdims=True)
        s = -(np.exp(logp) * logp).sum(axis=(1, 2))
        energies.append(e)
        entropies.append(s)
    return np.concatenate(energies), np.concatenate(entropies)


def direct_energy(a, h, J):
    return -sum(h[i, a[i]] for i in range(96)) - sum(
        J[i, a[i], j, a[j]] for i in range(96) for j in range(i + 1, 96)
    )


def verify_math(x, h, J):
    """Independent pair sum and exhaustive one-site mutants check signs and factors."""
    e, s = score(x[:3], h, J)
    direct = np.array([direct_energy(a, h, J) for a in x[:3]])
    np.testing.assert_allclose(e, direct, atol=1e-9)
    a = x[0]
    max_error = 0.0
    for i in (0, 37, 95):
        mutants = np.tile(a, (21, 1))
        mutants[:, i] = np.arange(21)
        exact_e = np.array([direct_energy(v, h, J) for v in mutants])
        local = h[i].copy()
        for j in range(96):
            local += J[i, :, j, a[j]]
        p_direct = np.exp(-exact_e - logsumexp(-exact_e))
        p_local = np.exp(local - logsumexp(local))
        max_error = max(max_error, float(np.max(np.abs(p_direct - p_local))))
        np.testing.assert_allclose(p_direct, p_local, atol=1e-11)
    assert np.all((s >= 0) & (s <= 96 * np.log(21)))
    return {"energy_max_absolute_error": float(np.max(np.abs(e - direct))),
            "conditional_probability_max_absolute_error": max_error}


def main():
    (ROOT / "results").mkdir(exist_ok=True)
    audit = pd.read_csv(DATA / "sequence_audit.tsv", sep="\t", keep_default_na=False)
    assert len(audit) == 5758 and audit.id.is_unique
    for filename in ("artificial_designs.fasta", "russ_natural_variants.fasta"):
        ids, seq = read_fasta((DATA / filename).read_text())
        subset = audit[audit.output_fasta == filename].sort_values("fasta_record_number")
        assert [v.split()[0] for v in ids] == subset.id.tolist()
        assert seq == subset.aligned_sequence.tolist()
        labels = np.loadtxt(DATA / filename.replace(".fasta", "_labels.txt"), dtype=int)
        np.testing.assert_array_equal(labels, subset.label.astype(int))
    audit["active"] = (audit.label.astype(int) == 1).astype(int)
    x = encode(audit.aligned_sequence.tolist())
    with zipfile.ZipFile(ROOT / "sources/CM_130530_MC.zip") as z:
        nat_ids, nat_seq = read_fasta(z.read("CM_130530_MC.fasta").decode())
    natural = pd.DataFrame({"msa_record": np.arange(1, len(nat_ids)+1),
                            "header": nat_ids, "aligned_sequence": nat_seq})
    valid = natural.aligned_sequence.map(lambda s: len(s) == 96 and set(s) <= set(TOKENS))
    natural[~valid].to_csv(ROOT / "results/excluded_natural_msa.tsv", sep="\t", index=False)
    natural = natural[valid].copy()
    xn = encode(natural.aligned_sequence.tolist())
    fits, validations = [], {}
    for model in MODELS:
        print(f"Loading and scoring {model}", flush=True)
        h, J = load_model(model)
        validations[model] = verify_math(x, h, J)
        e, s = score(x, h, J)
        en, sn = score(xn, h, J)
        slope, intercept = np.polyfit(sn, en, 1)
        assert slope > 0, "Direction of lower-F/high-CDE interpretation must be checked"
        for frame, energy, entropy in ((audit, e, s), (natural, en, sn)):
            frame[f"E_{model}"] = energy
            frame[f"CDE_{model}"] = entropy
            frame[f"F_{model}"] = energy - slope * entropy
            frame[f"residual_{model}"] = energy - slope * entropy - intercept
        fits.append(dict(scorer=model, lambda_=slope, intercept=intercept,
                         pearson_r=np.corrcoef(sn, en)[0, 1], n_natural=len(sn),
                         energy_p10_p90=np.diff(np.quantile(en, [.1,.9]))[0],
                         F_p10_p90=np.diff(np.quantile(en-slope*sn, [.1,.9]))[0]))
        print(f"  natural n={len(sn)}; lambda={slope:.5f}; r={fits[-1]['pearson_r']:.4f}", flush=True)
    audit.to_csv(ROOT / "results/scored_sequences.tsv", sep="\t", index=False)
    natural.to_csv(ROOT / "results/scored_natural_msa.tsv", sep="\t", index=False)
    pd.DataFrame(fits).to_csv(ROOT / "results/natural_band_fits.tsv", sep="\t", index=False)
    (ROOT / "results/scoring_validation.json").write_text(json.dumps(validations, indent=2))
    print("Scoring complete", flush=True)


if __name__ == "__main__":
    main()
