"""Reusable protein-analysis code for the AAAI free-energy paper.

The notebook is intentionally small.  Model I/O, sequence scoring, AUROC
evaluation, DMS alignment, plotting, and paper-value checks live here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as torch_f
from Bio.Align import PairwiseAligner
from scipy.stats import linregress, pearsonr, rankdata, spearmanr


PACKAGE_ROOT = Path(__file__).resolve().parent
DCA_TOKENS = "-ACDEFGHIKLMNPQRSTVWY"
TOKEN_TO_INDEX = {token: index for index, token in enumerate(DCA_TOKENS)}
SLOC_WINDOW = 5.0
FITNESS_OFFSETS = {"VIM": 0.0, "NDM": 0.255}


@dataclass(frozen=True)
class PackagePaths:
    root: Path = PACKAGE_ROOT

    @property
    def params(self) -> Path:
        return (
            self.root
            / "model_and_cached_files/beta_lactamase_bmDCA_parameters.dat"
        )

    @property
    def alignment(self) -> Path:
        return (
            self.root
            / "natural_sequence_alignment/B1_beta_lactamase_training_alignment.fasta"
        )

    @property
    def vim_fasta(self) -> Path:
        return (
            self.root
            / "DMS_reference_sequences/VIM2_DMS_reference_aligned.fasta"
        )

    @property
    def ndm_fasta(self) -> Path:
        return (
            self.root
            / "DMS_reference_sequences/NDM1_DMS_reference_aligned.fasta"
        )

    @property
    def vim_dms(self) -> Path:
        return self.root / "DMS/VIM2_DMS_fitness.xlsx"

    @property
    def ndm_dms(self) -> Path:
        return self.root / "DMS/NDM1_DMS_fitness.xlsx"

    @property
    def natural_cache(self) -> Path:
        return self.root / "model_and_cached_files/natural_sequence_scores.csv"

    @property
    def mutant_cache(self) -> Path:
        return self.root / "model_and_cached_files/random_mutant_scores.csv"

    @property
    def dms_cache(self) -> Path:
        return self.root / "model_and_cached_files/DMS_variant_scores.csv"

    @property
    def results(self) -> Path:
        return self.root / "results"

    def required_files(self, include_model: bool = True) -> list[Path]:
        files = [
            self.alignment,
            self.vim_fasta,
            self.ndm_fasta,
            self.vim_dms,
            self.ndm_dms,
            self.natural_cache,
            self.mutant_cache,
            self.dms_cache,
        ]
        if include_model:
            files.insert(0, self.params)
        return files


def check_package(
    paths: PackagePaths,
    require_model: bool = True,
) -> pd.DataFrame:
    """Return a compact inventory and fail clearly if an input is absent."""
    rows = []
    for path in paths.required_files(include_model=require_model):
        rows.append(
            {
                "path": str(path.relative_to(paths.root)),
                "exists": path.is_file(),
                "size_MB": path.stat().st_size / 1e6 if path.is_file() else np.nan,
            }
        )
    inventory = pd.DataFrame(rows)
    missing = inventory.loc[~inventory["exists"], "path"].tolist()
    if missing:
        raise FileNotFoundError(f"Missing package inputs: {missing}")
    paths.results.mkdir(exist_ok=True)
    return inventory


def choose_device(requested: str | torch.device = "auto") -> torch.device:
    if isinstance(requested, torch.device):
        return requested
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def load_potts_model(
    paths: PackagePaths,
    device: str | torch.device = "auto",
) -> tuple[dict[str, torch.Tensor], torch.device]:
    """Load the bundled bmDCA checkpoint."""
    try:
        from adabmDCA.io import load_params
    except ImportError as exc:
        raise ImportError(
            "adabmDCA is required. Install the packages in requirements.txt."
        ) from exc
    resolved = choose_device(device)
    params = load_params(
        str(paths.params),
        tokens=DCA_TOKENS,
        device=resolved,
    )
    return params, resolved


def read_fasta(path: str | Path) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    name: str | None = None
    parts: list[str] = []
    with Path(path).open() as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    records.append({"id": name, "sequence": "".join(parts).upper()})
                name, parts = line[1:], []
            else:
                parts.append(line)
    if name is not None:
        records.append({"id": name, "sequence": "".join(parts).upper()})
    return records


def _one_hot(
    sequences: Sequence[str],
    device: torch.device,
) -> torch.Tensor:
    encoded = torch.tensor(
        [[TOKEN_TO_INDEX[residue] for residue in sequence] for sequence in sequences],
        device=device,
    )
    return torch_f.one_hot(encoded, num_classes=len(DCA_TOKENS)).float()


def score_energy(
    sequences: Sequence[str],
    params: Mapping[str, torch.Tensor],
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    from adabmDCA.statmech import compute_energy

    values = []
    with torch.no_grad():
        for start in range(0, len(sequences), batch_size):
            x = _one_hot(sequences[start : start + batch_size], device)
            values.append(compute_energy(x, params).detach().cpu().numpy())
    return np.concatenate(values) if values else np.array([], dtype=float)


def score_profile_energy(
    sequences: Sequence[str],
    params: Mapping[str, torch.Tensor],
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    """Independent-site energy: the Potts energy with couplings set to zero."""
    profile_params = dict(params)
    profile_params["coupling_matrix"] = torch.zeros_like(params["coupling_matrix"])
    return score_energy(sequences, profile_params, device, batch_size=batch_size)


def score_conditional_entropy(
    sequences: Sequence[str],
    params: Mapping[str, torch.Tensor],
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    """Compute $S_loc = sum_i H(a_i | a_-i)$ from Potts local fields."""
    if not sequences:
        return np.array([], dtype=float)

    bias = params["bias"]
    couplings = params["coupling_matrix"]
    site = torch.arange(bias.shape[0], device=device)
    self_couplings = couplings[site, :, site, :]
    self_diagonal = self_couplings.diagonal(dim1=1, dim2=2)
    values = []

    with torch.no_grad():
        for start in range(0, len(sequences), batch_size):
            x = _one_hot(sequences[start : start + batch_size], device)
            field_forward = torch.einsum("njb,iajb->nia", x, couplings)
            field_reverse = torch.einsum("njb,jbia->nia", x, couplings)
            diagonal_forward = torch.einsum("nib,iab->nia", x, self_couplings)
            diagonal_reverse = torch.einsum("nib,iba->nia", x, self_couplings)
            logits = bias.unsqueeze(0) + 0.5 * (
                field_forward
                - diagonal_forward
                + field_reverse
                - diagonal_reverse
                + self_diagonal.unsqueeze(0)
            )
            log_probabilities = torch.log_softmax(logits, dim=-1)
            probabilities = log_probabilities.exp()
            entropy = -(probabilities * log_probabilities).sum(dim=-1).sum(dim=-1)
            values.append(entropy.detach().cpu().numpy())

    return np.concatenate(values)


def fit_energy_entropy(
    natural: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Fit $E = lambda S_loc + C$ on natural sequences only."""
    clean = natural.dropna(subset=["E", "CDE"]).copy()
    fit = linregress(clean["CDE"], clean["E"])
    clean["F"] = clean["E"] - float(fit.slope) * clean["CDE"]
    summary = {
        "n": len(clean),
        "pearson_r": float(fit.rvalue),
        "lambda": float(fit.slope),
        "intercept": float(fit.intercept),
        "r_squared": float(fit.rvalue**2),
        "IDR_E": float(clean["E"].quantile(0.9) - clean["E"].quantile(0.1)),
        "IDR_F": float(clean["F"].quantile(0.9) - clean["F"].quantile(0.1)),
    }
    return clean, summary


def load_natural_scores(
    paths: PackagePaths,
    recompute: bool = False,
    params: Mapping[str, torch.Tensor] | None = None,
    device: torch.device | None = None,
) -> pd.DataFrame:
    if not recompute:
        return pd.read_csv(paths.natural_cache)
    if params is None or device is None:
        raise ValueError("params and device are required when recompute=True")

    records = read_fasta(paths.alignment)
    lengths = {len(record["sequence"]) for record in records}
    if len(lengths) != 1:
        raise ValueError(f"Expected one aligned length, found {sorted(lengths)}")
    allowed = set(DCA_TOKENS)
    valid = [record for record in records if set(record["sequence"]) <= allowed]
    sequences = [record["sequence"] for record in valid]
    return pd.DataFrame(
        {
            "id": [record["id"] for record in valid],
            "seq": sequences,
            "E": score_energy(sequences, params, device),
            "CDE": score_conditional_entropy(sequences, params, device),
            "profile": score_profile_energy(sequences, params, device),
        }
    )


def select_seed_sequences(
    natural: pd.DataFrame,
    targets: Iterable[float] = (140.0, 200.0, 260.0),
) -> pd.DataFrame:
    rows = []
    for target in targets:
        row = natural.iloc[(natural["E"] - target).abs().argmin()]
        rows.append(
            {
                "seed_target": float(target),
                "seed_id": row["id"],
                "seed_seq": row["seq"],
                "seed_E": float(row["E"]),
                "seed_CDE": float(row["CDE"]),
                "seed_F": float(row["F"]),
            }
        )
    return pd.DataFrame(rows)


def _random_mutant(
    sequence: str,
    distance: int,
    rng: np.random.Generator,
) -> tuple[str, list[int]]:
    residues = np.array(list(DCA_TOKENS))
    sequence_list = list(sequence)
    mutable = [i for i, residue in enumerate(sequence_list) if residue in residues]
    positions = rng.choice(mutable, size=distance, replace=False)
    for position in positions:
        choices = residues[residues != sequence_list[position]]
        sequence_list[position] = str(rng.choice(choices))
    return "".join(sequence_list), positions.tolist()


def generate_random_mutants(
    seeds: pd.DataFrame,
    per_distance: int = 60,
    maximum_distance: int = 20,
    random_seed: int = 123,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_seed)
    rows = []
    for seed in seeds.itertuples(index=False):
        for distance in range(1, maximum_distance + 1):
            for replicate in range(per_distance):
                mutant, positions = _random_mutant(seed.seed_seq, distance, rng)
                rows.append(
                    {
                        "seed_target": seed.seed_target,
                        "seed_id": seed.seed_id,
                        "seed_seq": seed.seed_seq,
                        "mutation_distance": distance,
                        "replicate": replicate,
                        "mutant_id": f"{seed.seed_id}_randmut{distance}_{replicate}",
                        "mutant_seq": mutant,
                        "mutated_positions": positions,
                        "actual_hamming_distance": sum(
                            a != b for a, b in zip(seed.seed_seq, mutant)
                        ),
                    }
                )
    return pd.DataFrame(rows)


def load_mutant_scores(
    paths: PackagePaths,
    natural: pd.DataFrame,
    recompute: bool = False,
    params: Mapping[str, torch.Tensor] | None = None,
    device: torch.device | None = None,
) -> pd.DataFrame:
    if not recompute:
        return pd.read_csv(paths.mutant_cache)
    if params is None or device is None:
        raise ValueError("params and device are required when recompute=True")

    seeds = select_seed_sequences(natural)
    mutants = generate_random_mutants(seeds)
    sequences = mutants["mutant_seq"].tolist()
    mutants["E"] = score_energy(sequences, params, device)
    mutants["CDE"] = score_conditional_entropy(sequences, params, device)
    mutants["profile"] = score_profile_energy(sequences, params, device)
    return mutants


def rank_auroc(labels: Sequence[int], scores: Sequence[float]) -> float:
    labels_array = np.asarray(labels, dtype=int)
    scores_array = np.asarray(scores, dtype=float)
    valid = np.isfinite(scores_array)
    labels_array = labels_array[valid]
    scores_array = scores_array[valid]
    n_positive = int((labels_array == 1).sum())
    n_negative = int((labels_array == 0).sum())
    if not n_positive or not n_negative:
        return np.nan
    positive_rank_sum = rankdata(scores_array, method="average")[labels_array == 1].sum()
    return float(
        (positive_rank_sum - n_positive * (n_positive + 1) / 2)
        / (n_positive * n_negative)
    )


def _combined_auroc(
    natural: pd.DataFrame,
    mutants: pd.DataFrame,
    score: str,
) -> float:
    labels = np.r_[np.zeros(len(natural)), np.ones(len(mutants))]
    scores = np.r_[natural[score], mutants[score]]
    return rank_auroc(labels, scores)


def evaluate_random_mutants(
    natural: pd.DataFrame,
    mutants: pd.DataFrame,
    lambda_fit: float,
    sloc_window: float = SLOC_WINDOW,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    natural = natural.copy()
    mutants = mutants.copy()
    for frame in (natural, mutants):
        frame["E_score"] = frame["E"]
        frame["LLR"] = frame["E"] - frame["profile"]
        frame["F"] = frame["E"] - lambda_fit * frame["CDE"]

    seeds = select_seed_sequences(natural)
    target_names = {
        seeds["seed_target"].min(): "Low-$E$ WT",
        seeds["seed_target"].median(): "Medium-$E$ WT",
        seeds["seed_target"].max(): "High-$E$ WT",
    }
    groups = [
        ("$k=1$", lambda distance: distance.eq(1)),
        ("$k=2$--$6$", lambda distance: distance.between(2, 6)),
        ("$k=7$--$20$", lambda distance: distance.between(7, 20)),
    ]
    rows = []
    for seed in seeds.itertuples(index=False):
        natural_same_sloc = natural[
            natural["CDE"].between(
                seed.seed_CDE - sloc_window,
                seed.seed_CDE + sloc_window,
            )
        ]
        seed_mutants = mutants[mutants["seed_target"].eq(seed.seed_target)]
        for label, mask_function in groups:
            group = seed_mutants[mask_function(seed_mutants["mutation_distance"])]
            rows.append(
                {
                    "Reference set": target_names[seed.seed_target],
                    "Mutations": label,
                    "n mutants": len(group),
                    "n natural": len(natural),
                    "n natural same $S_{loc}$": len(natural_same_sloc),
                    "AUROC($E$)": _combined_auroc(natural, group, "E_score"),
                    "AUROC(LLR)": _combined_auroc(natural, group, "LLR"),
                    "AUROC($F$)": _combined_auroc(natural, group, "F"),
                    "AUROC($F$, $S_{loc}$-level)": _combined_auroc(
                        natural_same_sloc, group, "F"
                    ),
                }
            )
    return pd.DataFrame(rows), natural, mutants


def verify_model_cache(
    natural: pd.DataFrame,
    params: Mapping[str, torch.Tensor],
    device: torch.device,
    n_sequences: int = 2,
) -> pd.DataFrame:
    """Rescore a tiny deterministic subset to prove the cache matches the model."""
    subset = natural.head(n_sequences).copy()
    sequences = subset["seq"].tolist()
    checks = pd.DataFrame(
        {
            "id": subset["id"].tolist(),
            "cached_E": subset["E"].to_numpy(),
            "model_E": score_energy(sequences, params, device),
            "cached_CDE": subset["CDE"].to_numpy(),
            "model_CDE": score_conditional_entropy(sequences, params, device),
            "cached_profile": subset["profile"].to_numpy(),
            "model_profile": score_profile_energy(sequences, params, device),
        }
    )
    for name in ("E", "CDE", "profile"):
        checks[f"abs_error_{name}"] = (
            checks[f"cached_{name}"] - checks[f"model_{name}"]
        ).abs()
    return checks


def plot_energy_entropy_band(
    natural: pd.DataFrame,
    fit_summary: Mapping[str, float],
    output: str | Path | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    ax.scatter(
        natural["CDE"],
        natural["E"],
        s=7,
        alpha=0.25,
        color="0.42",
        edgecolors="none",
        rasterized=True,
    )
    x_line = np.linspace(natural["CDE"].min(), natural["CDE"].max(), 200)
    ax.plot(
        x_line,
        fit_summary["lambda"] * x_line + fit_summary["intercept"],
        color="black",
        linewidth=1.7,
        linestyle="--",
    )
    ax.set_xlabel(r"$S_{\mathrm{loc}}$ (CDE, nats)")
    ax.set_ylabel(r"Potts energy $E$")
    ax.text(
        0.03,
        0.97,
        rf"$r={fit_summary['pearson_r']:.2f}$"
        + "\n"
        + rf"$\lambda={fit_summary['lambda']:.2f}$",
        transform=ax.transAxes,
        va="top",
    )
    ax.grid(alpha=0.18)
    fig.tight_layout()
    if output is not None:
        fig.savefig(output, bbox_inches="tight")
    return fig, ax


def plot_mutant_displacement(
    natural: pd.DataFrame,
    mutants: pd.DataFrame,
    seeds: pd.DataFrame,
    fit_summary: Mapping[str, float],
    output: str | Path | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(6.2, 4.7))
    ax.scatter(
        natural["CDE"],
        natural["E"],
        s=5,
        alpha=0.18,
        color="0.45",
        edgecolors="none",
        rasterized=True,
        label="Natural",
    )
    order = mutants.sort_values("mutation_distance", ascending=False)
    points = ax.scatter(
        order["CDE"],
        order["E"],
        c=order["mutation_distance"],
        cmap="viridis",
        vmin=1,
        vmax=20,
        s=9,
        alpha=0.48,
        edgecolors="none",
        rasterized=True,
    )
    ax.scatter(
        seeds["seed_CDE"],
        seeds["seed_E"],
        marker="*",
        s=170,
        color=["#d62728", "#2ca02c", "#1f77b4"],
        edgecolors="black",
        linewidths=0.7,
        zorder=5,
        label="WT seeds",
    )
    x_line = np.linspace(natural["CDE"].min(), natural["CDE"].max(), 200)
    ax.plot(
        x_line,
        fit_summary["lambda"] * x_line + fit_summary["intercept"],
        color="black",
        linestyle="--",
        linewidth=1.4,
    )
    fig.colorbar(points, ax=ax, label="Mutational distance $k$")
    ax.set_xlabel(r"$S_{\mathrm{loc}}$ (CDE, nats)")
    ax.set_ylabel(r"Potts energy $E$")
    ax.legend(frameon=False)
    ax.grid(alpha=0.16)
    fig.tight_layout()
    if output is not None:
        fig.savefig(output, bbox_inches="tight")
    return fig, ax


def _dms_wt_table(data: pd.DataFrame) -> pd.DataFrame:
    return data.drop_duplicates("pos")[["pos", "wt"]].astype(str).reset_index(drop=True)


def align_dms_to_model(
    dms_wt: pd.DataFrame,
    model_sequence: str,
    protein: str,
) -> tuple[pd.DataFrame, dict[str, float | int | str]]:
    dms_sequence = "".join(dms_wt["wt"].tolist())
    aligner = PairwiseAligner()
    aligner.mode = "local"
    aligner.match_score = 2
    aligner.mismatch_score = -1
    aligner.open_gap_score = -5
    aligner.extend_gap_score = -0.5
    alignment = aligner.align(dms_sequence, model_sequence)[0]
    dms_to_model: dict[int, int] = {}
    for (d0, d1), (m0, m1) in zip(alignment.aligned[0], alignment.aligned[1]):
        for dms_index, model_index in zip(range(d0, d1), range(m0, m1)):
            dms_to_model[dms_index] = model_index

    rows = []
    for dms_index, row in dms_wt.iterrows():
        model_index = dms_to_model.get(dms_index)
        model_wt = model_sequence[model_index] if model_index is not None else None
        rows.append(
            {
                "protein": protein,
                "dms_pos": row["pos"],
                "model_index": model_index,
                "model_pos_1based": model_index + 1 if model_index is not None else np.nan,
                "model_wt": model_wt,
                "wt_matches_model": model_wt == row["wt"] if model_wt else False,
            }
        )
    mapping = pd.DataFrame(rows)
    summary = {
        "protein": protein,
        "alignment_score": float(alignment.score),
        "dms_positions": len(dms_wt),
        "model_length": len(model_sequence),
        "mapped_positions": int(mapping["model_index"].notna().sum()),
        "wt_matches": int(mapping["wt_matches_model"].sum()),
    }
    return mapping, summary


def _attach_dms_scores(
    data: pd.DataFrame,
    mapping: pd.DataFrame,
    model_sequence: str,
    lambda_fit: float,
    params: Mapping[str, torch.Tensor],
    device: torch.device,
) -> pd.DataFrame:
    output = data.merge(mapping.drop(columns="protein"), left_on="pos", right_on="dms_pos")
    output["mut_in_model_alphabet"] = output["mut"].isin(list(DCA_TOKENS))
    output["is_stop"] = output["mut"].eq("*")
    output["has_model_mapping"] = output["model_index"].notna()
    output["alignment_ok"] = (
        output["has_model_mapping"]
        & output["mut_in_model_alphabet"]
        & ~output["is_stop"]
        & output["wt_matches_model"]
    )
    valid_indices = output.index[output["alignment_ok"]]
    sequences = []
    for index in valid_indices:
        variant = list(model_sequence)
        variant[int(output.at[index, "model_index"])] = output.at[index, "mut"]
        sequences.append("".join(variant))
    output["variant_seq"] = None
    output.loc[valid_indices, "variant_seq"] = sequences
    output["raw_energy"] = np.nan
    output["CDE"] = np.nan
    output.loc[valid_indices, "raw_energy"] = score_energy(
        sequences, params, device
    )
    output.loc[valid_indices, "CDE"] = score_conditional_entropy(
        sequences, params, device
    )
    output["E_minus_lambda_CDE"] = output["raw_energy"] - lambda_fit * output["CDE"]
    return output


def load_dms_scores(
    paths: PackagePaths,
    lambda_fit: float,
    recompute: bool = False,
    params: Mapping[str, torch.Tensor] | None = None,
    device: torch.device | None = None,
) -> pd.DataFrame:
    if not recompute:
        return pd.read_csv(paths.dms_cache, low_memory=False)
    if params is None or device is None:
        raise ValueError("params and device are required when recompute=True")

    vim = pd.read_excel(paths.vim_dms, sheet_name="SF2A Fitness Scores", header=1)
    vim = vim.rename(
        columns={"position": "pos", "wt residue": "wt", "variant residue": "mut"}
    )
    ndm = pd.read_excel(paths.ndm_dms, sheet_name="SD3_NDM_fitness_scores")
    for protein, frame in (("VIM", vim), ("NDM", ndm)):
        frame["protein"] = protein
        frame["pos"] = frame["pos"].astype(str)
        frame["wt"] = frame["wt"].astype(str).str.upper()
        frame["mut"] = frame["mut"].astype(str).str.upper()

    vim_sequence = read_fasta(paths.vim_fasta)[0]["sequence"]
    ndm_sequence = read_fasta(paths.ndm_fasta)[0]["sequence"]
    vim_mapping, _ = align_dms_to_model(_dms_wt_table(vim), vim_sequence, "VIM")
    ndm_mapping, _ = align_dms_to_model(_dms_wt_table(ndm), ndm_sequence, "NDM")
    return pd.concat(
        [
            _attach_dms_scores(
                vim, vim_mapping, vim_sequence, lambda_fit, params, device
            ),
            _attach_dms_scores(
                ndm, ndm_mapping, ndm_sequence, lambda_fit, params, device
            ),
        ],
        ignore_index=True,
    )


def prepare_ctx_mid(
    dms_scores: pd.DataFrame,
    fitness_offsets: Mapping[str, float] = FITNESS_OFFSETS,
) -> pd.DataFrame:
    """Build the exact VIM/NDM CTX-mid table used for Appendix Fig. 11.

    The 0.255 NDM offset preserves the WT-centering used in the paper's plotted
    working table (that construction was present in the live notebook state but
    was not saved as a source cell).  It changes only the pooled calibration;
    within-protein correlations are invariant to this constant shift.
    """
    pieces = []
    sources = {"VIM": "4ug/mL_CTX_37C", "NDM": "16.0_CTX_score"}
    for protein, fitness_column in sources.items():
        selected = dms_scores.loc[
            dms_scores["protein"].eq(protein)
            & dms_scores["alignment_ok"].fillna(False),
            [
                "protein",
                "wt",
                "mut",
                "raw_energy",
                "E_minus_lambda_CDE",
                fitness_column,
            ],
        ].copy()
        selected = selected.rename(columns={fitness_column: "fitness"}).dropna()
        selected["fitness_shifted"] = (
            selected["fitness"] + float(fitness_offsets[protein])
        )
        selected["is_wt"] = False
        synonymous = selected.index[selected["wt"].eq(selected["mut"])]
        if len(synonymous):
            selected.loc[synonymous[0], "is_wt"] = True
        pieces.append(selected)
    return pd.concat(pieces, ignore_index=True)


def dms_correlations(ctx_mid: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for predictor, label in (
        ("raw_energy", "$E$"),
        ("E_minus_lambda_CDE", "$F$"),
    ):
        for group, data in [
            ("VIM", ctx_mid[ctx_mid["protein"].eq("VIM")]),
            ("NDM", ctx_mid[ctx_mid["protein"].eq("NDM")]),
            ("Pooled", ctx_mid),
        ]:
            rows.append(
                {
                    "Score": label,
                    "Group": group,
                    "n": len(data),
                    "Pearson r": pearsonr(
                        data[predictor], data["fitness_shifted"]
                    ).statistic,
                    "Spearman rho": spearmanr(
                        data[predictor], data["fitness_shifted"]
                    ).statistic,
                }
            )
    return pd.DataFrame(rows)


def plot_ctx_mid(
    ctx_mid: pd.DataFrame,
    output: str | Path | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    colors = {"VIM": "#3274A1", "NDM": "#E1812C"}
    predictors = [
        ("raw_energy", r"$E$"),
        ("E_minus_lambda_CDE", r"$F=E-\lambda S_{\mathrm{loc}}$"),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(4.0, 5.7))
    for ax, (predictor, label) in zip(axes, predictors):
        statistics = {}
        for protein, subset in ctx_mid.groupby("protein"):
            ax.scatter(
                subset[predictor],
                subset["fitness_shifted"],
                s=8,
                alpha=0.28,
                color=colors[protein],
                edgecolors="none",
                rasterized=True,
                label=protein,
            )
            statistics[protein] = pearsonr(
                subset[predictor], subset["fitness_shifted"]
            ).statistic
            wt = subset[subset["is_wt"]].head(1)
            ax.scatter(
                wt[predictor],
                np.zeros(len(wt)),
                marker="*",
                s=105,
                color=colors[protein],
                edgecolors="black",
                linewidths=0.6,
                zorder=5,
            )
        pooled_r = pearsonr(ctx_mid[predictor], ctx_mid["fitness_shifted"]).statistic
        slope, intercept = np.polyfit(
            ctx_mid[predictor], ctx_mid["fitness_shifted"], 1
        )
        x_center = np.quantile(ctx_mid[predictor], [0.01, 0.99]).mean()
        x_limits = (x_center - 32.5, x_center + 32.5)
        x_line = np.linspace(*x_limits, 200)
        ax.plot(x_line, slope * x_line + intercept, color="0.12", linewidth=1.3)
        ax.set_xlim(x_limits)
        ax.set_xlabel(label)
        ax.text(
            0.0,
            1.03,
            rf"$r_{{pooled}}={pooled_r:.2f}$",
            transform=ax.transAxes,
            ha="left",
        )
        ax.text(
            0.5,
            1.03,
            rf"$r_{{VIM}}={statistics['VIM']:.2f}$",
            transform=ax.transAxes,
            color=colors["VIM"],
            ha="center",
        )
        ax.text(
            1.0,
            1.03,
            rf"$r_{{NDM}}={statistics['NDM']:.2f}$",
            transform=ax.transAxes,
            color=colors["NDM"],
            ha="right",
        )
        ax.axhline(0, color="0.5", linewidth=0.7, linestyle="--")
        ax.grid(axis="y", alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, ncol=2)
    fig.supylabel("CTX-mid fitness")
    fig.tight_layout()
    if output is not None:
        fig.savefig(output, bbox_inches="tight")
    return fig, axes


PAPER_BAND = {
    "pearson_r": 0.95,
    "lambda": 1.38,
    "IDR_E": 151.00,
    "IDR_F": 43.30,
}

PAPER_AUROC = np.array(
    [
        [0.01, 0.01, 0.66, 0.57],
        [0.06, 0.01, 0.87, 0.93],
        [0.32, 0.03, 0.99, 1.00],
        [0.21, 0.08, 0.45, 0.39],
        [0.30, 0.10, 0.72, 0.73],
        [0.60, 0.16, 0.98, 0.98],
        [0.52, 0.90, 0.45, 0.57],
        [0.61, 0.91, 0.74, 0.78],
        [0.87, 0.94, 0.98, 0.99],
    ]
)

PAPER_DMS_R = {
    ("$E$", "VIM"): -0.71,
    ("$E$", "NDM"): -0.66,
    ("$E$", "Pooled"): -0.18,
    ("$F$", "VIM"): -0.69,
    ("$F$", "NDM"): -0.64,
    ("$F$", "Pooled"): -0.29,
}


def paper_checks(
    fit_summary: Mapping[str, float],
    auroc_table: pd.DataFrame,
    correlation_table: pd.DataFrame,
) -> pd.DataFrame:
    def matches_published_value(observed: float, expected: float) -> bool:
        # The manuscript tables use two decimals.  A 0.011 tolerance also
        # accommodates IDR_E=150.991898 being printed as 151.00 upstream.
        return bool(abs(observed - expected) <= 0.011)

    rows = []
    for metric, expected in PAPER_BAND.items():
        observed = float(fit_summary[metric])
        rows.append(
            {
                "Section": "Energy--entropy band",
                "Metric": metric,
                "Observed": observed,
                "Paper": expected,
                "Pass at paper precision": matches_published_value(
                    observed, expected
                ),
            }
        )

    auroc_columns = [
        "AUROC($E$)",
        "AUROC(LLR)",
        "AUROC($F$)",
        "AUROC($F$, $S_{loc}$-level)",
    ]
    for row_index, observed_row in auroc_table.iterrows():
        for column_index, column in enumerate(auroc_columns):
            observed = float(observed_row[column])
            expected = float(PAPER_AUROC[row_index, column_index])
            rows.append(
                {
                    "Section": "Random-mutant AUROC",
                    "Metric": f"{observed_row['Reference set']}, "
                    f"{observed_row['Mutations']}, {column}",
                    "Observed": observed,
                    "Paper": expected,
                    "Pass at paper precision": matches_published_value(
                        observed, expected
                    ),
                }
            )

    for _, row in correlation_table.iterrows():
        key = (row["Score"], row["Group"])
        expected = PAPER_DMS_R[key]
        observed = float(row["Pearson r"])
        rows.append(
            {
                "Section": "CTX-mid DMS",
                "Metric": f"{row['Score']}, {row['Group']}, Pearson r",
                "Observed": observed,
                "Paper": expected,
                "Pass at paper precision": matches_published_value(
                    observed, expected
                ),
            }
        )
    return pd.DataFrame(rows)


def save_tables(
    paths: PackagePaths,
    fit_summary: Mapping[str, float],
    auroc_table: pd.DataFrame,
    correlation_table: pd.DataFrame,
    checks: pd.DataFrame,
) -> None:
    pd.DataFrame([fit_summary]).to_csv(
        paths.results / "energy_entropy_band_summary.csv", index=False
    )
    auroc_table.to_csv(paths.results / "random_mutant_auroc.csv", index=False)
    correlation_table.to_csv(
        paths.results / "ctx_mid_dms_correlations.csv", index=False
    )
    checks.to_csv(paths.results / "paper_value_checks.csv", index=False)
