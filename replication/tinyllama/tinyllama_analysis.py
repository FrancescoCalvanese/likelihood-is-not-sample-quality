"""Reusable TinyLlama analysis code for the AAAI free-energy paper.

The notebook is intentionally compact. Generation, continuation-only scoring,
word-swap corruption, cache validation, AUROC evaluation, plotting, and
paper-value checks live here.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import gzip
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PACKAGE_ROOT = Path(__file__).resolve().parent

MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
PROMPTS = (
    "The months of the year are:",
    "The Pythagorean theorem implies that",
    "In a distant future",
)
GROUPS = ("low_S", "medium_S", "high_S")
GROUP_TITLES = {
    "low_S": "Low-entropy prompt responses",
    "medium_S": "Medium-entropy prompt responses",
    "high_S": "High-entropy prompt responses",
}
GROUP_COLORS = {
    "low_S": "#e64b35",
    "medium_S": "#2a9d55",
    "high_S": "#3b6fd8",
}

SCORING_SEMANTICS = "prompt_conditioned_continuation_only"
CORRUPTION_SEMANTICS = "continuation_only_apostrophe_safe_word_swap"

NATURAL_FILENAME = "TinyLlama_sampled_generations_energy_entropy-4.csv"
CORRUPTION_LOG_FILENAME = "TinyLlama_corrupted_all_prompts_log.csv"
CORRUPTED_FILENAME = "TinyLlama_corrupted_all_prompts_unconditioned_scores.csv"
UNIGRAM_FILENAME = "unigram_slimpajama.json.gz"

TOKEN_RE = re.compile(r"[a-z0-9']+")
STOP_WORDS = {
    "the", "a", "an", "and", "or", "but", "if", "then",
    "of", "to", "in", "on", "for", "with", "as", "by",
    "at", "from", "is", "are", "was", "were", "be",
    "been", "being", "that", "this", "these", "those",
    "it", "its", "their", "his", "her", "our", "your",
    "my", "i", "you", "he", "she", "they", "we",
}


@dataclass(frozen=True)
class PackagePaths:
    """Filesystem layout of the self-contained replication package."""

    root: Path = PACKAGE_ROOT
    run_name: str = ""

    def __post_init__(self) -> None:
        if self.run_name and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", self.run_name):
            raise ValueError(
                "run_name must use only letters, numbers, underscores, and hyphens."
            )

    @property
    def cache_dir(self) -> Path:
        base = self.root / "model_and_cached_files"
        if not self.run_name:
            return base
        return base / "custom_runs" / self.run_name

    @property
    def results(self) -> Path:
        base = self.root / "results"
        if not self.run_name:
            return base
        return base / "custom_runs" / self.run_name

    @property
    def natural_cache(self) -> Path:
        return self.cache_dir / NATURAL_FILENAME

    @property
    def corruption_log(self) -> Path:
        return self.cache_dir / CORRUPTION_LOG_FILENAME

    @property
    def corrupted_cache(self) -> Path:
        return self.cache_dir / CORRUPTED_FILENAME

    @property
    def unigram_cache(self) -> Path:
        return self.root / "model_and_cached_files" / UNIGRAM_FILENAME

    @property
    def auroc_table(self) -> Path:
        return self.results / "TinyLlama_AUROC_results.csv"

    @property
    def band_summary(self) -> Path:
        return self.results / "energy_entropy_band_summary.csv"

    @property
    def paper_checks(self) -> Path:
        return self.results / "paper_value_checks.csv"

    @property
    def band_figure(self) -> Path:
        return self.results / "figure_energy_entropy_band.pdf"

    @property
    def corruption_figure(self) -> Path:
        return self.results / "figure_low_prompt_corruption.pdf"

    def cached_inputs(self, include_unigram: bool = False) -> list[Path]:
        inputs = [
            self.natural_cache,
            self.corruption_log,
            self.corrupted_cache,
        ]
        if include_unigram:
            inputs.append(self.unigram_cache)
        return inputs


@dataclass(frozen=True)
class RecomputeConfig:
    """Publication sampling, scoring, and corruption settings."""

    model_id: str = MODEL_ID
    prompts: tuple[str, str, str] = PROMPTS
    n_per_prompt: int = 100
    max_new_tokens: int = 60
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 50
    generation_seed: int = 0
    max_length: int = 256
    batch_size: int = 8
    corruption_seed: int = 123
    n_swap_pairs: int = 1
    unigram_dataset: str = "DKYoon/SlimPajama-6B"
    unigram_target_words: int = 50_000_000
    unigram_min_count: int = 2
    unigram_drop_sets: tuple[str, ...] = ("Github",)

    def __post_init__(self) -> None:
        if len(self.prompts) != len(GROUPS):
            raise ValueError("Exactly three prompts are required.")
        cleaned = tuple(str(prompt).strip() for prompt in self.prompts)
        if any(not prompt for prompt in cleaned):
            raise ValueError("Prompts must be non-empty.")
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("The three prompts must be distinct.")


@dataclass
class TinyLlamaRuntime:
    """Objects required only for the optional full recomputation path."""

    model: Any
    tokenizer: Any
    unigram: Mapping[str, Any]
    torch: Any
    torch_f: Any


def check_package(
    paths: PackagePaths,
    require_unigram: bool = False,
) -> pd.DataFrame:
    """Inventory cached inputs and fail clearly when an input is absent."""

    rows = []
    for path in paths.cached_inputs(include_unigram=require_unigram):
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
    paths.results.mkdir(parents=True, exist_ok=True)
    return inventory


def require_columns(
    frame: pd.DataFrame,
    required: Sequence[str],
    label: str,
) -> None:
    """Fail with a useful error when a cache has an incompatible schema."""

    missing = set(required) - set(frame.columns)
    if missing:
        raise RuntimeError(f"{label} is missing columns: {sorted(missing)}")


def _validate_single_semantics(
    frame: pd.DataFrame,
    column: str,
    expected: str,
    label: str,
) -> None:
    values = set(frame[column].dropna().astype(str))
    if values != {expected}:
        raise RuntimeError(
            f"{label} has incompatible {column}: {sorted(values)}. "
            f"Expected only {expected!r}."
        )


def _numeric(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    frame = frame.copy()
    for column in columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


SCORE_COLUMNS = (
    "n_tokens",
    "n_words",
    "E_sum",
    "S_sum",
    "U_sum",
    "E_per_token",
    "S_per_token",
    "E_per_word",
    "U_per_word",
    "LLR",
    "tokens_per_word",
)


def words(text: str) -> list[str]:
    """Return the word tokens used by the SlimPajama unigram baseline."""

    return TOKEN_RE.findall(str(text).lower())


def unigram_nll(
    text: str,
    unigram_model: Mapping[str, Any],
) -> tuple[float, int]:
    """Return summed unigram negative log likelihood and word count."""

    tokens = words(text)
    log_frequencies = unigram_model["logf"]
    log_oov = float(unigram_model["log_oov"])
    return (
        -sum(float(log_frequencies.get(token, log_oov)) for token in tokens),
        len(tokens),
    )


def _dataset_name(example: Mapping[str, Any]) -> str:
    metadata = example.get("meta")
    if isinstance(metadata, dict):
        return str(metadata.get("redpajama_set_name", ""))
    return str(metadata) if metadata else ""


def _stream_unigram_counts(
    config: RecomputeConfig,
) -> tuple[Counter[str], int]:
    from datasets import load_dataset

    dataset = load_dataset(
        config.unigram_dataset,
        split="train",
        streaming=True,
    )
    counts: Counter[str] = Counter()
    n_words = 0
    next_report = 5_000_000
    started = time.time()

    for example in dataset:
        if any(name in _dataset_name(example) for name in config.unigram_drop_sets):
            continue
        tokens = words(example["text"])
        counts.update(tokens)
        n_words += len(tokens)

        if n_words >= next_report:
            print(
                f"{n_words / 1e6:6.0f}M words | "
                f"{len(counts) / 1e3:7.0f}k types | "
                f"{time.time() - started:5.0f}s"
            )
            next_report += 5_000_000
        if n_words >= config.unigram_target_words:
            break

    return counts, n_words


def _build_unigram(
    counts: Mapping[str, int],
    min_count: int,
) -> dict[str, Any]:
    retained = {
        token: count
        for token, count in counts.items()
        if count >= min_count
    }
    n_words = sum(retained.values())
    vocabulary_size = len(retained)
    denominator = n_words + vocabulary_size + 1
    return {
        "N": n_words,
        "V": vocabulary_size,
        "min_count": min_count,
        "logf": {
            token: math.log((count + 1) / denominator)
            for token, count in retained.items()
        },
        "log_oov": math.log(1.0 / denominator),
    }


def load_or_build_unigram(
    paths: PackagePaths,
    config: RecomputeConfig,
    force_refit: bool = False,
) -> Mapping[str, Any]:
    """Load the supplied unigram model or rebuild it from SlimPajama."""

    if paths.unigram_cache.is_file() and not force_refit:
        with gzip.open(paths.unigram_cache, "rt", encoding="utf-8") as stream:
            model = json.load(stream)
        print(f"Loaded unigram model: {paths.unigram_cache}")
    else:
        counts, raw_count = _stream_unigram_counts(config)
        model = _build_unigram(counts, config.unigram_min_count)
        paths.cache_dir.mkdir(parents=True, exist_ok=True)
        with gzip.open(paths.unigram_cache, "wt", encoding="utf-8") as stream:
            json.dump(model, stream)
        print(
            f"Built unigram from {raw_count:,} words; "
            f"retained {model['V']:,} types."
        )

    first = "in a distant future the colony had forgotten earth"
    second = "in a earth future the colony had forgotten distant"
    assert abs(unigram_nll(first, model)[0] - unigram_nll(second, model)[0]) < 1e-9
    return model


def prepare_recompute_runtime(
    paths: PackagePaths,
    config: RecomputeConfig = RecomputeConfig(),
    force_refit_unigram: bool = False,
) -> TinyLlamaRuntime:
    """Load TinyLlama on CUDA when possible, otherwise fall back to CPU."""

    try:
        import torch
        import torch.nn.functional as torch_f
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "Full recomputation requires torch, transformers, datasets, "
            "accelerate, and sentencepiece. Install requirements.txt."
        ) from exc

    unigram = load_or_build_unigram(
        paths,
        config,
        force_refit=force_refit_unigram,
    )
    tokenizer = AutoTokenizer.from_pretrained(config.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("PyTorch version:", torch.__version__)
    print("PyTorch CUDA build:", torch.version.cuda)
    print("CUDA available:", torch.cuda.is_available())

    model = None
    selected_device = "cpu"

    if torch.cuda.is_available():
        selected_device = "cuda:0"
        print("CUDA device count:", torch.cuda.device_count())
        print("Trying CUDA GPU:", torch.cuda.get_device_name(0))
        try:
            # An explicit device map prevents Accelerate from silently placing
            # model layers on CPU when the complete model fits on the GPU.
            model = AutoModelForCausalLM.from_pretrained(
                config.model_id,
                torch_dtype=torch.float16,
                device_map={"": 0},
                low_cpu_mem_usage=True,
            )
            first_parameter_device = str(next(model.parameters()).device)
            if not first_parameter_device.startswith("cuda"):
                raise RuntimeError(
                    "CUDA was requested, but the model was placed on "
                    f"{first_parameter_device}."
                )
            print("TinyLlama loaded explicitly on", first_parameter_device)
        except (RuntimeError, ValueError) as exc:
            print("CUDA model load failed:", repr(exc))
            print("Falling back to CPU.")
            if model is not None:
                del model
            torch.cuda.empty_cache()
            model = None
            selected_device = "cpu"
    else:
        print(
            "CUDA is not available in this kernel. "
            "TinyLlama will be loaded on CPU."
        )

    if model is None:
        model = AutoModelForCausalLM.from_pretrained(
            config.model_id,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
        )
        model.to("cpu")

    model.eval()
    print(f"Loaded {config.model_id} on {selected_device}.")

    return TinyLlamaRuntime(
        model=model,
        tokenizer=tokenizer,
        unigram=unigram,
        torch=torch,
        torch_f=torch_f,
    )


def score_continuations(
    prompts: Sequence[str],
    completions: Sequence[str],
    runtime: TinyLlamaRuntime,
    config: RecomputeConfig = RecomputeConfig(),
) -> pd.DataFrame:
    """Score continuation tokens while retaining each prompt as context.

    E and S are summed and averaged only over continuation tokens. The prompt is
    visible to TinyLlama but its own tokens are excluded by ``target_mask``.
    The word-level unigram term is evaluated on the continuation only.
    """

    if len(prompts) != len(completions):
        raise ValueError("prompts and completions must have equal length.")

    torch = runtime.torch
    tokenizer = runtime.tokenizer
    model = runtime.model
    model_device = next(model.parameters()).device
    pad_token_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    if pad_token_id is None:
        pad_token_id = tokenizer.bos_token_id
    if pad_token_id is None:
        raise RuntimeError("Tokenizer has no pad, EOS, or BOS token ID.")

    rows: list[dict[str, float | int]] = []
    for start in range(0, len(completions), config.batch_size):
        end = min(start + config.batch_size, len(completions))
        batch_prompts = [str(value) for value in prompts[start:end]]
        batch_completions = [str(value) for value in completions[start:end]]
        sequence_ids: list[list[int]] = []
        score_masks: list[list[bool]] = []

        for prompt, completion in zip(batch_prompts, batch_completions):
            prompt_ids = tokenizer(
                prompt,
                add_special_tokens=True,
                truncation=False,
            )["input_ids"]
            continuation_ids = tokenizer(
                completion,
                add_special_tokens=False,
                truncation=False,
            )["input_ids"]
            full_ids = (prompt_ids + continuation_ids)[: config.max_length]
            n_prompt = min(len(prompt_ids), len(full_ids))
            sequence_ids.append(full_ids)
            score_masks.append(
                [False] * n_prompt + [True] * (len(full_ids) - n_prompt)
            )

        maximum_length = max(map(len, sequence_ids))
        n_sequences = len(sequence_ids)
        input_ids = torch.full(
            (n_sequences, maximum_length),
            pad_token_id,
            dtype=torch.long,
        )
        attention_mask = torch.zeros(
            (n_sequences, maximum_length),
            dtype=torch.long,
        )
        score_mask = torch.zeros(
            (n_sequences, maximum_length),
            dtype=torch.bool,
        )

        for index, (ids, mask) in enumerate(zip(sequence_ids, score_masks)):
            length = len(ids)
            input_ids[index, :length] = torch.tensor(ids, dtype=torch.long)
            attention_mask[index, :length] = 1
            score_mask[index, :length] = torch.tensor(mask, dtype=torch.bool)

        input_ids = input_ids.to(model_device)
        attention_mask = attention_mask.to(model_device)
        score_mask = score_mask.to(model_device)

        with torch.no_grad():
            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            ).logits[:, :-1].float()

        targets = input_ids[:, 1:]
        target_mask = score_mask[:, 1:] & attention_mask[:, 1:].bool()
        log_probability = runtime.torch_f.log_softmax(logits, dim=-1)
        probability = log_probability.exp()
        token_energy = -log_probability.gather(
            -1,
            targets.unsqueeze(-1),
        ).squeeze(-1)
        token_entropy = -(probability * log_probability).sum(-1)
        token_energy = token_energy.masked_fill(~target_mask, 0.0)
        token_entropy = token_entropy.masked_fill(~target_mask, 0.0)
        n_scored = target_mask.sum(dim=1)
        energy_sum = token_energy.sum(dim=1)
        entropy_sum = token_entropy.sum(dim=1)

        for index, completion in enumerate(batch_completions):
            n_tokens = int(n_scored[index].item())
            e_sum = float(energy_sum[index].item())
            s_sum = float(entropy_sum[index].item())
            u_sum, n_words = unigram_nll(completion, runtime.unigram)
            e_token = e_sum / n_tokens if n_tokens else np.nan
            s_token = s_sum / n_tokens if n_tokens else np.nan
            e_word = e_sum / n_words if n_words and n_tokens else np.nan
            u_word = u_sum / n_words if n_words and n_tokens else np.nan
            rows.append(
                {
                    "n_tokens": n_tokens,
                    "n_words": n_words,
                    "E_sum": e_sum,
                    "S_sum": s_sum,
                    "U_sum": u_sum,
                    "E_per_token": e_token,
                    "S_per_token": s_token,
                    "E_per_word": e_word,
                    "U_per_word": u_word,
                    "LLR": e_word - u_word,
                    "tokens_per_word": (
                        n_tokens / n_words if n_words else np.nan
                    ),
                }
            )

    return pd.DataFrame(rows)


def _assign_prompt_groups(
    frame: pd.DataFrame,
    prompts: Sequence[str] | None = None,
) -> pd.DataFrame:
    frame = frame.copy()
    frame["prompt"] = frame["prompt"].fillna("").astype(str)

    if "prompt_group" in frame.columns:
        groups = set(frame["prompt_group"].dropna().astype(str))
        per_prompt = frame.groupby("prompt")["prompt_group"].nunique()
        if groups == set(GROUPS) and (per_prompt == 1).all():
            frame["prompt_group"] = frame["prompt_group"].astype(str)
            return frame

    if prompts is None:
        prompt_means = (
            frame.groupby("prompt", sort=False)["S_per_token"].mean().sort_values()
        )
        if len(prompt_means) != len(GROUPS):
            raise RuntimeError(
                f"Expected exactly three prompts, found {len(prompt_means)}."
            )
        prompts = tuple(prompt_means.index)

    prompt_to_group = dict(zip(prompts, GROUPS))
    frame["prompt_group"] = frame["prompt"].map(prompt_to_group)
    unknown = sorted(frame.loc[frame["prompt_group"].isna(), "prompt"].unique())
    if unknown:
        raise RuntimeError(f"Unexpected prompts in cache: {unknown}")
    return frame


def _clean_natural(
    frame: pd.DataFrame,
    label: str,
    prompts: Sequence[str] | None = None,
) -> pd.DataFrame:
    required = [
        "sequence_id",
        "prompt",
        "completion",
        "scoring_semantics",
        *SCORE_COLUMNS,
    ]
    require_columns(frame, required, label)
    _validate_single_semantics(
        frame,
        "scoring_semantics",
        SCORING_SEMANTICS,
        label,
    )
    frame = _numeric(frame, SCORE_COLUMNS)
    frame["completion"] = frame["completion"].fillna("").astype(str)
    frame = frame.loc[
        np.isfinite(frame["E_per_token"])
        & np.isfinite(frame["S_per_token"])
        & np.isfinite(frame["LLR"])
    ].copy()
    return _assign_prompt_groups(frame, prompts=prompts)


def generate_natural_scores(
    runtime: TinyLlamaRuntime,
    config: RecomputeConfig = RecomputeConfig(),
) -> pd.DataFrame:
    """Generate 100 continuations per prompt and score continuation tokens."""

    torch = runtime.torch
    model = runtime.model
    tokenizer = runtime.tokenizer
    torch.manual_seed(config.generation_seed)
    rows: list[dict[str, Any]] = []

    for prompt_index, prompt in enumerate(config.prompts):
        encoded = tokenizer(prompt, return_tensors="pt").to(model.device)
        n_prompt_tokens = encoded["input_ids"].shape[1]
        with torch.no_grad():
            generated_ids = model.generate(
                **encoded,
                do_sample=True,
                temperature=config.temperature,
                top_p=config.top_p,
                top_k=config.top_k,
                max_new_tokens=config.max_new_tokens,
                num_return_sequences=config.n_per_prompt,
                pad_token_id=tokenizer.eos_token_id,
            )
        continuation_ids = generated_ids[:, n_prompt_tokens:]
        completions = tokenizer.batch_decode(
            continuation_ids,
            skip_special_tokens=True,
        )
        for generation_index, completion in enumerate(completions):
            rows.append(
                {
                    "sequence_id": len(rows),
                    "prompt_index": prompt_index,
                    "generation_index_within_prompt": generation_index,
                    "prompt": prompt,
                    "completion": completion,
                    "text": prompt + completion,
                }
            )

    generations = pd.DataFrame(rows)
    scores = score_continuations(
        generations["prompt"].tolist(),
        generations["completion"].tolist(),
        runtime,
        config,
    )
    natural = pd.concat([generations, scores], axis=1)
    natural["scoring_semantics"] = SCORING_SEMANTICS
    natural["energy_per_token"] = natural["E_per_token"]
    natural["cde_per_token"] = natural["S_per_token"]
    natural["mean_emission_neglogP"] = natural["E_per_token"]
    natural["mean_token_emission_entropy"] = natural["S_per_token"]
    natural["energy_sum"] = natural["E_sum"]
    natural["cde_sum"] = natural["S_sum"]
    return _clean_natural(
        natural,
        "recomputed natural scores",
        prompts=config.prompts,
    )


def load_natural_scores(
    paths: PackagePaths,
    recompute: bool = False,
    runtime: TinyLlamaRuntime | None = None,
    config: RecomputeConfig = RecomputeConfig(),
) -> pd.DataFrame:
    """Load supplied natural scores or regenerate all continuations."""

    if recompute:
        if runtime is None:
            raise ValueError("runtime is required when recompute=True")
        return generate_natural_scores(runtime, config)
    return _clean_natural(
        pd.read_csv(paths.natural_cache),
        str(paths.natural_cache),
    )


def fit_energy_entropy(
    natural: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Fit E = lambda S + C on pooled uncorrupted continuations."""

    clean = natural.dropna(subset=["E_per_token", "S_per_token"]).copy()
    slope, intercept = np.polyfit(
        clean["S_per_token"].to_numpy(dtype=float),
        clean["E_per_token"].to_numpy(dtype=float),
        deg=1,
    )
    correlation = np.corrcoef(
        clean["S_per_token"],
        clean["E_per_token"],
    )[0, 1]
    clean["F"] = clean["E_per_token"] - slope * clean["S_per_token"]
    summary = {
        "n": int(len(clean)),
        "pearson_r": float(correlation),
        "lambda": float(slope),
        "intercept": float(intercept),
        "r_squared": float(correlation**2),
        "IDR_E": float(
            clean["E_per_token"].quantile(0.9)
            - clean["E_per_token"].quantile(0.1)
        ),
        "IDR_F": float(clean["F"].quantile(0.9) - clean["F"].quantile(0.1)),
    }
    clean["lambda_text"] = slope
    clean["intercept_text"] = intercept
    return clean, summary


def save_natural_scores(
    natural: pd.DataFrame,
    paths: PackagePaths,
) -> None:
    paths.cache_dir.mkdir(parents=True, exist_ok=True)
    natural.to_csv(paths.natural_cache, index=False)


def _swap_eligible_positions(pieces: Sequence[str]) -> list[int]:
    eligible = []
    for index, piece in enumerate(pieces):
        if not re.fullmatch(r"\w+", piece):
            continue
        previous = pieces[index - 1] if index > 0 else ""
        following = pieces[index + 1] if index + 1 < len(pieces) else ""
        if "'" in previous or "'" in following or "'" in piece:
            continue
        eligible.append(index)
    return eligible


def corrupt_by_word_swaps(
    completion: str,
    rng: np.random.Generator,
    n_swaps: int = 1,
) -> tuple[str, int, list[str]]:
    """Swap words in a continuation while preserving the unigram multiset."""

    pieces = re.findall(r"\w+|[^\w\s]+|\s+", str(completion))
    eligible = _swap_eligible_positions(pieces)
    candidates = [
        index
        for index in eligible
        if len(pieces[index]) > 3
        and pieces[index].lower() not in STOP_WORDS
    ]
    if len(candidates) < 2:
        candidates = eligible
    if len(candidates) < 2:
        return str(completion), 0, []

    pairs = []
    for _ in range(n_swaps):
        first, second = rng.choice(candidates, size=2, replace=False)
        pairs.append(f"{pieces[first]} <-> {pieces[second]}")
        pieces[first], pieces[second] = pieces[second], pieces[first]
    return "".join(pieces), n_swaps, pairs


def generate_corrupted_scores(
    natural: pd.DataFrame,
    runtime: TinyLlamaRuntime,
    config: RecomputeConfig = RecomputeConfig(),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create one two-word swap per continuation and score it."""

    rng = np.random.default_rng(config.corruption_seed)
    rows = []
    for row in natural.itertuples(index=False):
        corrupted_text, performed, pairs = corrupt_by_word_swaps(
            row.completion,
            rng,
            config.n_swap_pairs,
        )
        rows.append(
            {
                "sequence_id": row.sequence_id,
                "source_index": row.sequence_id,
                "prompt": row.prompt,
                "prompt_group": row.prompt_group,
                "completion_original": row.completion,
                "completion_corrupted": corrupted_text,
                "completion": corrupted_text,
                "word_swaps_requested": config.n_swap_pairs,
                "word_swaps_performed": performed,
                "swapped_word_pairs": " | ".join(pairs),
                "corruption_type": "word_swap",
                "corruption_semantics": CORRUPTION_SEMANTICS,
            }
        )
    corruption_log = pd.DataFrame(rows)
    score_frame = score_continuations(
        corruption_log["prompt"].tolist(),
        corruption_log["completion_corrupted"].tolist(),
        runtime,
        config,
    )
    corrupted = pd.concat([corruption_log, score_frame], axis=1)
    corrupted["scoring_semantics"] = SCORING_SEMANTICS
    return corruption_log, corrupted


def _clean_corruption_log(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    required = [
        "sequence_id",
        "prompt",
        "prompt_group",
        "completion_original",
        "completion_corrupted",
        "corruption_semantics",
    ]
    require_columns(frame, required, label)
    _validate_single_semantics(
        frame,
        "corruption_semantics",
        CORRUPTION_SEMANTICS,
        label,
    )
    return frame.copy()


def _clean_corrupted(
    frame: pd.DataFrame,
    label: str,
    slope: float,
) -> pd.DataFrame:
    required = [
        "sequence_id",
        "prompt",
        "prompt_group",
        "completion_corrupted",
        "scoring_semantics",
        "corruption_semantics",
        *SCORE_COLUMNS,
    ]
    require_columns(frame, required, label)
    _validate_single_semantics(
        frame,
        "scoring_semantics",
        SCORING_SEMANTICS,
        label,
    )
    _validate_single_semantics(
        frame,
        "corruption_semantics",
        CORRUPTION_SEMANTICS,
        label,
    )
    frame = _numeric(frame, SCORE_COLUMNS)
    frame["completion"] = frame["completion_corrupted"].fillna("").astype(str)
    frame["F"] = frame["E_per_token"] - slope * frame["S_per_token"]
    frame["lambda_text"] = slope
    return frame.loc[
        np.isfinite(frame["E_per_token"])
        & np.isfinite(frame["S_per_token"])
        & np.isfinite(frame["F"])
        & np.isfinite(frame["LLR"])
    ].copy()


def _validate_log_matches_scores(
    corruption_log: pd.DataFrame,
    corrupted: pd.DataFrame,
) -> None:
    for key in ("sequence_id", "prompt", "prompt_group", "completion_corrupted"):
        left = corrupted[key].fillna("").astype(str).reset_index(drop=True)
        right = corruption_log[key].fillna("").astype(str).reset_index(drop=True)
        if len(left) != len(right) or not left.equals(right):
            raise RuntimeError(
                f"Corruption log and score cache do not match on {key!r}."
            )


def _unigram_invariance(
    natural: pd.DataFrame,
    corrupted: pd.DataFrame,
) -> dict[str, float]:
    comparison = natural[["sequence_id", "U_sum", "n_words"]].merge(
        corrupted[["sequence_id", "U_sum", "n_words"]],
        on="sequence_id",
        suffixes=("_natural", "_corrupted"),
    )
    delta_u = (
        comparison["U_sum_natural"] - comparison["U_sum_corrupted"]
    ).abs()
    delta_words = (
        comparison["n_words_natural"] - comparison["n_words_corrupted"]
    ).abs()
    summary = {
        "max_abs_delta_U_sum": float(delta_u.max()),
        "max_abs_delta_n_words": float(delta_words.max()),
    }
    if summary["max_abs_delta_U_sum"] > 1e-6:
        raise AssertionError("Word swap changed the unigram score.")
    if summary["max_abs_delta_n_words"] > 0:
        raise AssertionError("Word swap changed the unigram word count.")
    return summary


def load_corrupted_scores(
    paths: PackagePaths,
    natural: pd.DataFrame,
    slope: float,
    recompute: bool = False,
    runtime: TinyLlamaRuntime | None = None,
    config: RecomputeConfig = RecomputeConfig(),
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Load or regenerate corruption logs and corrupted-text scores."""

    if recompute:
        if runtime is None:
            raise ValueError("runtime is required when recompute=True")
        corruption_log, corrupted = generate_corrupted_scores(
            natural,
            runtime,
            config,
        )
    else:
        corruption_log = pd.read_csv(paths.corruption_log)
        corrupted = pd.read_csv(paths.corrupted_cache)

    corruption_log = _clean_corruption_log(
        corruption_log,
        str(paths.corruption_log),
    )
    corrupted = _clean_corrupted(
        corrupted,
        str(paths.corrupted_cache),
        slope,
    )
    _validate_log_matches_scores(corruption_log, corrupted)
    invariance = _unigram_invariance(natural, corrupted)

    if recompute:
        corruption_log.to_csv(paths.corruption_log, index=False)
        corrupted.to_csv(paths.corrupted_cache, index=False)
    return corruption_log, corrupted, invariance


def auroc(
    natural_scores: Sequence[float],
    corrupted_scores: Sequence[float],
) -> float:
    """Mann-Whitney AUROC with larger scores interpreted as corrupted."""

    natural_values = np.asarray(natural_scores, dtype=float)
    corrupted_values = np.asarray(corrupted_scores, dtype=float)
    natural_values = natural_values[np.isfinite(natural_values)]
    corrupted_values = corrupted_values[np.isfinite(corrupted_values)]
    n_natural = len(natural_values)
    n_corrupted = len(corrupted_values)
    if not n_natural or not n_corrupted:
        return np.nan
    ranks = pd.Series(
        np.concatenate([natural_values, corrupted_values])
    ).rank(method="average").to_numpy()
    u_statistic = (
        ranks[n_natural:].sum()
        - n_corrupted * (n_corrupted + 1) / 2
    )
    return float(u_statistic / (n_natural * n_corrupted))


def evaluate_corruptions(
    natural: pd.DataFrame,
    corrupted: pd.DataFrame,
    slope: float,
) -> pd.DataFrame:
    """Evaluate pooled and same-prompt corruption detection."""

    rows = []
    scores = (
        ("E", "E_per_token"),
        ("LLR", "LLR"),
        ("F", "F"),
    )
    for group in GROUPS:
        corrupt_group = corrupted.loc[corrupted["prompt_group"].eq(group)]
        natural_group = natural.loc[natural["prompt_group"].eq(group)]
        row: dict[str, Any] = {
            "Dataset": "Text",
            "Prompt group": group,
            "Reference set": GROUP_TITLES[group],
            "Corruption": "Two-word swap",
            "n_natural_pooled": len(natural),
            "n_natural_same_class": len(natural_group),
            "n_corrupted": len(corrupt_group),
            "lambda_text": slope,
        }
        for score_name, column in scores:
            row[f"AUROC_{score_name}_pooled"] = auroc(
                natural[column],
                corrupt_group[column],
            )
            row[f"AUROC_{score_name}_same_class"] = auroc(
                natural_group[column],
                corrupt_group[column],
            )
        rows.append(row)
    return pd.DataFrame(rows)


def publication_auroc_table(results: pd.DataFrame) -> pd.DataFrame:
    """Return the Table 2 columns in their publication order."""

    return pd.DataFrame(
        {
            "Reference set": results["Reference set"],
            "AUROC($E$)": results["AUROC_E_pooled"],
            "AUROC(LLR)": results["AUROC_LLR_pooled"],
            "AUROC($F$)": results["AUROC_F_pooled"],
            "AUROC($F$, $S_{loc}$-level)": results[
                "AUROC_F_same_class"
            ],
        }
    )


def plot_energy_entropy_band(
    natural: pd.DataFrame,
    fit_summary: Mapping[str, float],
    output_path: str | Path,
) -> None:
    """Plot the pooled continuation-only energy-entropy band."""

    slope = float(fit_summary["lambda"])
    intercept = float(fit_summary["intercept"])
    entropy = natural["S_per_token"].to_numpy(dtype=float)
    energy = natural["E_per_token"].to_numpy(dtype=float)
    residual = energy - (slope * entropy + intercept)
    residual_low, residual_high = np.quantile(residual, [0.1, 0.9])
    x_line = np.linspace(
        np.percentile(entropy, 0.5),
        np.percentile(entropy, 99.5),
        300,
    )

    figure, axis = plt.subplots(figsize=(7.2, 4.7), dpi=200)
    axis.fill_between(
        x_line,
        slope * x_line + intercept + residual_low,
        slope * x_line + intercept + residual_high,
        color="0.5",
        alpha=0.14,
        linewidth=0,
        label="10-90% residual band",
    )
    for group in GROUPS:
        subset = natural.loc[natural["prompt_group"].eq(group)]
        label = group.replace("_", " ")[:-1] + r"$S$ prompt"
        axis.scatter(
            subset["S_per_token"],
            subset["E_per_token"],
            s=23,
            alpha=0.82,
            color=GROUP_COLORS[group],
            edgecolor="white",
            linewidth=0.25,
            label=label,
            rasterized=True,
        )
    axis.plot(
        x_line,
        slope * x_line + intercept,
        color="0.15",
        linewidth=1.3,
        linestyle=(0, (4, 2)),
        label=r"Fit: $E=\lambda S_{\mathrm{loc}}+C$",
    )
    axis.set_xlabel(r"$S_{\mathrm{loc}}$ = mean token-emission entropy")
    axis.set_ylabel(r"$E$ = mean continuation surprisal")
    axis.grid(alpha=0.2)
    axis.legend(frameon=False, fontsize=9, loc="upper left")
    figure.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight")


def _density_histogram(
    axis: Any,
    natural_values: np.ndarray,
    corrupted_values: np.ndarray,
    xlabel: str,
) -> None:
    values = np.concatenate([natural_values, corrupted_values])
    low, high = np.percentile(values, [0.5, 99.5])
    bins = np.linspace(low, high, 26)
    axis.hist(
        natural_values,
        bins=bins,
        density=True,
        color="0.45",
        alpha=0.48,
        label="All generations",
    )
    axis.hist(
        corrupted_values,
        bins=bins,
        density=True,
        color=GROUP_COLORS["low_S"],
        alpha=0.48,
        label=r"Corrupted low-$S$",
    )
    axis.axvline(
        np.mean(natural_values),
        color="0.3",
        linewidth=1.2,
        linestyle="--",
    )
    axis.axvline(
        np.mean(corrupted_values),
        color=GROUP_COLORS["low_S"],
        linewidth=1.2,
        linestyle="--",
    )
    axis.set_xlabel(xlabel)
    axis.set_ylabel("Density")
    axis.grid(alpha=0.18)


def plot_low_prompt_corruption(
    natural: pd.DataFrame,
    corrupted: pd.DataFrame,
    output_path: str | Path,
) -> None:
    """Reproduce the paper's E and F distributions for low-S swaps."""

    low_corrupted = corrupted.loc[corrupted["prompt_group"].eq("low_S")]
    figure, axes = plt.subplots(1, 2, figsize=(8.5, 3.4), dpi=200)
    _density_histogram(
        axes[0],
        natural["E_per_token"].to_numpy(dtype=float),
        low_corrupted["E_per_token"].to_numpy(dtype=float),
        r"$E$ = mean continuation surprisal",
    )
    _density_histogram(
        axes[1],
        natural["F"].to_numpy(dtype=float),
        low_corrupted["F"].to_numpy(dtype=float),
        r"$F=E-\lambda S_{\mathrm{loc}}$",
    )
    axes[0].legend(frameon=False, fontsize=9)
    figure.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight")


def paper_checks(
    fit_summary: Mapping[str, float],
    results: pd.DataFrame,
) -> pd.DataFrame:
    """Compare cached-mode results with continuation-only paper targets."""

    expected_band = {
        "pearson_r": 0.97,
        "lambda": 0.82,
        "IDR_E": 1.38,
        "IDR_F": 0.30,
    }
    rows = []
    for metric, expected in expected_band.items():
        rows.append(
            {
                "Section": "Energy-entropy band",
                "Metric": metric,
                "Expected": expected,
                "Observed": float(fit_summary[metric]),
            }
        )

    expected_auroc = {
        "low_S": {
            "AUROC_E_pooled": 0.55,
            "AUROC_LLR_pooled": 0.63,
            "AUROC_F_pooled": 0.97,
            "AUROC_F_same_class": 0.98,
        },
        "medium_S": {
            "AUROC_E_pooled": 0.80,
            "AUROC_LLR_pooled": 0.88,
            "AUROC_F_pooled": 0.96,
            "AUROC_F_same_class": 0.96,
        },
        "high_S": {
            "AUROC_E_pooled": 0.98,
            "AUROC_LLR_pooled": 0.94,
            "AUROC_F_pooled": 0.96,
            "AUROC_F_same_class": 0.96,
        },
    }
    indexed = results.set_index("Prompt group")
    for group, metrics in expected_auroc.items():
        for metric, expected in metrics.items():
            rows.append(
                {
                    "Section": f"Corruption detection: {group}",
                    "Metric": metric,
                    "Expected": expected,
                    "Observed": float(indexed.loc[group, metric]),
                }
            )

    checks = pd.DataFrame(rows)
    checks["Expected (2 d.p.)"] = checks["Expected"].round(2)
    checks["Observed (2 d.p.)"] = checks["Observed"].round(2)
    checks["Pass at paper precision"] = (
        checks["Expected (2 d.p.)"] == checks["Observed (2 d.p.)"]
    )
    return checks


def save_outputs(
    paths: PackagePaths,
    fit_summary: Mapping[str, float],
    results: pd.DataFrame,
    checks: pd.DataFrame,
) -> None:
    """Save summary tables in stable, machine-readable formats."""

    paths.results.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([fit_summary]).to_csv(paths.band_summary, index=False)
    results.to_csv(paths.auroc_table, index=False)
    checks.to_csv(paths.paper_checks, index=False)


def verify_model_cache(
    natural: pd.DataFrame,
    runtime: TinyLlamaRuntime,
    config: RecomputeConfig = RecomputeConfig(),
    n_sequences: int = 2,
) -> pd.DataFrame:
    """Rescore a few cached rows with TinyLlama and report absolute errors."""

    sample = natural.head(n_sequences)
    rescored = score_continuations(
        sample["prompt"].tolist(),
        sample["completion"].tolist(),
        runtime,
        config,
    )
    rows = []
    for index in range(len(sample)):
        row: dict[str, float | int] = {"sequence_id": int(sample.iloc[index]["sequence_id"])}
        for column in ("E_per_token", "S_per_token", "E_sum", "S_sum"):
            row[f"{column}_abs_error"] = abs(
                float(sample.iloc[index][column])
                - float(rescored.iloc[index][column])
            )
        rows.append(row)
    return pd.DataFrame(rows)
