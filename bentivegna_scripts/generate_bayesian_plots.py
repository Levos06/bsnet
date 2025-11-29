"""
Генерация графиков в стиле Bentivegna et al.:
- Figure 2: Bayesian тест против равномерного распределения
- Figure 3: Bayesian тест против полностью различимых фотонов
- Figure 4: Bayesian тест против частично различимых фотонов
"""

from __future__ import annotations

import math
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import unitary_group

PROJECT_ROOT = Path(__file__).resolve().parents[1]
import sys

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.optics.check import ryser_permanent
from spagnolo_scripts.spagnolo_tests import create_submatrix_A

FIGURES_DIR = PROJECT_ROOT / "bentivegna_figures"
FIGURES_DIR.mkdir(exist_ok=True)

EPS = 1e-15
DEFAULT_REORDERINGS = 100
DEFAULT_PRIOR = 0.5


def normalize_probability_dict(prob_dict: Dict[Tuple[int, ...], float]) -> Dict[Tuple[int, ...], float]:
    total = float(sum(prob_dict.values()))
    if total < EPS:
        raise ValueError("Сумма вероятностей равна нулю — невозможно нормировать распределение")
    return {state: value / total for state, value in prob_dict.items()}


def compute_partial_probability(
    U: np.ndarray, input_modes: Sequence[int], output_modes: Sequence[int], distinguishable_index: int
) -> float:
    """
    Вычисляет вероятность p_x для частично различимого случая (два фотоны неразличимы, один различим).
    distinguishable_index — индекс (по списку input_modes) фотона, который считается различимым.
    """
    n = len(input_modes)
    if not 0 <= distinguishable_index < n:
        raise ValueError("Некорректный индекс различимого фотона")

    indist_modes = [mode for idx, mode in enumerate(input_modes) if idx != distinguishable_index]
    distinguishable_mode = input_modes[distinguishable_index]
    multiplicity = math.factorial(n - 1)

    total = 0.0
    for t_dist in output_modes:
        remaining_outputs = [mode for mode in output_modes if mode != t_dist]
        submatrix = create_submatrix_A(U, indist_modes, remaining_outputs)
        perm_val = ryser_permanent(submatrix)
        total += abs(perm_val) ** 2 * abs(U[t_dist, distinguishable_mode]) ** 2
    return total * multiplicity


def enumerate_collision_free_outputs(num_modes: int, num_photons: int) -> List[Tuple[int, ...]]:
    outputs = []
    for combo in combinations(range(num_modes), num_photons):
        outputs.append(tuple(combo))
    return outputs


def prepare_probability_tables(
    U: np.ndarray, input_modes: Sequence[int], partial_indices: Iterable[int] | None = None
) -> Dict[str, Dict[Tuple[int, ...], float]]:
    outputs = enumerate_collision_free_outputs(U.shape[0], len(input_modes))
    boson_raw: Dict[Tuple[int, ...], float] = {}
    distinguishable_raw: Dict[Tuple[int, ...], float] = {}

    for output in outputs:
        A = create_submatrix_A(U, input_modes, list(output))
        boson_raw[output] = max(EPS, abs(ryser_permanent(A)) ** 2)
        distinguishable_raw[output] = max(EPS, abs(ryser_permanent(np.abs(A) ** 2)))

    prob_tables = {
        "boson": normalize_probability_dict(boson_raw),
        "distinguishable": normalize_probability_dict(distinguishable_raw),
        "uniform": {output: 1.0 / len(outputs) for output in outputs},
        "partial": {},
    }

    if partial_indices:
        for idx in partial_indices:
            partial_raw = {}
            for output in outputs:
                partial_raw[output] = max(EPS, compute_partial_probability(U, input_modes, output, idx))
            prob_tables["partial"][idx] = normalize_probability_dict(partial_raw)

    return prob_tables


def sample_events(prob_dict: Dict[Tuple[int, ...], float], size: int, rng: np.random.Generator) -> List[Tuple[int, ...]]:
    states = list(prob_dict.keys())
    probs = np.array([prob_dict[state] for state in states], dtype=float)
    probs /= probs.sum()
    indices = rng.choice(len(states), size=size, p=probs)
    return [states[i] for i in indices]


def bayesian_curve(
    events: Sequence[Tuple[int, ...]],
    boson_lookup,
    alt_lookup,
    reorderings: int = DEFAULT_REORDERINGS,
    prior: float = DEFAULT_PRIOR,
    rng: np.random.Generator | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = rng or np.random.default_rng()
    n_events = len(events)
    permuted_curves = []

    log_prior_bs = math.log(prior)
    log_prior_alt = math.log(1 - prior)

    for _ in range(reorderings):
        permutation = rng.permutation(n_events)
        log_bs = log_prior_bs
        log_alt = log_prior_alt
        posteriors = []

        for idx in permutation:
            event = events[idx]
            q_prob = max(boson_lookup(event), EPS)
            alt_prob = max(alt_lookup(event), EPS)
            log_bs += math.log(q_prob)
            log_alt += math.log(alt_prob)
            normalizer = max(log_bs, log_alt)
            exp_bs = math.exp(log_bs - normalizer)
            exp_alt = math.exp(log_alt - normalizer)
            posteriors.append(exp_bs / (exp_bs + exp_alt))

        permuted_curves.append(posteriors)

    curves = np.array(permuted_curves)
    mean = curves.mean(axis=0)
    std = curves.std(axis=0)
    return mean, std


def get_lookup(prob_dict: Dict[Tuple[int, ...], float]):
    return lambda event: prob_dict[event]


def plot_curve(ax, x, mean, std, color, label, linestyle="-"):
    ax.fill_between(x, np.clip(mean - std, 0, 1), np.clip(mean + std, 0, 1), color=color, alpha=0.25)
    ax.plot(x, mean, linestyle=linestyle, color=color, linewidth=2, label=label)


BASE_CONFIGS = [
    {
        "name": "7_modes_345",
        "title": "7 modes, input (3,4,5)",
        "m": 7,
        "input_modes_zero": [2, 3, 4],
        "input_modes_label": (3, 4, 5),
    },
    {
        "name": "7_modes_456",
        "title": "7 modes, input (4,5,6)",
        "m": 7,
        "input_modes_zero": [3, 4, 5],
        "input_modes_label": (4, 5, 6),
    },
    {
        "name": "9_modes_456",
        "title": "9 modes, input (4,5,6)",
        "m": 9,
        "input_modes_zero": [3, 4, 5],
        "input_modes_label": (4, 5, 6),
    },
]


def build_configuration_cache(rng: np.random.Generator):
    cache = {}
    for config in BASE_CONFIGS:
        partial_indices = list(range(len(config["input_modes_zero"])))
        U = unitary_group.rvs(config["m"], random_state=rng)
        tables = prepare_probability_tables(U, config["input_modes_zero"], partial_indices=partial_indices)
        cache[config["name"]] = {
            "unitary": U,
            "tables": tables,
            "config": config,
        }
    return cache


def figure2(cache, rng: np.random.Generator):
    """
    Figure 2: BS vs uniform sampler.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    dataset_sizes = {
        "7_modes_345": 50,
        "7_modes_456": 50,
        "9_modes_456": 100,
    }

    for ax, config in zip(axes, BASE_CONFIGS):
        data = cache[config["name"]]
        tables = data["tables"]
        num_events = dataset_sizes[config["name"]]

        boson_samples = sample_events(tables["boson"], num_events, rng)
        uniform_samples = sample_events(tables["uniform"], num_events, rng)

        mean_b, std_b = bayesian_curve(
            boson_samples,
            get_lookup(tables["boson"]),
            get_lookup(tables["uniform"]),
            rng=rng,
        )
        mean_u, std_u = bayesian_curve(
            uniform_samples,
            get_lookup(tables["boson"]),
            get_lookup(tables["uniform"]),
            rng=rng,
        )

        x = np.arange(1, len(mean_b) + 1)
        plot_curve(ax, x, mean_b, std_b, color="navy", label="sim, ind")
        plot_curve(ax, x, mean_u, std_u, color="firebrick", label="sim, uni", linestyle="--")

        ax.set_ylim(0, 1.05)
        ax.set_xlim(1, num_events)
        ax.set_xlabel("N_events")
        ax.set_ylabel("P_ind")
        ax.set_title(config["title"])
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)

    plt.tight_layout()
    output_path = FIGURES_DIR / "figure2_bayesian_uniform.pdf"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Сохранено: {output_path.name}")


def figure3(cache, rng: np.random.Generator):
    """
    Figure 3: BS vs fully distinguishable photons.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    dataset_sizes = {
        "7_modes_345": 300,
        "7_modes_456": 300,
        "9_modes_456": 500,
    }

    for ax, config in zip(axes, BASE_CONFIGS):
        data = cache[config["name"]]
        tables = data["tables"]
        num_events = dataset_sizes[config["name"]]

        boson_samples = sample_events(tables["boson"], num_events, rng)
        distinguishable_samples = sample_events(tables["distinguishable"], num_events, rng)

        mean_b, std_b = bayesian_curve(
            boson_samples,
            get_lookup(tables["boson"]),
            get_lookup(tables["distinguishable"]),
            rng=rng,
        )
        mean_d, std_d = bayesian_curve(
            distinguishable_samples,
            get_lookup(tables["boson"]),
            get_lookup(tables["distinguishable"]),
            rng=rng,
        )

        x = np.arange(1, len(mean_b) + 1)
        plot_curve(ax, x, mean_b, std_b, color="navy", label="sim, ind")
        plot_curve(ax, x, mean_d, std_d, color="darkred", label="sim, dist", linestyle="--")

        ax.set_ylim(0, 1.05)
        ax.set_xlabel("N_events")
        ax.set_ylabel("P_ind")
        ax.set_title(config["title"])
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)

    plt.tight_layout()
    output_path = FIGURES_DIR / "figure3_bayesian_distinguishable.pdf"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Сохранено: {output_path.name}")


def figure4(cache, rng: np.random.Generator):
    """
    Figure 4: BS vs partially distinguishable photons (по одному различимому фотону).
    """
    fig, axes = plt.subplots(3, 3, figsize=(18, 12))
    dataset_sizes = {
        "7_modes_345": 250,
        "7_modes_456": 300,
        "9_modes_456": 500,
    }

    for row, config in enumerate(BASE_CONFIGS):
        data = cache[config["name"]]
        tables = data["tables"]
        num_events = dataset_sizes[config["name"]]
        physical_modes = config["input_modes_label"]

        for col, physical_mode in enumerate(physical_modes):
            ax = axes[row, col]
            zero_mode = physical_mode - 1
            try:
                distinguishable_index = config["input_modes_zero"].index(zero_mode)
            except ValueError as exc:
                raise ValueError(f"Mode {physical_mode} отсутствует во входном состоянии") from exc

            partial_probs = tables["partial"][distinguishable_index]

            boson_samples = sample_events(tables["boson"], num_events, rng)
            partial_samples = sample_events(partial_probs, num_events, rng)

            mean_b, std_b = bayesian_curve(
                boson_samples,
                get_lookup(tables["boson"]),
                get_lookup(partial_probs),
                rng=rng,
            )
            mean_p, std_p = bayesian_curve(
                partial_samples,
                get_lookup(tables["boson"]),
                get_lookup(partial_probs),
                rng=rng,
            )

            x = np.arange(1, len(mean_b) + 1)
            plot_curve(ax, x, mean_b, std_b, color="navy", label="sim, ind")
            plot_curve(ax, x, mean_p, std_p, color="seagreen", label=f"sim, partial (mode {physical_mode})", linestyle="--")

            ax.set_ylim(0, 1.05)
            ax.set_xlabel("N_events")
            ax.set_ylabel("P_ind")
            ax.set_title(f"{config['title']} — dist photon mode {physical_mode}")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)

    plt.tight_layout()
    output_path = FIGURES_DIR / "figure4_bayesian_partial.pdf"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Сохранено: {output_path.name}")


def main():
    rng = np.random.default_rng(42)
    cache = build_configuration_cache(rng)

    tasks = {"figure2": figure2, "figure3": figure3, "figure4": figure4}

    import argparse

    parser = argparse.ArgumentParser(description="Bayesian validation plots à la Bentivegna et al.")
    parser.add_argument(
        "figure",
        nargs="?",
        default="all",
        choices=["all", "figure2", "figure3", "figure4"],
        help="Какую фигуру сгенерировать",
    )
    args = parser.parse_args()

    selected = [args.figure] if args.figure != "all" else ["figure2", "figure3", "figure4"]
    for item in selected:
        print(f"\nГенерация {item} ...")
        tasks[item](cache, rng)


if __name__ == "__main__":
    main()

