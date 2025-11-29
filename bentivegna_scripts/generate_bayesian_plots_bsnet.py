"""
Генерация байесовских графиков (Bentivegna et al.) с использованием
реальной симуляции бозонного семплера через BSNet.
"""

from __future__ import annotations

import argparse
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
from spagnolo_scripts.spagnolo_tests import (
    create_submatrix_A,
    get_input_modes_from_state,
    prepare_bsnet_from_unitary,
    sample_from_distribution,
)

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
    Вероятность события для частично различимых фотонов:
    два неразличимы, один различим.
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
        state = [0] * num_modes
        for idx in combo:
            state[idx] = 1
        outputs.append(tuple(state))
    return outputs


def state_to_modes(state: Tuple[int, ...]) -> List[int]:
    modes = []
    for mode_idx, count in enumerate(state):
        modes.extend([mode_idx] * count)
    return modes


def prepare_probability_tables_bsnet(
    U: np.ndarray, input_state: Dict[Tuple[int, ...], complex], partial_indices: Iterable[int] | None = None
) -> Dict[str, Dict[Tuple[int, ...], float]]:
    """
    Строит набор распределений для разных гипотез.
    Бозонное распределение берётся из BSNet (net.apply).
    Остальные гипотезы вычисляются аналитически.
    """
    input_modes = get_input_modes_from_state(input_state)
    outputs = enumerate_collision_free_outputs(U.shape[0], len(input_modes))

    def is_collision_free(state: Tuple[int, ...]) -> bool:
        return sum(state) == len(input_modes) and all(val <= 1 for val in state)

    def filter_collision_free(amplitudes: Dict[Tuple[int, ...], complex]) -> Dict[Tuple[int, ...], complex]:
        return {state: amp for state, amp in amplitudes.items() if is_collision_free(state)}

    # 1. Бозонный сэмплер через BSNet
    net, _ = prepare_bsnet_from_unitary(U)
    boson_amplitudes = net.apply(input_state)
    boson_amplitudes = filter_collision_free(boson_amplitudes)
    boson_probs = normalize_probability_dict({state: abs(amp) ** 2 for state, amp in boson_amplitudes.items()})

    # 2. Полностью различимые фотоны
    distinguishable_raw = {}
    for fock_state in outputs:
        output_modes = state_to_modes(fock_state)
        A = create_submatrix_A(U, input_modes, output_modes)
        distinguishable_raw[fock_state] = max(EPS, abs(ryser_permanent(np.abs(A) ** 2)))
    distinguishable_probs = normalize_probability_dict(distinguishable_raw)

    # 3. Равномерное распределение
    uniform_probs = {output: 1.0 / len(outputs) for output in outputs}

    # 4. Частично различимые (по одному фотону)
    partial_probs: Dict[int, Dict[Tuple[int, ...], float]] = {}
    if partial_indices:
        for idx in partial_indices:
            partial_raw = {}
            for fock_state in outputs:
                output_modes = state_to_modes(fock_state)
                partial_raw[fock_state] = max(
                    EPS, compute_partial_probability(U, input_modes, output_modes, idx)
                )
            partial_probs[idx] = normalize_probability_dict(partial_raw)

    return {
        "boson": boson_probs,
        "distinguishable": distinguishable_probs,
        "uniform": uniform_probs,
        "partial": partial_probs,
        "boson_amplitudes": boson_amplitudes,
    }


def sample_events_from_bsnet(amplitudes: Dict[Tuple[int, ...], complex], num_samples: int) -> List[Tuple[int, ...]]:
    return sample_from_distribution(amplitudes, num_samples=num_samples)


def sample_events(prob_dict: Dict[Tuple[int, ...], float], num_samples: int, rng: np.random.Generator) -> List[Tuple[int, ...]]:
    states = list(prob_dict.keys())
    probs = np.array([prob_dict[state] for state in states], dtype=float)
    probs /= probs.sum()
    indices = rng.choice(len(states), size=num_samples, p=probs)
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
    log_prior_bs = math.log(prior)
    log_prior_alt = math.log(1 - prior)
    curves = []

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

        curves.append(posteriors)

    arr = np.array(curves)
    return arr.mean(axis=0), arr.std(axis=0)


def plot_curve(ax, x, mean, std, color, label, linestyle="-"):
    ax.fill_between(x, np.clip(mean - std, 0, 1), np.clip(mean + std, 0, 1), color=color, alpha=0.25)
    ax.plot(x, mean, color=color, linestyle=linestyle, linewidth=2, label=label)


BASE_CONFIGS = [
    {
        "name": "7_modes_345",
        "title": "7 modes, input (3,4,5)",
        "m": 7,
        "input_modes": [2, 3, 4],  # zero-indexed
        "dataset_uniform": 50,
        "dataset_dist": 300,
        "dataset_partial": 250,
    },
    {
        "name": "7_modes_456",
        "title": "7 modes, input (4,5,6)",
        "m": 7,
        "input_modes": [3, 4, 5],
        "dataset_uniform": 50,
        "dataset_dist": 300,
        "dataset_partial": 300,
    },
    {
        "name": "9_modes_456",
        "title": "9 modes, input (4,5,6)",
        "m": 9,
        "input_modes": [3, 4, 5],
        "dataset_uniform": 100,
        "dataset_dist": 500,
        "dataset_partial": 500,
    },
]


def build_cache(rng: np.random.Generator):
    cache = {}
    for cfg in BASE_CONFIGS:
        m = cfg["m"]
        input_modes = cfg["input_modes"]
        U = unitary_group.rvs(m, random_state=rng)
        input_state = {}
        fock = [0] * m
        for mode in input_modes:
            fock[mode] = 1
        input_state[tuple(fock)] = 1.0
        partial_indices = range(len(input_modes))
        tables = prepare_probability_tables_bsnet(U, input_state, partial_indices=partial_indices)
        cache[cfg["name"]] = {
            "U": U,
            "input_state": input_state,
            "tables": tables,
            "config": cfg,
        }
    return cache


def figure2(cache, rng):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, cfg in zip(axes, BASE_CONFIGS):
        entry = cache[cfg["name"]]
        tables = entry["tables"]
        num_events = cfg["dataset_uniform"]

        boson_samples = sample_events_from_bsnet(tables["boson_amplitudes"], num_events)
        uniform_samples = sample_events(tables["uniform"], num_samples=num_events, rng=rng)

        mean_b, std_b = bayesian_curve(
            boson_samples, lambda e: tables["boson"][e], lambda e: tables["uniform"][e], rng=rng
        )
        mean_u, std_u = bayesian_curve(
            uniform_samples, lambda e: tables["boson"][e], lambda e: tables["uniform"][e], rng=rng
        )

        x = np.arange(1, len(mean_b) + 1)
        plot_curve(ax, x, mean_b, std_b, "navy", "sim, ind", "-")
        plot_curve(ax, x, mean_u, std_u, "firebrick", "sim, uni", "--")

        ax.set_ylim(0, 1.05)
        ax.set_xlabel("N_events")
        ax.set_ylabel("P_ind")
        ax.set_title(cfg["title"])
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)

    plt.tight_layout()
    out = FIGURES_DIR / "figure2_bayesian_uniform_bsnet.pdf"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Сохранено: {out.name}")


def figure3(cache, rng):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, cfg in zip(axes, BASE_CONFIGS):
        entry = cache[cfg["name"]]
        tables = entry["tables"]
        num_events = cfg["dataset_dist"]

        boson_samples = sample_events_from_bsnet(tables["boson_amplitudes"], num_events)
        distinguishable_samples = sample_events(tables["distinguishable"], num_samples=num_events, rng=rng)

        mean_b, std_b = bayesian_curve(
            boson_samples, lambda e: tables["boson"][e], lambda e: tables["distinguishable"][e], rng=rng
        )
        mean_d, std_d = bayesian_curve(
            distinguishable_samples,
            lambda e: tables["boson"][e],
            lambda e: tables["distinguishable"][e],
            rng=rng,
        )

        x = np.arange(1, len(mean_b) + 1)
        plot_curve(ax, x, mean_b, std_b, "navy", "sim, ind", "-")
        plot_curve(ax, x, mean_d, std_d, "darkred", "sim, dist", "--")

        ax.set_ylim(0, 1.05)
        ax.set_xlabel("N_events")
        ax.set_ylabel("P_ind")
        ax.set_title(cfg["title"])
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)

    plt.tight_layout()
    out = FIGURES_DIR / "figure3_bayesian_distinguishable_bsnet.pdf"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Сохранено: {out.name}")


def figure4(cache, rng):
    fig, axes = plt.subplots(3, 3, figsize=(18, 12))
    for row, cfg in enumerate(BASE_CONFIGS):
        entry = cache[cfg["name"]]
        tables = entry["tables"]
        num_events = cfg["dataset_partial"]
        physical_modes = [m + 1 for m in cfg["input_modes"]]  # для подписи

        for col, physical_mode in enumerate(physical_modes):
            ax = axes[row, col]
            distinguishable_index = col
            partial_probs = tables["partial"][distinguishable_index]

            boson_samples = sample_events_from_bsnet(tables["boson_amplitudes"], num_events)
            partial_samples = sample_events(partial_probs, num_samples=num_events, rng=rng)

            mean_b, std_b = bayesian_curve(
                boson_samples, lambda e: tables["boson"][e], lambda e: partial_probs[e], rng=rng
            )
            mean_p, std_p = bayesian_curve(
                partial_samples, lambda e: tables["boson"][e], lambda e: partial_probs[e], rng=rng
            )

            x = np.arange(1, len(mean_b) + 1)
            plot_curve(ax, x, mean_b, std_b, "navy", "sim, ind", "-")
            plot_curve(
                ax, x, mean_p, std_p, "seagreen", f"sim, partial (mode {physical_mode})", "--"
            )

            ax.set_ylim(0, 1.05)
            ax.set_xlabel("N_events")
            ax.set_ylabel("P_ind")
            ax.set_title(f"{cfg['title']} — mode {physical_mode}")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)

    plt.tight_layout()
    out = FIGURES_DIR / "figure4_bayesian_partial_bsnet.pdf"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Сохранено: {out.name}")


def main():
    parser = argparse.ArgumentParser(
        description="Bayesian validation figures via explicit BSNet sampling"
    )
    parser.add_argument(
        "figure",
        nargs="?",
        default="all",
        choices=["all", "figure2", "figure3", "figure4"],
        help="Какую фигуру сгенерировать",
    )
    args = parser.parse_args()

    rng = np.random.default_rng(123)
    cache = build_cache(rng)

    selected = [args.figure] if args.figure != "all" else ["figure2", "figure3", "figure4"]
    for fig_name in selected:
        print(f"\nГенерация {fig_name} (BSNet) ...")
        if fig_name == "figure2":
            figure2(cache, rng)
        elif fig_name == "figure3":
            figure3(cache, rng)
        else:
            figure4(cache, rng)


if __name__ == "__main__":
    main()

