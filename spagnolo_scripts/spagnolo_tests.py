"""
Реализация конкретных тестов из статьи Spagnolo et al. 2014:
1. Тест Ааронсона-Архипова (против равномерного распределения)
2. Тест на основе отношения правдоподобия (неразличимые vs различимые фотоны)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import perm
from collections import Counter
from pathlib import Path
import sys
from scipy.stats import unitary_group
from math import pi, factorial
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.optics.bsnet import BSNet
from src.optics.check import transform_fock_superposition, ryser_permanent
from src.optics.u2net import decompose, reorganize_array

FIGURES_DIR = PROJECT_ROOT / 'spagnolo_figures'
FIGURES_DIR.mkdir(exist_ok=True)


def swap(phi, alpha1, alpha2):
    """Вспомогательная функция для swap."""
    alpha2_ = alpha2
    alpha1_ = alpha2_ - phi + pi
    phi_ = alpha1 - alpha2 - pi
    return phi_, alpha1_, alpha2_


def passD(D, ph):
    """Применяет passD для преобразования фаз."""
    new_ph = []
    for p in ph[::-1]:
        phi, m, n = p
        alpha1, alpha2 = np.angle(D[m][m]), np.angle(D[n][n])
        phi_, alpha1_, alpha2_ = swap(phi, alpha1, alpha2)
        D[m][m], D[n][n] = np.exp(1j * alpha1_), np.exp(1j * alpha2_)
        new_ph.append((phi_, p[1], p[2]))
    return D, new_ph


def prepare_bsnet_from_unitary(U):
    """Подготавливает BSNet из унитарной матрицы."""
    N = U.shape[0]
    left_phis, left_thetas, right_phis, right_thetas, D = decompose(U)
    
    new_D, new_left_phis = passD(D, left_phis)
    left_bs = [(phi, theta) for phi, theta in zip(new_left_phis[::-1], left_thetas)]
    right_bs = [(phi, theta) for phi, theta in zip(right_phis, right_thetas)]
    
    arr_phi = [y[0] for y in right_bs][::-1] + [y[0] for y in left_bs][::-1]
    arr_theta = [y[1] for y in right_bs][::-1] + [y[1] for y in left_bs][::-1]
    
    phis = reorganize_array(arr_phi, N)
    thetas = reorganize_array(arr_theta, N)
    
    net = BSNet(N, thetas, phis)
    return net, D


def get_input_modes_from_state(input_state):
    """
    Извлекает входные моды S из входного состояния.
    Например, {(1, 1, 0, 0): 1.0} -> S = [0, 1]
    """
    state = list(input_state.keys())[0]
    S = [i for i, photons in enumerate(state) if photons > 0]
    return S


def get_output_modes_from_state(output_state_tuple):
    """
    Извлекает выходные моды T из выходного состояния.
    Например, (0, 1, 0, 1) -> T = [1, 3]
    """
    T = [i for i, photons in enumerate(output_state_tuple) if photons > 0]
    return T


def create_submatrix_A(U, input_modes_S, output_modes_T):
    """
    Создаёт подматрицу A из унитарной матрицы U.
    
    Args:
        U: унитарная матрица m x m
        input_modes_S: список входных мод [s₁, s₂, ..., sₙ]
        output_modes_T: список выходных мод [t₁, t₂, ..., tₙ]
    
    Returns:
        Подматрица A размером n x n, где A_{ij} = U_{tᵢ, sⱼ}
    """
    n = len(input_modes_S)
    if len(output_modes_T) != n:
        raise ValueError(f"Количество входных мод ({len(input_modes_S)}) должно совпадать с выходными ({len(output_modes_T)})")
    
    A = np.zeros((n, n), dtype=complex)
    for i, t_i in enumerate(output_modes_T):
        for j, s_j in enumerate(input_modes_S):
            A[i, j] = U[t_i, s_j]
    
    return A


def compute_P_estimate(A):
    """
    Вычисляет оценку P для теста Ааронсона-Архипова.
    
    P = ∏_{i=1}^{n} ( Σ_{j=1}^{n} |A_{ij}|² )
    
    Args:
        A: подматрица n x n
    
    Returns:
        Значение P
    """
    n = A.shape[0]
    row_sums = np.sum(np.abs(A)**2, axis=1)  # Сумма квадратов модулей для каждой строки
    P = np.prod(row_sums)
    return P


def aaronson_archipov_test(U, input_state, sampled_outputs, verbose=True):
    """
    Тест Ааронсона-Архипова: валидация против равномерного распределения.
    
    Args:
        U: унитарная матрица m x m
        input_state: входное состояние (dict)
        sampled_outputs: список сэмплированных выходных состояний
        verbose: выводить ли детальную информацию
    
    Returns:
        dict с результатами теста
    """
    m = U.shape[0]  # Количество мод
    input_modes_S = get_input_modes_from_state(input_state)
    n = len(input_modes_S)  # Количество фотонов
    
    # Пороговое значение
    threshold = (n**n) / (m**n)
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"ТЕСТ ААРОНСОНА-АРХИПОВА (против равномерного распределения)")
        print(f"{'='*70}")
        print(f"Параметры: m={m} мод, n={n} фотонов")
        print(f"Входные моды S: {input_modes_S}")
        print(f"Пороговое значение: {threshold:.6e}")
        print(f"Количество сэмплов: {len(sampled_outputs)}")
    
    # Обрабатываем каждый исход
    votes_BS = 0  # Голоса за бозонный сэмплер
    votes_US = 0  # Голоса за равномерный сэмплер
    
    P_values = []
    votes = []
    
    for output_state_tuple in sampled_outputs:
        # Извлекаем выходные моды T
        output_modes_T = get_output_modes_from_state(output_state_tuple)
        
        # Проверяем, что количество выходных фотонов совпадает с входными
        if len(output_modes_T) != n:
            continue  # Пропускаем некорректные исходы
        
        # Создаём подматрицу A
        A = create_submatrix_A(U, input_modes_S, output_modes_T)
        
        # Вычисляем P
        P = compute_P_estimate(A)
        P_values.append(P)
        
        # Голосуем
        if P > threshold:
            votes_BS += 1
            votes.append('BS')
        else:
            votes_US += 1
            votes.append('US')
    
    # Принимаем решение
    total_votes = votes_BS + votes_US
    if total_votes == 0:
        raise ValueError("Не удалось обработать ни одного сэмпла")
    
    decision = 'BS' if votes_BS > votes_US else 'US'
    confidence = abs(votes_BS - votes_US) / total_votes
    
    if verbose:
        print(f"\nРезультаты голосования:")
        print(f"  Голосов за BS (бозонный сэмплер): {votes_BS} ({100*votes_BS/total_votes:.1f}%)")
        print(f"  Голосов за US (равномерный сэмплер): {votes_US} ({100*votes_US/total_votes:.1f}%)")
        print(f"\nРЕШЕНИЕ: Выборка получена от {decision}")
        print(f"Уверенность: {confidence:.2%}")
        print(f"Среднее значение P: {np.mean(P_values):.6e}")
        print(f"Медианное значение P: {np.median(P_values):.6e}")
    
    return {
        'decision': decision,
        'votes_BS': votes_BS,
        'votes_US': votes_US,
        'confidence': confidence,
        'P_values': P_values,
        'votes': votes,
        'threshold': threshold
    }


def compute_likelihood_ratio(A):
    """
    Вычисляет отношение правдоподобия R = |Per(A)|² / Per(|A|²)
    
    Args:
        A: подматрица n x n
    
    Returns:
        Значение R
    """
    # p_indist = |Per(A)|²
    permanent_A = ryser_permanent(A)
    p_indist = abs(permanent_A)**2
    
    # p_dist = Per(|A|²)
    A_squared = np.abs(A)**2
    perm_result = ryser_permanent(A_squared)
    # Перманент вещественной неотрицательной матрицы должен быть неотрицательным
    # Берем абсолютное значение на случай численных ошибок
    p_dist = abs(perm_result)  # Используем abs вместо .real
    
    # Избегаем деления на ноль и обрабатываем крайние случаи
    if p_dist < 1e-15:
        if p_indist < 1e-15:
            return 1.0  # Оба очень малы, считаем равными
        else:
            # p_indist >> p_dist
            # Используем более мягкое ограничение
            return min(1e3, p_indist / 1e-15)  # Ограничиваем, но более мягко
    
    if p_indist < 1e-15:
        # p_indist << p_dist
        return max(1e-3, p_indist / p_dist)  # Ограничиваем минимальное значение
    
    R = p_indist / p_dist
    
    # Ограничиваем разумными значениями (более мягкие границы)
    R = np.clip(R, 1e-3, 1e3)
    
    return R


def likelihood_ratio_test(U, input_state, sampled_outputs, k1=0.9, k2=1.5, verbose=True):
    """
    Тест на основе отношения правдоподобия: дискриминация неразличимых vs различимых фотонов.
    
    Args:
        U: унитарная матрица m x m
        input_state: входное состояние (dict)
        sampled_outputs: список сэмплированных выходных состояний
        k1: первый порог (по умолчанию 0.9)
        k2: второй порог (по умолчанию 1.5)
        verbose: выводить ли детальную информацию
    
    Returns:
        dict с результатами теста
    """
    input_modes_S = get_input_modes_from_state(input_state)
    n = len(input_modes_S)
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"ТЕСТ НА ОСНОВЕ ОТНОШЕНИЯ ПРАВДОПОДОБИЯ")
        print(f"{'='*70}")
        print(f"Параметры: n={n} фотонов")
        print(f"Входные моды S: {input_modes_S}")
        print(f"Пороги: k₁={k1}, k₂={k2}")
        print(f"Количество сэмплов: {len(sampled_outputs)}")
    
    # Инициализация счётчика
    D = 0
    
    R_values = []
    contributions = []  # Вклад каждого исхода
    
    for output_state_tuple in sampled_outputs:
        # Извлекаем выходные моды T
        output_modes_T = get_output_modes_from_state(output_state_tuple)
        
        # Проверяем, что количество выходных фотонов совпадает с входными
        if len(output_modes_T) != n:
            continue
        
        # Создаём подматрицу A
        A = create_submatrix_A(U, input_modes_S, output_modes_T)
        
        # Вычисляем отношение правдоподобия
        R = compute_likelihood_ratio(A)
        R_values.append(R)
        
        # Обновляем счётчик D
        if R >= k2:
            contribution = +2
            D += 2
        elif k1 <= R < k2:
            contribution = +1
            D += 1
        elif 1/k1 <= R <= k1:
            contribution = 0
        elif 1/k2 < R <= 1/k1:
            contribution = -1
            D -= 1
        else:  # R <= 1/k2
            contribution = -2
            D -= 2
        
        contributions.append(contribution)
    
    # Принимаем решение
    if len(R_values) == 0:
        raise ValueError("Не удалось обработать ни одного сэмпла")
    
    decision = 'Неразличимые' if D > 0 else 'Различимые' if D < 0 else 'Неопределённо'
    
    if verbose:
        print(f"\nРезультаты:")
        print(f"  Итоговый счётчик D: {D}")
        print(f"  Среднее значение R: {np.mean(R_values):.6f}")
        print(f"  Медианное значение R: {np.median(R_values):.6f}")
        print(f"  Минимальное R: {np.min(R_values):.6f}")
        print(f"  Максимальное R: {np.max(R_values):.6f}")
        
        # Статистика по вкладам
        contrib_counter = Counter(contributions)
        print(f"\n  Распределение вкладов:")
        for contrib, count in sorted(contrib_counter.items()):
            print(f"    {contrib:+2d}: {count} исходов ({100*count/len(contributions):.1f}%)")
        
        print(f"\nРЕШЕНИЕ: Фотоны {decision}")
    
    return {
        'decision': decision,
        'D': D,
        'R_values': R_values,
        'contributions': contributions,
        'k1': k1,
        'k2': k2
    }


def sample_from_distribution(distribution, num_samples=1000):
    """
    Сэмплирует состояния из распределения вероятностей.
    """
    states = list(distribution.keys())
    probabilities = [abs(distribution[state])**2 for state in states]
    
    total_prob = sum(probabilities)
    if total_prob < 1e-10:
        raise ValueError("Распределение пустое или не нормировано")
    
    probabilities = np.array(probabilities) / total_prob
    sampled_indices = np.random.choice(len(states), size=num_samples, p=probabilities)
    sampled_states = [states[i] for i in sampled_indices]
    
    return sampled_states


def run_full_test_suite(N=4, num_photons=2, num_samples=1000, use_bsnet=True):
    """
    Запускает полный набор тестов из статьи Spagnolo et al. 2014.
    
    Args:
        N: количество мод
        num_photons: количество фотонов
        num_samples: количество сэмплов
        use_bsnet: использовать BSNet для вычисления распределения
    """
    print(f"\n{'='*70}")
    print(f"ПОЛНЫЙ НАБОР ТЕСТОВ ИЗ СТАТЬИ SPAGNOLO ET AL. 2014")
    print(f"{'='*70}")
    print(f"Параметры: N={N} мод, фотонов={num_photons}, сэмплов={num_samples}")
    print(f"{'='*70}")
    
    # 1. Генерируем случайную унитарную матрицу
    U = unitary_group.rvs(N)
    
    # 2. Создаём входное состояние
    input_state = {}
    fock_state = [1] * num_photons + [0] * (N - num_photons)
    input_state[tuple(fock_state)] = 1.0
    
    print(f"\nВходное состояние: {input_state}")
    
    # 3. Вычисляем теоретическое распределение
    print("\nВычисление теоретического распределения...")
    start_time = time.time()
    
    if use_bsnet:
        net, D = prepare_bsnet_from_unitary(U)
        output = net.apply(input_state)
    else:
        output = transform_fock_superposition(input_state, U)
    
    theory_time = time.time() - start_time
    print(f"Время вычисления: {theory_time:.4f} сек")
    print(f"Количество возможных выходных состояний: {len(output)}")
    
    # 4. Сэмплируем из распределения
    print(f"\nСэмплирование {num_samples} состояний...")
    sampled_outputs = sample_from_distribution(output, num_samples=num_samples)
    print(f"Сэмплирование завершено")
    
    # 5. Запускаем тест Ааронсона-Архипова
    result_aa = aaronson_archipov_test(U, input_state, sampled_outputs, verbose=True)
    
    # 6. Запускаем тест на основе отношения правдоподобия
    result_lr = likelihood_ratio_test(U, input_state, sampled_outputs, verbose=True)
    
    # 7. Создаём графики
    create_test_plots(result_aa, result_lr, N, num_photons, num_samples)
    
    return {
        'aaronson_archipov': result_aa,
        'likelihood_ratio': result_lr,
        'U': U,
        'input_state': input_state
    }


def create_test_plots(result_aa, result_lr, N, num_photons, num_samples):
    """
    Создаёт графики результатов тестов.
    """
    fig = plt.figure(figsize=(16, 10))
    
    # График 1: Распределение P значений (тест Ааронсона-Архипова)
    ax1 = plt.subplot(2, 3, 1)
    P_values = result_aa['P_values']
    threshold = result_aa['threshold']
    
    ax1.hist(P_values, bins=50, alpha=0.7, edgecolor='black')
    ax1.axvline(threshold, color='red', linestyle='--', linewidth=2, label=f'Порог = {threshold:.2e}')
    ax1.set_xlabel('Значение P')
    ax1.set_ylabel('Частота')
    ax1.set_title('Тест Ааронсона-Архипова: Распределение P')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')
    
    # График 2: Голосование по исходам
    ax2 = plt.subplot(2, 3, 2)
    votes = result_aa['votes']
    vote_counts = Counter(votes)
    colors = ['blue' if v == 'BS' else 'red' for v in vote_counts.keys()]
    ax2.bar(vote_counts.keys(), vote_counts.values(), color=colors, alpha=0.7, edgecolor='black')
    ax2.set_xlabel('Тип сэмплера')
    ax2.set_ylabel('Количество голосов')
    ax2.set_title(f'Голосование: {result_aa["decision"]}')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # График 3: Распределение R значений (тест отношения правдоподобия)
    ax3 = plt.subplot(2, 3, 3)
    R_values = result_lr['R_values']
    k1, k2 = result_lr['k1'], result_lr['k2']
    
    ax3.hist(R_values, bins=50, alpha=0.7, edgecolor='black')
    ax3.axvline(k1, color='orange', linestyle='--', linewidth=2, label=f'k₁ = {k1}')
    ax3.axvline(k2, color='red', linestyle='--', linewidth=2, label=f'k₂ = {k2}')
    ax3.axvline(1/k1, color='orange', linestyle='--', linewidth=2)
    ax3.axvline(1/k2, color='red', linestyle='--', linewidth=2)
    ax3.axvline(1.0, color='green', linestyle='-', linewidth=1, alpha=0.5)
    ax3.set_xlabel('Значение R')
    ax3.set_ylabel('Частота')
    ax3.set_title('Тест отношения правдоподобия: Распределение R')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.set_xscale('log')
    ax3.set_yscale('log')
    
    # График 4: Накопительный счётчик D
    ax4 = plt.subplot(2, 3, 4)
    contributions = result_lr['contributions']
    cumulative_D = np.cumsum(contributions)
    ax4.plot(cumulative_D, linewidth=2)
    ax4.axhline(0, color='black', linestyle='-', linewidth=1, alpha=0.5)
    ax4.set_xlabel('Номер исхода')
    ax4.set_ylabel('Накопительный счётчик D')
    ax4.set_title(f'Эволюция счётчика D (итог: {result_lr["D"]})')
    ax4.grid(True, alpha=0.3)
    
    # График 5: Распределение вкладов
    ax5 = plt.subplot(2, 3, 5)
    contrib_counter = Counter(result_lr['contributions'])
    contribs = sorted(contrib_counter.keys())
    counts = [contrib_counter[c] for c in contribs]
    colors_map = {+2: 'darkgreen', +1: 'lightgreen', 0: 'gray', -1: 'lightcoral', -2: 'darkred'}
    bar_colors = [colors_map.get(c, 'blue') for c in contribs]
    ax5.bar(contribs, counts, color=bar_colors, alpha=0.7, edgecolor='black')
    ax5.set_xlabel('Вклад в счётчик D')
    ax5.set_ylabel('Количество исходов')
    ax5.set_title('Распределение вкладов')
    ax5.grid(True, alpha=0.3, axis='y')
    
    # График 6: Сравнение P и R (если возможно)
    ax6 = plt.subplot(2, 3, 6)
    if len(P_values) == len(R_values):
        ax6.scatter(P_values, R_values, alpha=0.5, s=20)
        ax6.set_xlabel('P (тест Ааронсона-Архипова)')
        ax6.set_ylabel('R (тест отношения правдоподобия)')
        ax6.set_title('Корреляция между тестами')
        ax6.set_xscale('log')
        ax6.set_yscale('log')
        ax6.grid(True, alpha=0.3)
    else:
        ax6.text(0.5, 0.5, 'Недостаточно данных\nдля сравнения', 
                ha='center', va='center', transform=ax6.transAxes, fontsize=12)
        ax6.set_title('Корреляция между тестами')
    
    plt.tight_layout()
    filename = FIGURES_DIR / f'spagnolo_tests_N{N}_photons{num_photons}_samples{num_samples}.png'
    plt.savefig(filename, dpi=150)
    print(f"\nГрафик сохранен: {filename}")
    plt.close()


def run_multiple_configurations(configs):
    """
    Запускает тесты для нескольких конфигураций.
    
    Args:
        configs: список словарей с параметрами {'N': ..., 'num_photons': ..., 'num_samples': ...}
    """
    all_results = []
    
    for i, config in enumerate(configs):
        print(f"\n{'#'*70}")
        print(f"КОНФИГУРАЦИЯ {i+1}/{len(configs)}")
        print(f"{'#'*70}")
        
        try:
            result = run_full_test_suite(**config)
            result['config'] = config
            all_results.append(result)
        except Exception as e:
            print(f"Ошибка в конфигурации {i+1}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Создаём сводный график
    if all_results:
        create_summary_plot(all_results)
    
    return all_results


def create_summary_plot(all_results):
    """Создаёт сводный график результатов для разных конфигураций."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    config_labels = []
    aa_decisions = []
    lr_decisions = []
    aa_confidences = []
    lr_D_values = []
    
    for result in all_results:
        config = result['config']
        label = f"N={config['N']}, n={config['num_photons']}"
        config_labels.append(label)
        
        aa_decisions.append(1 if result['aaronson_archipov']['decision'] == 'BS' else 0)
        lr_decisions.append(1 if result['likelihood_ratio']['decision'] == 'Неразличимые' else 0)
        aa_confidences.append(result['aaronson_archipov']['confidence'])
        lr_D_values.append(result['likelihood_ratio']['D'])
    
    # График 1: Решения теста Ааронсона-Архипова
    ax1 = axes[0, 0]
    colors = ['green' if d == 1 else 'red' for d in aa_decisions]
    ax1.bar(range(len(config_labels)), aa_decisions, color=colors, alpha=0.7, edgecolor='black')
    ax1.set_xticks(range(len(config_labels)))
    ax1.set_xticklabels(config_labels, rotation=45, ha='right')
    ax1.set_ylabel('Решение (1=BS, 0=US)')
    ax1.set_title('Тест Ааронсона-Архипова: Решения')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # График 2: Уверенность теста Ааронсона-Архипова
    ax2 = axes[0, 1]
    ax2.bar(range(len(config_labels)), aa_confidences, color='blue', alpha=0.7, edgecolor='black')
    ax2.set_xticks(range(len(config_labels)))
    ax2.set_xticklabels(config_labels, rotation=45, ha='right')
    ax2.set_ylabel('Уверенность')
    ax2.set_title('Тест Ааронсона-Архипова: Уверенность')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # График 3: Решения теста отношения правдоподобия
    ax3 = axes[1, 0]
    colors = ['green' if d == 1 else 'red' for d in lr_decisions]
    ax3.bar(range(len(config_labels)), lr_decisions, color=colors, alpha=0.7, edgecolor='black')
    ax3.set_xticks(range(len(config_labels)))
    ax3.set_xticklabels(config_labels, rotation=45, ha='right')
    ax3.set_ylabel('Решение (1=Неразличимые, 0=Различимые)')
    ax3.set_title('Тест отношения правдоподобия: Решения')
    ax3.grid(True, alpha=0.3, axis='y')
    
    # График 4: Значения счётчика D
    ax4 = axes[1, 1]
    colors = ['green' if d > 0 else 'red' if d < 0 else 'gray' for d in lr_D_values]
    ax4.bar(range(len(config_labels)), lr_D_values, color=colors, alpha=0.7, edgecolor='black')
    ax4.axhline(0, color='black', linestyle='-', linewidth=1)
    ax4.set_xticks(range(len(config_labels)))
    ax4.set_xticklabels(config_labels, rotation=45, ha='right')
    ax4.set_ylabel('Счётчик D')
    ax4.set_title('Тест отношения правдоподобия: Счётчик D')
    ax4.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'spagnolo_tests_summary.png', dpi=150)
    print(f"\nСводный график сохранен: spagnolo_tests_summary.png")
    plt.close()


if __name__ == '__main__':
    # Устанавливаем seed для воспроизводимости
    np.random.seed(42)
    
    # Запускаем тесты для одной конфигурации
    print("Запуск тестов для одной конфигурации...")
    result = run_full_test_suite(N=4, num_photons=2, num_samples=500, use_bsnet=True)
    
    # Запускаем тесты для нескольких конфигураций
    print("\n\nЗапуск тестов для нескольких конфигураций...")
    configs = [
        {'N': 3, 'num_photons': 2, 'num_samples': 300, 'use_bsnet': True},
        {'N': 4, 'num_photons': 2, 'num_samples': 500, 'use_bsnet': True},
        {'N': 5, 'num_photons': 2, 'num_samples': 500, 'use_bsnet': True},
    ]
    results = run_multiple_configurations(configs)
    
    print("\n" + "="*70)
    print("ВСЕ ТЕСТЫ ЗАВЕРШЕНЫ")
    print("="*70)

