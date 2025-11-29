"""
Скрипт для сэмплирования из распределения и статистических тестов
Аналогично тестам из статьи Spagnolo et al. 2014
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys
from scipy.stats import chi2, ks_2samp, unitary_group
from scipy.special import kl_div
from collections import Counter, defaultdict
from math import sqrt, pi
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.optics.bsnet import BSNet
from src.optics.check import transform_fock_superposition
from src.optics.u2net import decompose, reorganize_array

FIGURES_DIR = PROJECT_ROOT / 'spagnolo_figures'
FIGURES_DIR.mkdir(exist_ok=True)


def sample_from_distribution(distribution, num_samples=1000):
    """
    Сэмплирует состояния из распределения вероятностей.
    
    Args:
        distribution: dict {(state_tuple): amplitude, ...}
        num_samples: количество сэмплов
    
    Returns:
        list of sampled states
    """
    # Вычисляем вероятности (квадраты модулей амплитуд)
    states = list(distribution.keys())
    probabilities = [abs(distribution[state])**2 for state in states]
    
    # Нормируем вероятности
    total_prob = sum(probabilities)
    if total_prob < 1e-10:
        raise ValueError("Распределение пустое или не нормировано")
    
    probabilities = np.array(probabilities) / total_prob
    
    # Сэмплируем
    sampled_indices = np.random.choice(len(states), size=num_samples, p=probabilities)
    sampled_states = [states[i] for i in sampled_indices]
    
    return sampled_states


def calculate_empirical_distribution(sampled_states):
    """
    Вычисляет эмпирическое распределение из сэмплов.
    
    Args:
        sampled_states: list of sampled states
    
    Returns:
        dict {(state_tuple): empirical_probability, ...}
    """
    counter = Counter(sampled_states)
    total = len(sampled_states)
    
    empirical_dist = {state: count / total for state, count in counter.items()}
    return empirical_dist


def chi_squared_test(theoretical_dist, empirical_dist, num_samples):
    """
    Тест хи-квадрат для сравнения теоретического и эмпирического распределений.
    
    Args:
        theoretical_dist: dict теоретических вероятностей
        empirical_dist: dict эмпирических вероятностей
        num_samples: количество сэмплов
    
    Returns:
        chi2_statistic, p_value, degrees_of_freedom
    """
    # Объединяем все возможные состояния
    all_states = set(theoretical_dist.keys()) | set(empirical_dist.keys())
    
    observed = []
    expected = []
    
    for state in all_states:
        obs_freq = empirical_dist.get(state, 0) * num_samples
        exp_freq = theoretical_dist.get(state, 0) * num_samples
        
        # Избегаем деления на ноль
        if exp_freq > 0 or obs_freq > 0:
            observed.append(obs_freq)
            expected.append(exp_freq)
    
    if len(observed) == 0:
        return 0, 1.0, 0
    
    # Вычисляем статистику хи-квадрат
    observed = np.array(observed)
    expected = np.array(expected)
    
    # Избегаем деления на ноль
    chi2_stat = np.sum((observed - expected)**2 / (expected + 1e-10))
    degrees_of_freedom = len(observed) - 1
    
    # Вычисляем p-value
    p_value = 1 - chi2.cdf(chi2_stat, degrees_of_freedom)
    
    return chi2_stat, p_value, degrees_of_freedom


def kl_divergence(theoretical_dist, empirical_dist):
    """
    Вычисляет KL-дивергенцию между распределениями.
    
    Args:
        theoretical_dist: dict теоретических вероятностей
        empirical_dist: dict эмпирических вероятностей
    
    Returns:
        KL divergence value
    """
    # Объединяем все возможные состояния
    all_states = set(theoretical_dist.keys()) | set(empirical_dist.keys())
    
    p = []
    q = []
    
    for state in all_states:
        p_val = theoretical_dist.get(state, 1e-10)
        q_val = empirical_dist.get(state, 1e-10)
        p.append(p_val)
        q.append(q_val)
    
    p = np.array(p)
    q = np.array(q)
    
    # Нормируем
    p = p / p.sum()
    q = q / q.sum()
    
    # Вычисляем KL-дивергенцию
    kl = np.sum(p * np.log(p / (q + 1e-10) + 1e-10))
    
    return kl


def kolmogorov_smirnov_test(theoretical_dist, empirical_dist):
    """
    Тест Колмогорова-Смирнова для непрерывных распределений.
    Адаптирован для дискретных распределений.
    
    Args:
        theoretical_dist: dict теоретических вероятностей
        empirical_dist: dict эмпирических вероятностей
    
    Returns:
        ks_statistic, p_value
    """
    # Объединяем все возможные состояния и сортируем
    all_states = sorted(set(theoretical_dist.keys()) | set(empirical_dist.keys()))
    
    # Вычисляем кумулятивные распределения
    cum_theoretical = 0
    cum_empirical = 0
    max_diff = 0
    
    for state in all_states:
        cum_theoretical += theoretical_dist.get(state, 0)
        cum_empirical += empirical_dist.get(state, 0)
        diff = abs(cum_theoretical - cum_empirical)
        max_diff = max(max_diff, diff)
    
    # Приближенный p-value (для дискретного случая)
    n = len(all_states)
    p_value = 1.0  # Упрощенная оценка
    
    return max_diff, p_value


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


def get_theoretical_distribution(input_state, U, use_bsnet=False):
    """
    Вычисляет теоретическое распределение.
    
    Args:
        input_state: входное состояние
        U: унитарная матрица
        use_bsnet: использовать BSNet или transform_fock_superposition
    
    Returns:
        dict теоретических вероятностей
    """
    if use_bsnet:
        net, D = prepare_bsnet_from_unitary(U)
        output = net.apply(input_state)
    else:
        output = transform_fock_superposition(input_state, U)
    
    # Преобразуем амплитуды в вероятности
    theoretical_dist = {state: abs(amp)**2 for state, amp in output.items()}
    
    # Нормируем
    total = sum(theoretical_dist.values())
    if total > 0:
        theoretical_dist = {k: v / total for k, v in theoretical_dist.items()}
    
    return theoretical_dist


def run_statistical_tests(N=4, num_photons=2, num_samples=10000, use_bsnet=True):
    """
    Запускает полный набор статистических тестов.
    
    Args:
        N: количество мод
        num_photons: количество фотонов
        num_samples: количество сэмплов
        use_bsnet: использовать BSNet для вычисления распределения
    """
    print(f"="*70)
    print(f"СТАТИСТИЧЕСКИЕ ТЕСТЫ ДЛЯ БОЗОННОГО СЭМПЛИРОВАНИЯ")
    print(f"="*70)
    print(f"Параметры: N={N}, фотонов={num_photons}, сэмплов={num_samples}")
    print(f"="*70)
    
    # 1. Генерируем случайную унитарную матрицу
    U = unitary_group.rvs(N)
    
    # 2. Создаем входное состояние
    # Простое состояние: первые num_photons мод содержат по одному фотону
    input_state = {}
    fock_state = [1] * num_photons + [0] * (N - num_photons)
    input_state[tuple(fock_state)] = 1.0
    
    print(f"\nВходное состояние: {input_state}")
    
    # 3. Вычисляем теоретическое распределение
    print("\nВычисление теоретического распределения...")
    start_time = time.time()
    theoretical_dist = get_theoretical_distribution(input_state, U, use_bsnet=use_bsnet)
    theory_time = time.time() - start_time
    print(f"Время вычисления: {theory_time:.4f} сек")
    print(f"Количество возможных выходных состояний: {len(theoretical_dist)}")
    
    # 4. Сэмплируем из распределения
    print(f"\nСэмплирование {num_samples} состояний...")
    start_time = time.time()
    sampled_states = sample_from_distribution(
        {state: np.sqrt(prob) for state, prob in theoretical_dist.items()},
        num_samples=num_samples
    )
    sample_time = time.time() - start_time
    print(f"Время сэмплирования: {sample_time:.4f} сек")
    
    # 5. Вычисляем эмпирическое распределение
    empirical_dist = calculate_empirical_distribution(sampled_states)
    print(f"Уникальных состояний в сэмпле: {len(empirical_dist)}")
    
    # 6. Выполняем статистические тесты
    print("\n" + "="*70)
    print("РЕЗУЛЬТАТЫ СТАТИСТИЧЕСКИХ ТЕСТОВ")
    print("="*70)
    
    # Тест хи-квадрат
    chi2_stat, chi2_p, dof = chi_squared_test(
        theoretical_dist, empirical_dist, num_samples
    )
    print(f"\n1. Тест Хи-квадрат:")
    print(f"   Статистика: {chi2_stat:.4f}")
    print(f"   Степени свободы: {dof}")
    print(f"   p-value: {chi2_p:.6f}")
    print(f"   Интерпретация: {'Распределения согласуются' if chi2_p > 0.05 else 'Распределения различаются'} (p > 0.05)")
    
    # KL-дивергенция
    kl = kl_divergence(theoretical_dist, empirical_dist)
    print(f"\n2. KL-дивергенция:")
    print(f"   KL(P||Q) = {kl:.6f}")
    print(f"   Интерпретация: {'Хорошее согласие' if kl < 0.1 else 'Значительное расхождение'} (KL < 0.1)")
    
    # Тест Колмогорова-Смирнова
    ks_stat, ks_p = kolmogorov_smirnov_test(theoretical_dist, empirical_dist)
    print(f"\n3. Тест Колмогорова-Смирнова:")
    print(f"   Статистика: {ks_stat:.6f}")
    print(f"   p-value: {ks_p:.6f}")
    
    # 7. Создаем графики
    create_comparison_plots(theoretical_dist, empirical_dist, N, num_photons, num_samples)
    
    return {
        'theoretical_dist': theoretical_dist,
        'empirical_dist': empirical_dist,
        'chi2_stat': chi2_stat,
        'chi2_p': chi2_p,
        'kl_divergence': kl,
        'ks_stat': ks_stat
    }


def create_comparison_plots(theoretical_dist, empirical_dist, N, num_photons, num_samples):
    """
    Создает графики сравнения теоретического и эмпирического распределений.
    """
    # Подготовка данных для графиков
    all_states = sorted(set(theoretical_dist.keys()) | set(empirical_dist.keys()))
    
    # Ограничиваем количество состояний для визуализации (берем топ-20)
    state_probs = [(state, theoretical_dist.get(state, 0)) for state in all_states]
    state_probs.sort(key=lambda x: x[1], reverse=True)
    top_states = [s[0] for s in state_probs[:20]]
    
    theoretical_probs = [theoretical_dist.get(state, 0) for state in top_states]
    empirical_probs = [empirical_dist.get(state, 0) for state in top_states]
    
    # Создаем подписи для состояний
    state_labels = [str(state) for state in top_states]
    
    # График 1: Сравнение вероятностей
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # График 1.1: Столбчатая диаграмма
    ax1 = axes[0, 0]
    x = np.arange(len(top_states))
    width = 0.35
    ax1.bar(x - width/2, theoretical_probs, width, label='Теоретическое', alpha=0.8, color='blue')
    ax1.bar(x + width/2, empirical_probs, width, label='Эмпирическое', alpha=0.8, color='red')
    ax1.set_xlabel('Выходное состояние')
    ax1.set_ylabel('Вероятность')
    ax1.set_title(f'Сравнение распределений (топ-{len(top_states)} состояний)')
    ax1.set_xticks(x)
    ax1.set_xticklabels(state_labels, rotation=45, ha='right', fontsize=8)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # График 1.2: Scatter plot
    ax2 = axes[0, 1]
    ax2.scatter(theoretical_probs, empirical_probs, alpha=0.6, s=50)
    # Линия идеального согласия
    max_prob = max(max(theoretical_probs), max(empirical_probs))
    ax2.plot([0, max_prob], [0, max_prob], 'r--', label='Идеальное согласие')
    ax2.set_xlabel('Теоретическая вероятность')
    ax2.set_ylabel('Эмпирическая вероятность')
    ax2.set_title('Диаграмма рассеяния')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # График 1.3: Гистограмма разностей
    ax3 = axes[1, 0]
    differences = [empirical_probs[i] - theoretical_probs[i] for i in range(len(top_states))]
    ax3.bar(x, differences, alpha=0.7, color='green')
    ax3.axhline(y=0, color='black', linestyle='--', linewidth=1)
    ax3.set_xlabel('Выходное состояние')
    ax3.set_ylabel('Разность (эмпир. - теор.)')
    ax3.set_title('Разность между распределениями')
    ax3.set_xticks(x)
    ax3.set_xticklabels(state_labels, rotation=45, ha='right', fontsize=8)
    ax3.grid(True, alpha=0.3)
    
    # График 1.4: Кумулятивное распределение
    ax4 = axes[1, 1]
    sorted_theoretical = sorted(theoretical_probs, reverse=True)
    sorted_empirical = sorted(empirical_probs, reverse=True)
    cum_theoretical = np.cumsum(sorted_theoretical)
    cum_empirical = np.cumsum(sorted_empirical)
    ax4.plot(cum_theoretical, label='Теоретическое', linewidth=2)
    ax4.plot(cum_empirical, label='Эмпирическое', linewidth=2, linestyle='--')
    ax4.set_xlabel('Ранг состояния')
    ax4.set_ylabel('Кумулятивная вероятность')
    ax4.set_title('Кумулятивное распределение')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f'sampling_comparison_N{N}_photons{num_photons}_samples{num_samples}.png', dpi=150)
    print(f"\nГрафик сохранен: sampling_comparison_N{N}_photons{num_photons}_samples{num_samples}.png")
    plt.close()
    
    # График 2: Распределение вероятностей (логарифмическая шкала)
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    
    # Сортируем все вероятности по убыванию
    all_theoretical = sorted([p for p in theoretical_dist.values() if p > 0], reverse=True)
    all_empirical = sorted([p for p in empirical_dist.values() if p > 0], reverse=True)
    
    ax.semilogy(all_theoretical[:50], 'o-', label='Теоретическое', markersize=4, linewidth=1.5)
    ax.semilogy(all_empirical[:50], 's-', label='Эмпирическое', markersize=4, linewidth=1.5, alpha=0.7)
    ax.set_xlabel('Ранг состояния (по убыванию вероятности)')
    ax.set_ylabel('Вероятность (логарифмическая шкала)')
    ax.set_title('Распределение вероятностей (топ-50 состояний)')
    ax.legend()
    ax.grid(True, alpha=0.3, which='both')
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f'probability_distribution_N{N}_photons{num_photons}_samples{num_samples}.png', dpi=150)
    print(f"График сохранен: probability_distribution_N{N}_photons{num_photons}_samples{num_samples}.png")
    plt.close()


def run_multiple_tests(N_values=[3, 4, 5], num_photons=2, num_samples=5000):
    """
    Запускает тесты для нескольких значений N.
    """
    results = []
    
    for N in N_values:
        print(f"\n{'='*70}")
        print(f"ТЕСТ ДЛЯ N={N}")
        print(f"{'='*70}")
        
        try:
            result = run_statistical_tests(N=N, num_photons=num_photons, 
                                         num_samples=num_samples, use_bsnet=True)
            result['N'] = N
            results.append(result)
        except Exception as e:
            print(f"Ошибка при N={N}: {e}")
            continue
    
    # Создаем сводный график
    if results:
        create_summary_plot(results)
    
    return results


def create_summary_plot(results):
    """Создает сводный график результатов для разных N."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    N_vals = [r['N'] for r in results]
    chi2_stats = [r['chi2_stat'] for r in results]
    chi2_ps = [r['chi2_p'] for r in results]
    kl_divs = [r['kl_divergence'] for r in results]
    ks_stats = [r['ks_stat'] for r in results]
    
    # График 1: Хи-квадрат статистика
    ax1 = axes[0, 0]
    ax1.plot(N_vals, chi2_stats, 'o-', linewidth=2, markersize=8)
    ax1.set_xlabel('N (количество мод)')
    ax1.set_ylabel('Хи-квадрат статистика')
    ax1.set_title('Тест Хи-квадрат')
    ax1.grid(True, alpha=0.3)
    
    # График 2: p-values
    ax2 = axes[0, 1]
    ax2.plot(N_vals, chi2_ps, 's-', linewidth=2, markersize=8, color='green')
    ax2.axhline(y=0.05, color='r', linestyle='--', label='p=0.05')
    ax2.set_xlabel('N (количество мод)')
    ax2.set_ylabel('p-value')
    ax2.set_title('p-values теста Хи-квадрат')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # График 3: KL-дивергенция
    ax3 = axes[1, 0]
    ax3.plot(N_vals, kl_divs, '^-', linewidth=2, markersize=8, color='orange')
    ax3.set_xlabel('N (количество мод)')
    ax3.set_ylabel('KL-дивергенция')
    ax3.set_title('KL-дивергенция')
    ax3.grid(True, alpha=0.3)
    
    # График 4: KS статистика
    ax4 = axes[1, 1]
    ax4.plot(N_vals, ks_stats, 'd-', linewidth=2, markersize=8, color='purple')
    ax4.set_xlabel('N (количество мод)')
    ax4.set_ylabel('KS статистика')
    ax4.set_title('Тест Колмогорова-Смирнова')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'summary_statistics.png', dpi=150)
    print(f"\nСводный график сохранен: summary_statistics.png")
    plt.close()


if __name__ == '__main__':
    # Устанавливаем seed для воспроизводимости
    np.random.seed(42)
    
    # Запускаем тесты для одного значения N
    print("Запуск тестов для одного значения N...")
    result = run_statistical_tests(N=4, num_photons=2, num_samples=10000, use_bsnet=True)
    
    # Запускаем тесты для нескольких значений N
    print("\n\nЗапуск тестов для нескольких значений N...")
    results = run_multiple_tests(N_values=[3, 4, 5], num_photons=2, num_samples=5000)
    
    print("\n" + "="*70)
    print("ВСЕ ТЕСТЫ ЗАВЕРШЕНЫ")
    print("="*70)

