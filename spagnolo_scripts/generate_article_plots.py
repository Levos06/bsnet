"""
Генерация графиков в стиле статьи Spagnolo et al. 2014
Figure 2, 3, 4
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.stats import unitary_group
from collections import Counter
import time
from tqdm import tqdm
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.optics.bsnet import BSNet
from src.optics.check import transform_fock_superposition, ryser_permanent
from src.optics.u2net import decompose, reorganize_array
from spagnolo_scripts.spagnolo_tests import (
    prepare_bsnet_from_unitary, sample_from_distribution,
    get_input_modes_from_state, get_output_modes_from_state,
    create_submatrix_A, compute_P_estimate, compute_likelihood_ratio,
    swap, passD
)


FIGURES_DIR = PROJECT_ROOT / 'spagnolo_figures'
FIGURES_DIR.mkdir(exist_ok=True)


def generate_uniform_samples(num_modes, num_photons, num_samples):
    """
    Генерирует сэмплы от равномерного сэмплера.
    Все возможные выходные состояния имеют равную вероятность.
    """
    # Генерируем все возможные выходные состояния
    from itertools import combinations_with_replacement
    
    all_states = []
    for indices in combinations_with_replacement(range(num_modes), num_photons):
        state = [0] * num_modes
        for idx in indices:
            state[idx] += 1
        all_states.append(tuple(state))
    
    # Равномерное распределение
    uniform_probs = {state: 1.0 / len(all_states) for state in all_states}
    
    # Сэмплируем
    states = list(uniform_probs.keys())
    sampled_indices = np.random.choice(len(states), size=num_samples)
    sampled_states = [states[i] for i in sampled_indices]
    
    return sampled_states


def run_validation_test_multiple_sizes(U, input_state, num_samples_list, 
                                       sampler_type='boson', num_trials=100):
    """
    Запускает тест валидации для разных размеров выборок.
    
    Args:
        U: унитарная матрица
        input_state: входное состояние
        num_samples_list: список размеров выборок для тестирования
        sampler_type: 'boson' или 'uniform'
        num_trials: количество повторений для статистики
    
    Returns:
        dict с результатами: P_success для каждого размера выборки
    """
    results = {'N_set': [], 'P_success': [], 'mean_C': [], 'std_C': []}
    
    input_modes_S = get_input_modes_from_state(input_state)
    n = len(input_modes_S)
    m = U.shape[0]
    threshold = (n**n) / (m**n)
    
    for N_set in tqdm(num_samples_list, desc=f"Тест валидации ({sampler_type})"):
        success_list = []  # Список успехов для каждого trial (для вычисления std)
        C_values = []
        
        for trial in range(num_trials):
            # Генерируем выборку
            if sampler_type == 'boson':
                # Вычисляем распределение от бозонного сэмплера
                net, D = prepare_bsnet_from_unitary(U)
                output = net.apply(input_state)
                sampled_outputs = sample_from_distribution(output, num_samples=N_set)
            else:  # uniform
                sampled_outputs = generate_uniform_samples(m, n, N_set)
            
            # Применяем тест Ааронсона-Архипова
            votes_BS = 0
            votes_US = 0
            valid_samples = 0
            
            for output_state_tuple in sampled_outputs:
                output_modes_T = get_output_modes_from_state(output_state_tuple)
                if len(output_modes_T) != n:
                    continue
                
                valid_samples += 1
                A = create_submatrix_A(U, input_modes_S, output_modes_T)
                P = compute_P_estimate(A)
                
                if P > threshold:
                    votes_BS += 1
                else:
                    votes_US += 1
            
            # Счётчик C (как в статье)
            C = votes_BS - votes_US
            C_values.append(C)
            
            # P_success: вероятность того, что тест примет выборку как бозонный сэмплер (C > 0)
            # Для бозонного сэмплера это должно быть близко к 1.0
            # Для равномерного сэмплера это должно быть близко к 0.0
            success = 1 if C > 0 else 0
            success_list.append(success)
        
        P_success = np.mean(success_list)
        std_P_success = np.std(success_list)  # Правильное стандартное отклонение P_success
        
        results['N_set'].append(N_set)
        results['P_success'].append(P_success)
        results['mean_C'].append(np.mean(C_values))
        results['std_C'].append(np.std(C_values))
        results['std_P_success'] = results.get('std_P_success', [])
        results['std_P_success'].append(std_P_success)
    
    return results


def figure2_plot_a_d(mode_configs, num_trials=100):
    """
    Создаёт графики Figure 2 a-d: P_success vs N_set для разных размеров интерферометров.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, config in enumerate(mode_configs):
        ax = axes[idx]
        m = config['m']  # количество мод
        n = config['n']  # количество фотонов
        input_modes = config.get('input_modes', list(range(n)))
        
        print(f"\n{'='*70}")
        print(f"Конфигурация {idx+1}: {m}-mode interferometer, n={n} фотонов")
        print(f"{'='*70}")
        
        # Создаём входное состояние
        input_state = {}
        fock_state = [0] * m
        for mode in input_modes:
            fock_state[mode] = 1
        input_state[tuple(fock_state)] = 1.0
        
        # Генерируем случайную унитарную матрицу
        U = unitary_group.rvs(m)
        
        # Размеры выборок для тестирования
        if m <= 5:
            N_set_list = np.arange(10, 150, 10)
        elif m <= 7:
            N_set_list = np.arange(10, 100, 10)
        elif m <= 9:
            N_set_list = np.arange(10, 100, 10)
        else:
            N_set_list = np.arange(10, 80, 10)
        
        # Тест для бозонного сэмплера
        print(f"Тестирование бозонного сэмплера...")
        results_boson = run_validation_test_multiple_sizes(
            U, input_state, N_set_list, sampler_type='boson', num_trials=num_trials
        )
        
        # Тест для равномерного сэмплера
        print(f"Тестирование равномерного сэмплера...")
        results_uniform = run_validation_test_multiple_sizes(
            U, input_state, N_set_list, sampler_type='uniform', num_trials=num_trials
        )
        
        # Построение графика
        # Синяя затененная область для бозонного сэмплера
        mean_boson = np.array(results_boson['P_success'])
        std_boson = np.array(results_boson.get('std_P_success', [0.05] * len(mean_boson)))  # Используем правильное std
        
        ax.fill_between(results_boson['N_set'], 
                        np.clip(mean_boson - 1 * std_boson, 0, 1),
                        np.clip(mean_boson + 1 * std_boson, 0, 1),
                        alpha=0.3, color='blue', label='Boson sampler (1σ)')
        
        # Зелёная затененная область для равномерного сэмплера
        mean_uniform = np.array(results_uniform['P_success'])
        std_uniform = np.array(results_uniform.get('std_P_success', [0.05] * len(mean_uniform)))  # Используем правильное std
        
        ax.fill_between(results_uniform['N_set'],
                        np.clip(mean_uniform - 1 * std_uniform, 0, 1),
                        np.clip(mean_uniform + 1 * std_uniform, 0, 1),
                        alpha=0.3, color='green', label='Uniform sampler (1σ)')
        
        # Точки для бозонного сэмплера
        ax.plot(results_boson['N_set'], results_boson['P_success'], 
               'o-', color='blue', markersize=6, linewidth=2, label='Boson sampler')
        
        # Квадратные точки для равномерного сэмплера
        ax.plot(results_uniform['N_set'], results_uniform['P_success'],
               's-', color='green', markersize=6, linewidth=2, label='Uniform sampler')
        
        # Пунктирная линия на уровне 95%
        ax.axhline(y=0.95, color='gray', linestyle='--', linewidth=1.5, alpha=0.7, label='95% threshold')
        
        ax.set_xlabel('N_set', fontsize=11)
        ax.set_ylabel('P_success', fontsize=11)
        ax.set_title(f'{m}-mode interferometer', fontsize=12, fontweight='bold')
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9, loc='best')
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'figure2_validation_test.pdf', dpi=300, bbox_inches='tight')
    print("\nГрафик сохранен: figure2_validation_test.pdf")
    plt.close()


def figure2_plot_e():
    """
    Создаёт график Figure 2 e: N_min vs m для разных n.
    """
    print(f"\n{'='*70}")
    print("Генерация Figure 2e: N_min vs m")
    print(f"{'='*70}")
    
    m_values = np.arange(10, 61, 5)  # Количество мод от 10 до 60
    n_values = [3, 4, 5, 6]  # Количество фотонов
    num_trials = 50  # Количество унитарных матриц для усреднения
    
    results = {n: {'m': [], 'N_min': []} for n in n_values}
    
    for n in n_values:
        print(f"\nОбработка n={n}...")
        for m in tqdm(m_values, desc=f"n={n}"):
            if m < n:
                continue
            
            N_min_list = []
            
            for trial in range(num_trials):
                # Генерируем случайную унитарную матрицу
                U = unitary_group.rvs(m)
                
                # Создаём входное состояние
                input_state = {}
                fock_state = [1] * n + [0] * (m - n)
                input_state[tuple(fock_state)] = 1.0
                
                # Ищем минимальный N_set для достижения P_success >= 0.95
                N_set_candidates = np.arange(10, 500, 10)
                found = False
                
                for N_set in N_set_candidates:
                    success_count = 0
                    
                    for _ in range(20):  # Небольшое количество повторений для скорости
                        # Генерируем выборку от бозонного сэмплера
                        net, D = prepare_bsnet_from_unitary(U)
                        output = net.apply(input_state)
                        sampled_outputs = sample_from_distribution(output, num_samples=N_set)
                        
                        # Применяем тест
                        input_modes_S = get_input_modes_from_state(input_state)
                        threshold = (n**n) / (m**n)
                        votes_BS = 0
                        
                        for output_state_tuple in sampled_outputs:
                            output_modes_T = get_output_modes_from_state(output_state_tuple)
                            if len(output_modes_T) != n:
                                continue
                            A = create_submatrix_A(U, input_modes_S, output_modes_T)
                            P = compute_P_estimate(A)
                            if P > threshold:
                                votes_BS += 1
                        
                        if votes_BS > N_set / 2:
                            success_count += 1
                    
                    if success_count / 20 >= 0.95:
                        N_min_list.append(N_set)
                        found = True
                        break
                
                if not found:
                    N_min_list.append(500)  # Максимальное значение
            
            results[n]['m'].append(m)
            results[n]['N_min'].append(np.mean(N_min_list))
    
    # Построение графика
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    markers = ['o', 'D', 's', '*']
    colors = ['blue', 'red', 'black', 'green']
    
    for idx, n in enumerate(n_values):
        if len(results[n]['m']) > 0:
            ax.plot(results[n]['m'], results[n]['N_min'], 
                   marker=markers[idx], color=colors[idx], 
                   markersize=8, linewidth=2, label=f'n = {n}')
    
    ax.set_xlabel('m (Number of modes)', fontsize=12)
    ax.set_ylabel('N_min (Minimum number of samples)', fontsize=12)
    ax.set_yscale('log')
    ax.set_title('Minimum data set size for 95% success probability', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, which='both')
    ax.legend(fontsize=11)
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'figure2_Nmin_vs_m.pdf', dpi=300, bbox_inches='tight')
    print("\nГрафик сохранен: figure2_Nmin_vs_m.pdf")
    plt.close()


def figure3_plot_a_c(mode_configs):
    """
    Создаёт графики Figure 3 a-c: Сравнение экспериментальных и теоретических вероятностей.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for idx, config in enumerate(mode_configs):
        ax = axes[idx]
        m = config['m']
        n = config['n']
        input_modes = config.get('input_modes', list(range(n)))
        
        # Создаём входное состояние
        input_state = {}
        fock_state = [0] * m
        for mode in input_modes:
            fock_state[mode] = 1
        input_state[tuple(fock_state)] = 1.0
        
        # Генерируем случайную унитарную матрицу
        U = unitary_group.rvs(m)
        
        # Вычисляем теоретическое распределение
        net, D = prepare_bsnet_from_unitary(U)
        output = net.apply(input_state)
        
        # Преобразуем в вероятности
        theoretical_probs = {state: abs(amp)**2 for state, amp in output.items()}
        total = sum(theoretical_probs.values())
        theoretical_probs = {k: v / total for k, v in theoretical_probs.items()}
        
        # "Экспериментальные" данные (сэмплируем из теоретического распределения)
        num_experimental_samples = 10000
        sampled_outputs = sample_from_distribution(output, num_samples=num_experimental_samples)
        empirical_dist = Counter(sampled_outputs)
        experimental_probs = {state: count / num_experimental_samples 
                            for state, count in empirical_dist.items()}
        
        # Сортируем состояния по вероятности
        sorted_states = sorted(theoretical_probs.items(), key=lambda x: x[1], reverse=True)
        
        # Ограничиваем количество состояний для визуализации
        max_states = min(30, len(sorted_states))
        sorted_states = sorted_states[:max_states]
        
        x_pos = np.arange(len(sorted_states))
        
        # Экспериментальные вероятности (вверх, синие)
        exp_probs = [experimental_probs.get(state, 0) for state, _ in sorted_states]
        theo_probs = [theoretical_probs[state] for state, _ in sorted_states]
        
        # Ошибки (приблизительно, на основе пуассоновской статистики)
        errors = [np.sqrt(p * (1 - p) / num_experimental_samples) for p in exp_probs]
        
        # Столбцы для экспериментальных данных (вверх)
        bars1 = ax.bar(x_pos, exp_probs, width=0.6, alpha=0.7, color='lightblue', 
                      edgecolor='darkblue', linewidth=1, label='Experimental')
        
        # Столбцы для теоретических данных (вниз, отрицательные)
        bars2 = ax.bar(x_pos, [-p for p in theo_probs], width=0.6, alpha=0.7, 
                      color='orange', edgecolor='darkorange', linewidth=1, label='Theoretical')
        
        # Ошибки для экспериментальных данных
        ax.errorbar(x_pos, exp_probs, yerr=errors, fmt='none', color='darkblue', 
                   capsize=3, capthick=1, alpha=0.6)
        
        ax.set_xlabel('Output modes', fontsize=11)
        ax.set_ylabel('P_out', fontsize=11)
        ax.set_title(f'{m}-mode interferometer\nInput modes: {input_modes}', 
                    fontsize=11, fontweight='bold')
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax.set_xticks(x_pos[::max(1, len(x_pos)//10)])
        ax.set_xticklabels([str(state) for state, _ in sorted_states[::max(1, len(x_pos)//10)]], 
                          rotation=45, ha='right', fontsize=8)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'figure3_probability_comparison.pdf', dpi=300, bbox_inches='tight')
    print("\nГрафик сохранен: figure3_probability_comparison.pdf")
    plt.close()


def figure3_plot_d_g(mode_configs, num_matrices=50):
    """
    Создаёт графики Figure 3 d-g: Тест Ааронсона-Архипова - накопительный счётчик C.
    Усреднение по нескольким унитарным матрицам.
    
    Args:
        mode_configs: список конфигураций интерферометров
        num_matrices: количество унитарных матриц для усреднения (по умолчанию 50)
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, config in enumerate(mode_configs):
        ax = axes[idx]
        m = config['m']
        n = config['n']
        input_modes = config.get('input_modes', list(range(n)))
        
        print(f"\n{m}-mode interferometer: усреднение по {num_matrices} матрицам...")
        
        # Создаём входное состояние
        input_state = {}
        fock_state = [0] * m
        for mode in input_modes:
            fock_state[mode] = 1
        input_state[tuple(fock_state)] = 1.0
        
        # Параметры
        input_modes_S = get_input_modes_from_state(input_state)
        threshold = (n**n) / (m**n)
        
        # Для бозонного сэмплера
        max_samples = 2000 if m >= 9 else 800
        num_samples = min(max_samples, 2000)
        
        # Списки для хранения C для всех матриц
        all_C_boson = []
        all_C_uniform = []
        
        # Усреднение по нескольким матрицам
        for matrix_idx in tqdm(range(num_matrices), desc=f"  Матрицы ({m}-mode)", leave=False):
            # Генерируем случайную унитарную матрицу
            U = unitary_group.rvs(m)
            
            # Вычисляем распределение для бозонного сэмплера
            net, D = prepare_bsnet_from_unitary(U)
            output = net.apply(input_state)
            sampled_outputs_boson = sample_from_distribution(output, num_samples=num_samples)
            
            # Для равномерного сэмплера
            sampled_outputs_uniform = generate_uniform_samples(m, n, num_samples)
            
            # Вычисляем накопительный счётчик C
            def compute_C(sampled_outputs, U_matrix):
                C_values = [0]
                for output_state_tuple in sampled_outputs:
                    output_modes_T = get_output_modes_from_state(output_state_tuple)
                    if len(output_modes_T) != n:
                        continue
                    
                    A = create_submatrix_A(U_matrix, input_modes_S, output_modes_T)
                    P = compute_P_estimate(A)
                    
                    if P > threshold:
                        C_values.append(C_values[-1] + 1)
                    else:
                        C_values.append(C_values[-1] - 1)
                
                return C_values
            
            C_boson = compute_C(sampled_outputs_boson, U)
            C_uniform = compute_C(sampled_outputs_uniform, U)
            
            all_C_boson.append(C_boson)
            all_C_uniform.append(C_uniform)
        
        # Находим максимальную длину для выравнивания
        max_len_boson = max(len(C) for C in all_C_boson) if all_C_boson else 0
        max_len_uniform = max(len(C) for C in all_C_uniform) if all_C_uniform else 0
        
        # Выравниваем все массивы до одинаковой длины (дополняем последним значением)
        aligned_C_boson = []
        aligned_C_uniform = []
        
        for C in all_C_boson:
            if len(C) < max_len_boson:
                C_extended = list(C) + [C[-1]] * (max_len_boson - len(C))
            else:
                C_extended = C
            aligned_C_boson.append(C_extended)
        
        for C in all_C_uniform:
            if len(C) < max_len_uniform:
                C_extended = list(C) + [C[-1]] * (max_len_uniform - len(C))
            else:
                C_extended = C
            aligned_C_uniform.append(C_extended)
        
        # Усредняем и вычисляем 90% доверительный интервал (5-й и 95-й перцентили)
        mean_C_boson = np.mean(aligned_C_boson, axis=0)
        percentile_5_boson = np.percentile(aligned_C_boson, 5, axis=0)
        percentile_95_boson = np.percentile(aligned_C_boson, 95, axis=0)
        
        mean_C_uniform = np.mean(aligned_C_uniform, axis=0)
        percentile_5_uniform = np.percentile(aligned_C_uniform, 5, axis=0)
        percentile_95_uniform = np.percentile(aligned_C_uniform, 95, axis=0)
        
        N_set_boson = np.arange(len(mean_C_boson))
        N_set_uniform = np.arange(len(mean_C_uniform))
        
        # График с затенёнными областями (90% доверительный интервал)
        # Синяя область для бозонного сэмплера
        ax.fill_between(N_set_boson, 
                        percentile_5_boson,
                        percentile_95_boson,
                        alpha=0.3, color='blue', label='Boson sampler (90% CI)')
        ax.plot(N_set_boson, mean_C_boson, 'o-', color='blue', markersize=3, 
               linewidth=1.5, label='Boson sampler', alpha=0.8)
        
        # Зелёная область для равномерного сэмплера
        ax.fill_between(N_set_uniform,
                        percentile_5_uniform,
                        percentile_95_uniform,
                        alpha=0.3, color='green', label='Uniform sampler (90% CI)')
        ax.plot(N_set_uniform, mean_C_uniform, 's-', color='green', markersize=3,
               linewidth=1.5, label='Uniform sampler', alpha=0.8)
        
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax.set_xlabel('N_set', fontsize=11)
        ax.set_ylabel('C', fontsize=11)
        ax.set_title(f'{m}-mode interferometer', fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)
    
    # Убираем оси у пустого 4-го subplot
    if len(mode_configs) < 4:
        ax_empty = axes[3]
        ax_empty.axis('off')
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'figure3_aaronson_arkhipov_test.pdf', dpi=300, bbox_inches='tight')
    print("\nГрафик сохранен: figure3_aaronson_arkhipov_test.pdf")
    plt.close()


def figure4_plot_a_c(mode_configs, num_matrices=50):
    """
    Создаёт графики Figure 4 a-c: Дискриминация между неразличимыми и различимыми фотонами.
    Усреднение по нескольким унитарным матрицам.
    
    Args:
        mode_configs: список конфигураций интерферометров
        num_matrices: количество унитарных матриц для усреднения (по умолчанию 50)
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for idx, config in enumerate(mode_configs):
        ax = axes[idx]
        m = config['m']
        n = config['n']
        input_modes = config.get('input_modes', list(range(n)))
        k1, k2 = 0.6, 1.5
        
        print(f"\n{m}-mode interferometer: усреднение по {num_matrices} матрицам...")
        
        # Создаём входное состояние
        input_state = {}
        fock_state = [0] * m
        for mode in input_modes:
            fock_state[mode] = 1
        input_state[tuple(fock_state)] = 1.0
        
        input_modes_S = get_input_modes_from_state(input_state)
        
        # Списки для хранения D для всех матриц
        all_D_indist = []
        all_D_dist = []
        
        num_samples = 2000
        
        # Усреднение по нескольким матрицам
        for matrix_idx in tqdm(range(num_matrices), desc=f"  Матрицы ({m}-mode)", leave=False):
            # Генерируем случайную унитарную матрицу
            U = unitary_group.rvs(m)
            
            # Вычисляем распределение для неразличимых фотонов
            net, D = prepare_bsnet_from_unitary(U)
            output_indist = net.apply(input_state)
            
            # Вычисляем распределение для различимых фотонов
            # Для различимых фотонов вероятность = Per(|A|²)
            from itertools import combinations_with_replacement
            all_output_states = []
            for indices in combinations_with_replacement(range(m), n):
                state = [0] * m
                for idx in indices:
                    state[idx] += 1
                all_output_states.append(tuple(state))
            
            # Вычисляем вероятности для различимых фотонов
            output_dist = {}
            for output_state_tuple in all_output_states:
                output_modes_T = get_output_modes_from_state(output_state_tuple)
                if len(output_modes_T) != n:
                    continue
                
                A = create_submatrix_A(U, input_modes_S, output_modes_T)
                # Для различимых: p = Per(|A|²)
                A_squared = np.abs(A)**2
                p_dist = abs(ryser_permanent(A_squared))  # Используем abs
                
                if p_dist > 0:
                    output_dist[output_state_tuple] = p_dist
            
            # Нормируем
            total_dist = sum(output_dist.values())
            if total_dist > 0:
                output_dist = {k: v / total_dist for k, v in output_dist.items()}
            else:
                continue  # Пропускаем эту матрицу, если распределение пустое
            
            # Неразличимые фотоны
            sampled_outputs_indist = sample_from_distribution(output_indist, num_samples=num_samples)
            
            # Различимые фотоны
            output_dist_amplitudes = {state: np.sqrt(prob) for state, prob in output_dist.items()}
            sampled_outputs_dist = sample_from_distribution(output_dist_amplitudes, num_samples=num_samples)
            
            # Вычисляем накопительный счётчик D
            def compute_D(sampled_outputs, U_matrix):
                D_values = [0]
                for output_state_tuple in sampled_outputs:
                    output_modes_T = get_output_modes_from_state(output_state_tuple)
                    if len(output_modes_T) != n:
                        continue
                    
                    A = create_submatrix_A(U_matrix, input_modes_S, output_modes_T)
                    R = compute_likelihood_ratio(A)
                    
                    if R >= k2:
                        D_values.append(D_values[-1] + 2)
                    elif k1 <= R < k2:
                        D_values.append(D_values[-1] + 1)
                    elif 1/k1 <= R <= k1:
                        D_values.append(D_values[-1])
                    elif 1/k2 < R <= 1/k1:
                        D_values.append(D_values[-1] - 1)
                    else:
                        D_values.append(D_values[-1] - 2)
                
                return D_values
            
            D_indist = compute_D(sampled_outputs_indist, U)
            D_dist = compute_D(sampled_outputs_dist, U)
            
            all_D_indist.append(D_indist)
            all_D_dist.append(D_dist)
        
        # Находим максимальную длину для выравнивания
        max_len_indist = max(len(D) for D in all_D_indist) if all_D_indist else 0
        max_len_dist = max(len(D) for D in all_D_dist) if all_D_dist else 0
        
        # Выравниваем все массивы до одинаковой длины
        aligned_D_indist = []
        aligned_D_dist = []
        
        for D in all_D_indist:
            if len(D) < max_len_indist:
                D_extended = list(D) + [D[-1]] * (max_len_indist - len(D))
            else:
                D_extended = D
            aligned_D_indist.append(D_extended)
        
        for D in all_D_dist:
            if len(D) < max_len_dist:
                D_extended = list(D) + [D[-1]] * (max_len_dist - len(D))
            else:
                D_extended = D
            aligned_D_dist.append(D_extended)
        
        # Усредняем и вычисляем 90% доверительный интервал (5-й и 95-й перцентили)
        mean_D_indist = np.mean(aligned_D_indist, axis=0)
        percentile_5_indist = np.percentile(aligned_D_indist, 5, axis=0)
        percentile_95_indist = np.percentile(aligned_D_indist, 95, axis=0)
        
        mean_D_dist = np.mean(aligned_D_dist, axis=0)
        percentile_5_dist = np.percentile(aligned_D_dist, 5, axis=0)
        percentile_95_dist = np.percentile(aligned_D_dist, 95, axis=0)
        
        # Убеждаемся, что массивы имеют одинаковую длину
        min_len = min(len(mean_D_indist), len(mean_D_dist))
        mean_D_indist = mean_D_indist[:min_len]
        percentile_5_indist = percentile_5_indist[:min_len]
        percentile_95_indist = percentile_95_indist[:min_len]
        mean_D_dist = mean_D_dist[:min_len]
        percentile_5_dist = percentile_5_dist[:min_len]
        percentile_95_dist = percentile_95_dist[:min_len]
        
        N_set = np.arange(min_len)
        
        # График с затенёнными областями (90% доверительный интервал)
        # Синяя область для неразличимых фотонов
        ax.fill_between(N_set,
                        percentile_5_indist,
                        percentile_95_indist,
                        alpha=0.3, color='blue', label='Indistinguishable (90% CI)')
        ax.plot(N_set, mean_D_indist, 'o-', color='blue', markersize=3,
               linewidth=1.5, label='Boson sampler (indistinguishable)', alpha=0.8)
        
        # Красная область для различимых фотонов
        ax.fill_between(N_set,
                        percentile_5_dist,
                        percentile_95_dist,
                        alpha=0.3, color='red', label='Distinguishable (90% CI)')
        ax.plot(N_set, mean_D_dist, 's-', color='red', markersize=3,
               linewidth=1.5, label='Distinguishable sampler', alpha=0.8)
        
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax.set_xlabel('N_set', fontsize=11)
        ax.set_ylabel('D', fontsize=11)
        ax.set_title(f'{m}-mode interferometer\nInput modes: {input_modes}', 
                    fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'figure4_likelihood_ratio_test.pdf', dpi=300, bbox_inches='tight')
    print("\nГрафик сохранен: figure4_likelihood_ratio_test.pdf")
    plt.close()


def figure4_plot_d():
    """
    Создаёт график Figure 4 d: N_min vs m для теста отношения правдоподобия.
    """
    print(f"\n{'='*70}")
    print("Генерация Figure 4d: N_min vs m (Likelihood Ratio Test)")
    print(f"{'='*70}")
    
    m_values = np.arange(10, 41, 5)
    n_values = [3, 4, 5, 6]
    num_trials = 50
    k1, k2 = 0.9, 1.5
    
    results = {n: {'m': [], 'N_min': []} for n in n_values}
    
    for n in n_values:
        print(f"\nОбработка n={n}...")
        for m in tqdm(m_values, desc=f"n={n}"):
            if m < n:
                continue
            
            N_min_list = []
            
            for trial in range(num_trials):
                U = unitary_group.rvs(m)
                input_state = {}
                fock_state = [1] * n + [0] * (m - n)
                input_state[tuple(fock_state)] = 1.0
                
                net, D = prepare_bsnet_from_unitary(U)
                output = net.apply(input_state)
                input_modes_S = get_input_modes_from_state(input_state)
                
                N_set_candidates = np.arange(20, 100, 5)
                found = False
                
                for N_set in N_set_candidates:
                    success_count = 0
                    
                    for _ in range(20):
                        sampled_outputs = sample_from_distribution(output, num_samples=N_set)
                        D_final = 0
                        
                        for output_state_tuple in sampled_outputs:
                            output_modes_T = get_output_modes_from_state(output_state_tuple)
                            if len(output_modes_T) != n:
                                continue
                            A = create_submatrix_A(U, input_modes_S, output_modes_T)
                            R = compute_likelihood_ratio(A)
                            
                            if R >= k2:
                                D_final += 2
                            elif k1 <= R < k2:
                                D_final += 1
                            elif 1/k2 < R <= 1/k1:
                                D_final -= 1
                            elif R <= 1/k2:
                                D_final -= 2
                        
                        if D_final > 0:
                            success_count += 1
                    
                    if success_count / 20 >= 0.95:
                        N_min_list.append(N_set)
                        found = True
                        break
                
                if not found:
                    N_min_list.append(100)
            
            results[n]['m'].append(m)
            results[n]['N_min'].append(np.mean(N_min_list))
    
    # Построение графика
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    markers = ['o', 'D', 's', '*']
    colors = ['blue', 'red', 'black', 'green']
    
    for idx, n in enumerate(n_values):
        if len(results[n]['m']) > 0:
            ax.plot(results[n]['m'], results[n]['N_min'],
                   marker=markers[idx], color=colors[idx],
                   markersize=8, linewidth=2, label=f'n = {n}')
    
    ax.set_xlabel('m (Number of modes)', fontsize=12)
    ax.set_ylabel('N_min', fontsize=12)
    ax.set_title('Minimum set size for likelihood ratio test (95% success)', 
                fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=11)
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'figure4_Nmin_likelihood_ratio.pdf', dpi=300, bbox_inches='tight')
    print("\nГрафик сохранен: figure4_Nmin_likelihood_ratio.pdf")
    plt.close()


if __name__ == '__main__':
    import sys
    
    np.random.seed(42)
    
    # Конфигурации для разных размеров интерферометров
    mode_configs = [
        {'m': 7, 'n': 3, 'input_modes': [2, 3, 4]},   # 7-mode, modes (3,4,5) в 0-indexed
        {'m': 9, 'n': 3, 'input_modes': [3, 4, 5]},   # 9-mode, modes (4,5,6)
        {'m': 13, 'n': 3, 'input_modes': [5, 6, 7]},  # 13-mode, modes (6,7,8)
    ]
    
    # Определяем, какие графики генерировать
    if len(sys.argv) > 1:
        figure_to_generate = sys.argv[1]
    else:
        figure_to_generate = 'all'
    
    print("Генерация графиков в стиле статьи Spagnolo et al. 2014")
    print("="*70)
    print(f"Генерация: {figure_to_generate}")
    print("="*70)
    
    if figure_to_generate in ['all', 'figure2', '2']:
        # Figure 2
        print("\n1. Генерация Figure 2a-d (Validation test)...")
        figure2_configs = [
            {'m': 5, 'n': 2, 'input_modes': [0, 1]},
            {'m': 7, 'n': 3, 'input_modes': [2, 3, 4]},
            {'m': 9, 'n': 3, 'input_modes': [3, 4, 5]},
            {'m': 13, 'n': 3, 'input_modes': [5, 6, 7]},
        ]
        figure2_plot_a_d(figure2_configs, num_trials=300)  # Увеличено для стабильности
        
        print("\n2. Генерация Figure 2e (N_min vs m)...")
        print("   (Это может занять много времени...)")
        # figure2_plot_e()  # Закомментировано, так как очень долго
    
    if figure_to_generate in ['all', 'figure3', '3']:
        # Figure 3
        print("\n3. Генерация Figure 3a-c (Probability comparison)...")
        figure3_plot_a_c(mode_configs)
        
        print("\n4. Генерация Figure 3d-g (Aaronson-Arkhipov test)...")
        figure3_plot_d_g(mode_configs)
    
    if figure_to_generate in ['all', 'figure4', '4']:
        # Figure 4
        print("\n5. Генерация Figure 4a-c (Likelihood ratio test)...")
        figure4_plot_a_c(mode_configs)
        
        print("\n6. Генерация Figure 4d (N_min for likelihood ratio)...")
        print("   (Это может занять много времени...)")
        # figure4_plot_d()  # Закомментировано, так как очень долго
    
    print("\n" + "="*70)
    print("ГРАФИКИ СОЗДАНЫ")
    print("="*70)
    print("\nИспользование:")
    print("  python generate_article_plots.py all      - все графики")
    print("  python generate_article_plots.py figure2   - только Figure 2")
    print("  python generate_article_plots.py figure3   - только Figure 3")
    print("  python generate_article_plots.py figure4   - только Figure 4")

