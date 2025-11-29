import numpy as np
from math import factorial, sqrt
from itertools import product, combinations_with_replacement

# --------------------------------------------------------------------------
# I. ФУНКЦИИ ДЛЯ ПЕРМАНЕНТА (PERMANENT FUNCTIONS)
# --------------------------------------------------------------------------

def ryser_permanent(M: np.ndarray) -> complex:
    """
    Вычисляет перманент квадратной матрицы M с помощью алгоритма Райзера.
    Сложность: O(N * 2^N)
    """
    n = M.shape[0]
    if n == 0:
        return 1.0 + 0j
    
    # Алгоритм Райзера: per(M) = sum_{S subset {1..n}} (-1)^|S| * product_i sum_j M_ij
    
    # 1. Сначала вычисляем сумму элементов в столбцах матрицы M.
    # column_sums[j] = sum_i M[i, j]
    column_sums = np.sum(M, axis=0) # [N]
    
    # 2. Инициализируем сумму.
    perm_sum = 0.0 + 0j

    # 3. Итерируемся по всем подмножествам строк (или, что эквивалентно, по битовым маскам)
    #    от 0 до 2^n - 1. Каждая маска соответствует выбору столбцов.
    for i in range(1 << n):
        # i - битовая маска, представляющая подмножество столбцов S

        # Определяем знак (-1)^|S| и текущую сумму для произведения
        subset_sum = 0.0 + 0j
        num_set_bits = 0 # |S| - мощность подмножества S
        
        # Строка sub_M - это сумма строк A[i, :] для i in S.
        # В данном случае, проще работать со столбцами.
        
        # Вычисляем сумму элементов M[row, j] для всех j, не входящих в подмножество.
        # Это эквивалентно суммированию столбцов M[row, j] для j, входящих в S,
        # и вычитанию этой суммы из column_sums[row].
        
        current_column_sum = np.copy(column_sums)

        # Вычисляем (-1)^|S| * product_row (sum_{j not in S} M[row, j])
        # Или, более эффективно (формула Райзера):
        # per(A) = sum_{S subset {1..n}} (-1)^|S| * product_{i=1}^n (sum_{j in S} A_{ij})
        
        # Оптимизированный подход: вычисляем сумму элементов строк для подмножества столбцов
        # product_term = product_{i=1}^n (sum_{j with bit i set} M[i, j])
        
        subset_column_sum = 0.0 + 0j
        
        # Определяем, какие столбцы выбраны (т.е., где бит i установлен)
        for j in range(n):
            if (i >> j) & 1:
                # Столбец j находится в подмножестве S
                subset_column_sum += M[:, j] # Вектор-столбец. Суммируем их.
                num_set_bits += 1

        # Вычисляем произведение элементов вектора subset_column_sum
        product_term = np.prod(subset_column_sum)
        
        # Вычисляем (-1)^|S|
        sign = 1 if num_set_bits % 2 == 0 else -1

        perm_sum += sign * product_term

    return perm_sum

def create_permanent_matrix(A: np.ndarray, omega_prime: tuple, omega: tuple) -> np.ndarray:
    """
    Создает матрицу M[omega'|omega] для вычисления перманента.
    
    Аргументы:
    A (np.ndarray): Исходная унитарная матрица (N_modes x N_modes).
    omega_prime (tuple): Последовательность индексов строк (1^m1, 2^m2, ...).
    omega (tuple): Последовательность индексов столбцов (1^n1, 2^n2, ...).
    
    Возвращает:
    np.ndarray: Матрица M размером (N_photons x N_photons).
    """
    N_photons = len(omega)
    M = np.empty((N_photons, N_photons), dtype=complex)
    
    # Заполнение матрицы M: M[i, j] = A[omega_prime[i] - 1, omega[j] - 1]
    # Индексы в omega/omega_prime начинаются с 1, в Python - с 0.
    
    for row_idx in range(N_photons):
        row_source = omega_prime[row_idx] - 1
        for col_idx in range(N_photons):
            col_source = omega[col_idx] - 1
            M[row_idx, col_idx] = A[row_source, col_source]
            
    return M

# --------------------------------------------------------------------------
# II. ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ (HELPER FUNCTIONS)
# --------------------------------------------------------------------------

def get_omega_sequence(photon_numbers: tuple) -> tuple:
    """
    Преобразует кортеж чисел фотонов (n1, n2, ...) в последовательность индексов омега.
    Пример: (2, 1, 0, 1) -> (1, 1, 2, 4)
    """
    omega = []
    for mode_idx, n_i in enumerate(photon_numbers):
        # mode_idx + 1 - это индекс моды (1, 2, 3, ...)
        omega.extend([mode_idx + 1] * n_i)
    return tuple(omega)

def generate_fock_states(total_n: int, n_modes: int) -> list:
    """
    Генерирует все возможные кортежи (m1, ..., mN) так, что sum(mi) = total_n.
    """
    # Используем combinations_with_replacement для генерации
    # N_photons "размещений" среди N_modes.
    indices = combinations_with_replacement(range(n_modes), total_n)
    
    fock_vectors = []
    for indices_tuple in indices:
        m_vector = [0] * n_modes
        for index in indices_tuple:
            m_vector[index] += 1
        fock_vectors.append(tuple(m_vector))
        
    return fock_vectors

def get_norm_factor(photon_numbers: tuple) -> float:
    """
    Вычисляет нормировочный множитель 1 / sqrt(prod(n_i!)).
    """
    norm_factor = 1.0
    for n_i in photon_numbers:
        norm_factor *= factorial(n_i)
    return 1.0 / sqrt(norm_factor)

# --------------------------------------------------------------------------
# III. ОСНОВНАЯ ФУНКЦИЯ (MAIN FUNCTION)
# --------------------------------------------------------------------------

def transform_fock_superposition(state_in: dict, A: np.ndarray) -> dict:
    """
    Применяет унитарное преобразование A к суперпозиции состояний Фока.
    
    Аргументы:
    state_in (dict): Входное состояние {(n1, ..., nN): amplitude, ...}.
    A (np.ndarray): Унитарная матрица преобразования (N_modes x N_modes).
    
    Возвращает:
    dict: Выходное состояние {(m1, ..., mN): new_amplitude, ...}.
    """
    if not state_in:
        return {}
    
    # Определяем основные параметры сети из первого входного состояния
    first_n_vector = next(iter(state_in.keys()))
    N_modes = len(first_n_vector)
    N_photons = sum(first_n_vector)
    
    if A.shape != (N_modes, N_modes):
        raise ValueError("Размер матрицы A не соответствует числу мод в состоянии.")
        
    # Генерируем все возможные выходные состояния |m>
    all_m_vectors = generate_fock_states(N_photons, N_modes)
    
    state_out = {}
    
    # C_m = Sum_n C_n * <m|U|n>
    for m_vector in all_m_vectors:
        # m_vector = (m1, m2, ..., mN) - конечное распределение фотонов
        
        # 1. Вычисляем последовательность omega' и норму для выходного состояния
        omega_prime = get_omega_sequence(m_vector) # (1^m1, 2^m2, ...)
        norm_m = get_norm_factor(m_vector) # (prod(mj!))^(-1/2) [cite: 97]
        
        output_amp_m = 0.0 + 0j # C_m
        
        # 2. Итерация по всем входным состояниям |n> в суперпозиции
        for n_vector, C_n in state_in.items():
            # n_vector = (n1, n2, ..., nN) - входное распределение фотонов
            
            # Проверка, что входное состояние имеет то же число фотонов
            if sum(n_vector) != N_photons:
                 raise ValueError("Все состояния в суперпозиции должны иметь одинаковое общее число фотонов.")
            
            # Вычисляем последовательность omega и норму для входного состояния
            omega = get_omega_sequence(n_vector) # (1^n1, 2^n2, ...) [cite: 98]
            norm_n = get_norm_factor(n_vector) # (prod(ni!))^(-1/2) [cite: 97]

            # 3. Создание и вычисление перманента M[omega'|omega]
            M = create_permanent_matrix(A, omega_prime, omega)
            
            # <m|U|n> = norm_m * norm_n * per(M) [cite: 97, 102]
            matrix_element = norm_m * norm_n * ryser_permanent(M)
            
            # 4. Сложение вклада: C_m += C_n * <m|U|n>
            output_amp_m += C_n * matrix_element

        # 5. Сохранение выходной амплитуды
        # Используем небольшой допуск для избежания сохранения чистого шума
        if abs(output_amp_m) > 1e-9:
            state_out[m_vector] = output_amp_m
            
    return state_out

# --------------------------------------------------------------------------
# IV. ПРИМЕР ИСПОЛЬЗОВАНИЯ (USAGE EXAMPLE)
# --------------------------------------------------------------------------

if __name__ == '__main__':
    A = np.eye(3)

    N_modes = 3
    N_photons = 2
    
    state_in = {
        (1, 1, 0): 1.0 + 0j
    }

    state_out = transform_fock_superposition(state_in, A)
    
    print(state_out)
