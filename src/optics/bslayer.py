import numpy as np
from math import sqrt, factorial
from scipy.special import comb
from collections import defaultdict
import cmath
from itertools import product
from typing import Dict, Tuple, List, Union
# Убедитесь, что bs.py находится в том же каталоге
from .bs import BeamSplitter


class BSLayer:
    """
    Слой светоделителей в фотонной сети.
    Применяет светоделители к парам мод входного состояния Фока, 
    корректно обрабатывая связанные пропущенные моды, 
    с сохранением когерентности входной суперпозиции.
    """
    
    def __init__(self, beamsplitters: List[BeamSplitter], skip_first: bool = False):
        self.beamsplitters = beamsplitters
        self.skip_first = skip_first

    def _get_mode_indices(self, num_modes: int) -> Tuple[List[Union[Tuple[int, int], Tuple[int, ...]]], List[Tuple[int, int]]]:
        """
        Определяет индексы для всех блоков (BS-пары и Skip-моды) в правильном порядке.
        
        Возвращает: (all_indices, bs_mode_indices)
        """
        if num_modes == 0:
            return [], []
            
        start_idx = 1 if self.skip_first else 0
        bs_mode_indices = []
        for i in range(start_idx, num_modes - 1, 2):
            bs_mode_indices.append((i, i + 1))
            
        skip_indices = []
        
        # Первая пропущенная мода
        if self.skip_first:
            skip_indices.append(0)
        
        # Последняя мода, если она пропущена
        last_mode_idx = num_modes - 1
        if (num_modes > 0) and (last_mode_idx % 2 == start_idx % 2) and last_mode_idx >= 0:
            # Проверяем, что последняя мода не была последней в BS-паре
            if not bs_mode_indices or bs_mode_indices[-1][-1] != last_mode_idx:
                 skip_indices.append(last_mode_idx)
        
        # Формирование списка всех блоков в правильном порядке
        all_indices: List[Union[Tuple[int, int], Tuple[int, ...]]] = []
        
        # Индекс, до которого нужно отслеживать Skip-моды в цикле
        next_expected_index = 0
        
        # Добавляем Skip-моды, которые идут до первого BS
        if self.skip_first:
            all_indices.append(tuple([0]))
            next_expected_index = 1
            
        # Добавляем BS-блоки, чередуя с возможными одиночными Skip-модами (на конце)
        for bs_pair in bs_mode_indices:
            # Если между BS-блоками (чего не должно быть при стандартной архитектуре)
            # или если есть пропущенные моды, которые не являются 0 или num_modes-1
            # (этот случай не обрабатывается, предполагаем стандартную сетку)
            
            all_indices.append(bs_pair)
            next_expected_index = bs_pair[-1] + 1

        # Добавляем Skip-моду, если она последняя (нечетное число мод)
        if num_modes > 0 and next_expected_index == num_modes - 1:
            all_indices.append(tuple([num_modes - 1]))
            
        return all_indices, bs_mode_indices

    
    def _apply_fock_state_to_blocks(self, fock_state_tuple: Tuple[int, ...]) -> List[Dict[Tuple[int, ...], complex]]:
        """
        Применяет преобразование к отдельным блокам (BS или Skip) для ОДНОГО входного Фоковского состояния.

        Возвращает: Список словарей, где каждый словарь — это выходное состояние блока (BS или Skip).
        """
        num_modes = len(fock_state_tuple)
        all_indices, bs_mode_indices = self._get_mode_indices(num_modes)
        
        block_outputs: List[Dict[Tuple[int, ...], complex]] = []
        bs_counter = 0

        for indices in all_indices:
            input_key = tuple(fock_state_tuple[idx] for idx in indices)
            
            is_bs_block = len(indices) == 2 and indices in bs_mode_indices
            
            # Входное состояние для блока (всегда одна компонента с амплитудой 1.0)
            block_input = {input_key: 1.0 + 0j}

            if is_bs_block:
                # 1. Применяем Светоделитель
                if bs_counter >= len(self.beamsplitters):
                     raise IndexError("Не хватает BeamSplitter'ов в списке 'beamsplitters'.")
                bs = self.beamsplitters[bs_counter]
                output_bs = bs.apply(block_input)
                block_outputs.append(output_bs)
                bs_counter += 1
            else:
                # 2. Пропущенный блок (Skip): состояние не меняется
                block_outputs.append(block_input)
        
        return block_outputs
        
    def _combine_output(self, outputs: List[Dict[Tuple[int, ...], complex]], all_indices: List[Union[Tuple[int, int], Tuple[int, ...]]], initial_amp: complex) -> Dict[Tuple[int, ...], complex]:
        """
        Объединяет выходные состояния блоков и масштабирует на общую входную амплитуду.
        """
        combined_output: Dict[Tuple[int, ...], complex] = defaultdict(complex)
        
        # Определяем общее количество мод на выходе
        num_modes = max(idx for indices_tuple in all_indices for idx in indices_tuple) + 1
        
        output_lists: List[List[Tuple[Tuple[int, ...], complex]]] = [list(out.items()) for out in outputs]
        
        # Вычисляем Декартово произведение (когерентное произведение)
        for combination in product(*output_lists):
            
            final_state_list = [0] * num_modes
            final_amplitude = initial_amp # Начинаем с входной амплитуды
            
            # Собираем конечный вектор состояния и вычисляем общую амплитуду
            for i, (state_tuple, amp) in enumerate(combination):
                
                final_amplitude *= amp # Умножаем на амплитуду каждого блока
                indices = all_indices[i]
                
                for j, idx in enumerate(indices):
                    final_state_list[idx] = state_tuple[j]

            final_state_tuple = tuple(final_state_list)
            combined_output[final_state_tuple] += final_amplitude
            
        return combined_output

    def apply(self, input_state: Dict[Tuple[int, ...], complex]) -> Dict[Tuple[int, ...], complex]:
        """
        Применяет светоделители к входному состоянию (суперпозиции Фоковских состояний).
        Ключевой принцип: |Psi_{out}> = sum_k alpha_k U_{Layer} |n_k>
        """
        if not input_state:
            return {}
            
        final_output: Dict[Tuple[int, ...], complex] = defaultdict(complex)
        
        # 1. Проверка размера модового пространства
        num_modes = len(next(iter(input_state.keys())))
        all_indices, bs_mode_indices = self._get_mode_indices(num_modes)
            
        if len(bs_mode_indices) != len(self.beamsplitters):
            raise ValueError(
                f"Неверное количество светоделителей ({len(self.beamsplitters)}) "
                f"для {num_modes} мод при skip_first={self.skip_first}. Ожидалось {len(bs_mode_indices)} BS."
            )

        # 2. Итерация по каждой компоненте входной суперпозиции
        for fock_state_tuple, initial_amp in input_state.items():
            
            # 2a. Применяем преобразование BS/Skip к ОДНОМУ Фоковскому состоянию
            block_outputs = self._apply_fock_state_to_blocks(fock_state_tuple)
            
            # 2b. Объединяем выходные состояния блоков и масштабируем на initial_amp
            coherent_sum = self._combine_output(block_outputs, all_indices, initial_amp)

            # 2c. Когерентно суммируем с общим выходом
            for state, amp in coherent_sum.items():
                final_output[state] += amp

        # 3. Окончательная нормировка (проверка) и форматирование
        formatted_output = {}
        if self.beamsplitters:
            formatted_output = self.beamsplitters[0]._format_output(final_output)
        else:
             # Если beamsplitters пуст, просто возвращаем чистый результат (или форматируем без BS)
             # Предполагаем, что BSList не будет пустым, если не указано иное
             formatted_output = dict(final_output)


        total_prob = sum(abs(amp) ** 2 for amp in formatted_output.values())
        if not np.isclose(total_prob, 1.0, atol=1e-5):
             print(f"Предупреждение: выходное состояние BSLayer не нормировано (sum={total_prob:.6f})")

        return formatted_output
        
# --- Тестовый пример (из вашего кода, но теперь он работает правильно) ---
if __name__ == '__main__':
    bs1 = BeamSplitter(r=1 / sqrt(2)) # 50:50
    bs2 = BeamSplitter(r=1 / sqrt(2)) # 50:50

    # Layer: Skip 0 | BS (1, 2) | BS (3, 4)
    # При 5 модах: (0) skip, (1, 2) BS1, (3, 4) BS2
    # Layer = BSLayer(beamsplitters=[bs1, bs2], skip_first=True)
    
    # Layer: BS (0, 1) | BS (2, 3)
    # 4 моды, skip_first=False
    # Layer = BSLayer(beamsplitters=[bs1, bs2], skip_first=False)
    
    # Layer: Skip 0 | BS (1, 2) | Skip 3
    # 4 моды, skip_first=True, только 1 BS
    print("--- Тест: Skip 0 | BS (1, 2) | Skip 3 ---")
    layer = BSLayer(beamsplitters=[bs1], skip_first=1)
    
    # Входное состояние (4 моды): |1, 0, 1, 1> и |0, 0, 1, 1> в суперпозиции
    input_state = {(1, 0, 1, 1): 0.5 ** 0.5, (0, 0, 1, 1): 0.5 ** 0.5}

    output = layer.apply(input_state)

    print("Выходные состояния:")
    for state, amp in output.items():
        print(f"|{state[0]}, {state[1]}, {state[2]}, {state[3]}⟩: {amp}")
