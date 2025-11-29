import numpy as np
from math import sqrt, sin, cos
from typing import Dict, Tuple, List, Union, Any
# Импорт ранее определенных классов
from math import pi
from .bs import BeamSplitter
from .bslayer import BSLayer
from .u2net import T_mn
from ..utils.diagonal import diagonal_traverse


class BSNet:
    """
    Фотонная сеть, состоящая из N слоев светоделителей.
    
    Сеть инициализируется массивами параметров phi и theta, 
    которые определяют коэффициенты прохождения/отражения и фазовые сдвиги 
    для всех светоделителей в сети.
    
    Геометрия сети: чередующиеся слои BSLayer.
    """
    
    def __init__(self, num_modes: int, theta_params: List[List[float]], phi_params: List[List[float]]):
        """
        Инициализирует фотонную сеть.

        :param num_modes: Общее число мод в сети (N).
        :param theta_params: Список списков углов theta (для r = sin(theta)).
        :param phi_params: Список списков углов phi (фазовые сдвиги).
        """
        if num_modes < 2:
            raise ValueError("Число мод должно быть не менее 2.")
            
        if len(theta_params) != len(phi_params):
            raise ValueError("Массивы theta и phi должны иметь одинаковое число слоев.")

        self.num_modes = num_modes
        self.num_layers = len(theta_params)
        self.theta_params = theta_params
        self.phi_params = phi_params
        self.layers: List[BSLayer] = []
        
        self._build_network()

    def _get_num_bs_in_layer(self, layer_index: int) -> int:
        """
        Определяет ожидаемое количество светоделителей в слое.
        
        :param layer_index: Индекс слоя (начиная с 0).
        :return: Число BS в слое.
        """
        # skip_first чередуется: False, True, False, True, ...
        # Соответствует индексам слоев: четный индекс (0, 2, 4...) -> skip_first=False
        # нечетный индекс (1, 3, 5...) -> skip_first=True
        skip_first = (layer_index % 2 != 0)
        
        if self.num_modes % 2 == 0:
            # Четное N:
            # skip_first=False: N/2 BS (0, 1), (2, 3), ...
            # skip_first=True: N/2 - 1 BS (1, 2), (3, 4), ...
            return self.num_modes // 2 if not skip_first else self.num_modes // 2 - 1
        else:
            # Нечетное N: (N-1)/2 BS в каждом слое
            return (self.num_modes - 1) // 2

    def _build_network(self):
        """
        Создает и собирает слои BSLayer, инициализируя их параметрами.
        """
        
        # Индекс для отслеживания используемых BS-пар в параметрах
        bs_param_index = 0
        
        for layer_idx in range(self.num_layers):
            
            skip_first = (layer_idx % 2 != 0) # False, True, False, True, ...
            num_bs = self._get_num_bs_in_layer(layer_idx)
            
            # 1. Проверка соответствия размеров
            if len(self.theta_params[layer_idx]) != num_bs:
                raise ValueError(
                    f"Слой {layer_idx} (skip_first={skip_first}) должен содержать {num_bs} BS, "
                    f"но предоставлен {len(self.theta_params[layer_idx])} набор параметров."
                )

            # 2. Создание светоделителей для этого слоя
            current_layer_beamsplitters = []
            for bs_idx in range(num_bs):
                
                theta = self.theta_params[layer_idx][bs_idx]
                phi = self.phi_params[layer_idx][bs_idx]
                
                # Коэффициент отражения: r = sin(theta)
                r = sin(theta)
                # Коэффициент прохождения: t = cos(theta) (если r вещественный)
                
                # Создаем BeamSplitter
                bs = BeamSplitter(r=r, phi=phi)
                current_layer_beamsplitters.append(bs)
                
            # 3. Создание и добавление BSLayer
            layer = BSLayer(beamsplitters=current_layer_beamsplitters, skip_first=skip_first)
            self.layers.append(layer)


    def apply(self, input_state: Dict[Tuple[int, ...], complex]) -> Dict[Tuple[int, ...], complex]:
        """
        Пропускает входное Фоковское состояние через всю сеть.

        :param input_state: Словарь, представляющий входное Фоковское состояние (суперпозиция).
        :return: Словарь, представляющий выходное Фоковское состояние.
        """
        
        current_state = input_state
        
        # Проверяем размерность входного состояния
        if current_state and len(next(iter(current_state.keys()))) != self.num_modes:
             raise ValueError(f"Входное состояние имеет {len(next(iter(current_state.keys())))} мод, ожидается {self.num_modes}.")

        # Последовательно применяем каждый слой
        for i, layer in enumerate(self.layers):
            # print(f"Applying Layer {i} (skip_first={layer.skip_first})") # Для отладки
            current_state = layer.apply(current_state)
            
        return current_state
        
    def _to_matrix(self, D):
        mat = [list(zip(row1, row2)) for row1, row2 in zip(self.phi_params, self.theta_params)]
        #print(mat)
        matrix = []
        for layer_num in range(len(mat)):
            temp = []
            flag = (layer_num % 2 == 0)
            counter = 0
            while len(temp) < len(mat) - 1:
                if flag:
                    m = counter * 2 + (layer_num % 2 != 0)
                    n = m + 1
                    #print(mat[layer_num][counter])
                    temp.append(T_mn(len(mat), m, n, mat[layer_num][counter][0], mat[layer_num][counter][1]))
                    counter += 1
                else:
                    temp.append(-1)
                flag = (flag + 1) % 2
                
            matrix.append(temp)

        arr1, arr2 = diagonal_traverse(matrix)
        
        '''for i in arr2[::-1]:
            for j in i:
                for k in j:
                    print(k, end=' ')
                print("\n")
            print("\n\n\n")
        print("+" * 120)
        for i in arr1[::-1]:
            for j in i:
                for k in j:
                    print(k, end=' ')
                print("\n")
            print("\n\n\n")'''
        
        
        for T in arr2[::-1]:
            D = D @ T
        for T in arr1[::-1]:
            D = D @ T
        
        return D
        
        
        

        
        


# --- Тестовый блок для BSNet ---

if __name__ == '__main__':
    
    def format_output(output, max_modes=None):
        """Форматирует вывод для лучшей читаемости."""
        print("Выходные состояния:")
        max_modes = max_modes if max_modes is not None else len(next(iter(output.keys())))
        total_prob = 0.0
        for state, amp in output.items():
            state_str = ', '.join(map(str, state))
            print(f"  |{state_str}⟩: {amp}")
            total_prob += abs(amp) ** 2
        print(f"  Нормировка: {total_prob:.8f}")


    # =========================================================================
    # ТЕСТ 1: 4 моды (Четное N)
    # Геометрия: 4 моды (N=4). Слои: 2 -> 1 -> 2 -> 1 (или 4 слоя)
    # n=4 слоев: L0(False: 2 BS), L1(True: 1 BS), L2(False: 2 BS), L3(True: 1 BS)
    
    N_MODES_1 = 4
    
    # r = sin(theta)
    # Layer 0 (skip=False): 2 BS (0, 1) и (2, 3)
    theta_L0 = [pi/4, pi/4] # r = sin(pi/4) = 1/sqrt(2) (50:50 BS)
    phi_L0 = [0.0, 0.0]
    
    # Layer 1 (skip=True): 1 BS (1, 2)
    theta_L1 = [pi/6] # r = sin(pi/6) = 0.5
    phi_L1 = [pi/2]
    
    # Layer 2 (skip=False): 2 BS (0, 1) и (2, 3)
    theta_L2 = [pi/4, pi/4]
    phi_L2 = [0.0, 0.0]
    
    # Layer 3 (skip=True): 1 BS (1, 2)
    theta_L3 = [pi/6]
    phi_L3 = [pi/2]

    THETA_PARAMS_1 = [theta_L0, theta_L1, theta_L2, theta_L3]
    PHI_PARAMS_1 = [phi_L0, phi_L1, phi_L2, phi_L3]
    
    print("=========================================================")
    print("--- ТЕСТ 1: 4 моды (N=4, 4 слоя: 2 -> 1 -> 2 -> 1) ---")
    try:
        net1 = BSNet(N_MODES_1, THETA_PARAMS_1, PHI_PARAMS_1)
        
        # Входное состояние: |1, 0, 0, 0⟩
        input_state_1 = {(1, 0, 0, 0): 1.0 + 0j}
        output_1 = net1.apply(input_state_1)
        
        print(f"Входное состояние: |1, 0, 0, 0⟩")
        format_output(output_1)
        
    except Exception as e:
        print(f"Ошибка в Тесте 1: {e}")
    

    print("\n" + "="*57)
    # =========================================================================
    # ТЕСТ 2: 5 мод (Нечетное N)
    # Геометрия: 5 мод (N=5). Слои: (5-1)/2 = 2 BS в каждом слое.
    # L0(False: 2 BS), L1(True: 2 BS)
    
    N_MODES_2 = 5
    
    # Layer 0 (skip=False): 2 BS (0, 1) и (2, 3). Skip 4
    theta_L0_5 = [pi/4, pi/4]
    phi_L0_5 = [0.0, 0.0]
    
    # Layer 1 (skip=True): 2 BS (1, 2) и (3, 4). Skip 0
    theta_L1_5 = [pi/4, pi/4]
    phi_L1_5 = [0.0, 0.0]
    
    theta_L2_5 = [pi/4, pi/4]
    phi_L2_5 = [0.0, 0.0]
    
    theta_L3_5 = [pi/4, pi/4]
    phi_L3_5 = [0.0, 0.0]
    
    theta_L4_5 = [pi/4, pi/4]
    phi_L4_5 = [0.0, 0.0]
    
    THETA_PARAMS_2 = [theta_L0_5, theta_L1_5, theta_L2_5, theta_L3_5, theta_L4_5]
    PHI_PARAMS_2 = [phi_L0_5, phi_L1_5, phi_L2_5, phi_L3_5, phi_L4_5]
    
    print("--- ТЕСТ 2: 5 мод (N=5, 5 слоев: 2 -> 2) ---")
    try:
        net2 = BSNet(N_MODES_2, THETA_PARAMS_2, PHI_PARAMS_2)
        
        # Входное состояние: |1, 0, 0, 0, 0⟩ (фотон в моде 0)
        input_state_2 = {(1, 1, 0, 0, 0): 1.0 + 0j}
        output_2 = net2.apply(input_state_2)
        
        print(f"Входное состояние: |1, 0, 0, 0, 0⟩")
        format_output(output_2)
        
    except Exception as e:
        print(f"Ошибка в Тесте 2: {e}")
