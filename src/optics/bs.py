import numpy as np
import matplotlib.pyplot as plt
from math import factorial, sqrt
from scipy.special import comb
from collections import defaultdict
import cmath


class BeamSplitter:
    def __init__(self, r, phi=0.0):
        if not (0 <= abs(r) <= 1):
            raise ValueError("Некорректный коэффициент отражения r: должно быть |r| <= 1")
        self.r = r
        self.t = sqrt(1 - abs(r) ** 2)
        self.phi = phi

    def apply(self, input_state):
        output = defaultdict(complex)

        for item, amp in input_state.items():
            na, nb = item
            amp *= np.exp(1j * self.phi * na)
            
            for (ma, mb), bs_amp in self._transform_na_nb(na, nb).items():
                output[(ma, mb)] += amp * bs_amp
        
        total_prob = sum(abs(amp) ** 2 for amp in output.values())
        if not np.isclose(total_prob, 1.0, atol=1e-5):
            print(f"Предупреждение: выходное состояние не нормировано (sum={total_prob:.6f})")
        
        # Применяем округление к конечному результату
        return self._format_output(output)


    def _transform_na_nb(self, n, m):
        output = {}
        
        for p in range(n + 1):
            for q in range(m + 1):
            
                photons_in_mode1 = n - p + m - q
                photons_in_mode2 = p + q
                
                # Формула 2.7 https://www.arxiv.org/pdf/2508.08223
                
                coeff = comb(n, p) * comb(m, q) / sqrt(factorial(n) * factorial(m)) * (self.t ** (n - p + q)) * ((1j * self.r) ** (m - q + p)) * sqrt(factorial(n - p + m - q) * factorial(p + q))
                
                output[(photons_in_mode1, photons_in_mode2)] = output.get((photons_in_mode1, photons_in_mode2), 0) + coeff

        return output
        
    def _format_output(self, output_dict, precision=12):
        formatted = {}
        for key, value in output_dict.items():
            # Округляем вещественную и мнимую части
            real = round(value.real, precision)
            imag = round(value.imag, precision)
            
            # Игнорируем почти нулевые значения для чистоты вывода
            if abs(real) < 1e-10 and abs(imag) < 1e-10:
                continue
                
            # Возвращаем комплексное число с округленными компонентами
            formatted[key] = complex(real, imag)
            
        return dict(formatted)
  


