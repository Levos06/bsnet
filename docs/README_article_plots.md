# Генерация графиков в стиле статьи Spagnolo et al. 2014

## Описание

Скрипт `generate_article_plots.py` создаёт графики, аналогичные тем, что представлены в статье Spagnolo et al. 2014 (Nature Photonics, 2014).

## Реализованные графики

### Figure 2: Experimental validation of boson sampling

**a-d: Performance of the validation test**
- Графики `P_success` vs `N_set` для разных размеров интерферометров (5, 7, 9, 13 мод)
- Синие затенённые области: теоретическое предсказание для бозонного сэмплера (1.5σ)
- Зелёные затенённые области: теоретическое предсказание для равномерного сэмплера (1.5σ)
- Квадратные точки: симуляции равномерного сэмплера
- Пунктирная линия: уровень 95% успешности

**e: Minimum data set size**
- График `N_min` vs `m` (количество мод) для разных значений `n` (количество фотонов)
- Показывает минимальный размер выборки для достижения 95% успешности

### Figure 3: Full validation of the boson sampling experiments

**a-c: Output probability distributions**
- Сравнение экспериментальных (синие столбцы, вверх) и теоретических (оранжевые столбцы, вниз) вероятностей
- Для 7-mode, 9-mode и 13-mode интерферометров
- Показывает все no-collision выходные состояния

**d-g: Aaronson-Arkhipov test**
- Накопительный счётчик `C` vs `N_set`
- Синяя линия: бозонный сэмплер
- Зелёная линия: равномерный сэмплер
- Когда `C > 0`, выборка приписывается бозонному сэмплеру

### Figure 4: Discrimination between alternative distributions

**a-c: Likelihood ratio test**
- Накопительный счётчик `D` vs `N_set` для дискриминации неразличимых vs различимых фотонов
- Синяя линия: неразличимые фотоны (бозонный сэмплер)
- Красная линия: различимые фотоны
- Для 7-mode, 9-mode и 13-mode интерферометров

**d: Minimum set size for likelihood ratio test**
- График `N_min` vs `m` для теста отношения правдоподобия
- Показывает минимальный размер выборки для 95% успешности

## Использование

### Базовый запуск (все графики):
```bash
python spagnolo_scripts/generate_article_plots.py all
```

### Генерация отдельных фигур:
```bash
# Только Figure 2
python spagnolo_scripts/generate_article_plots.py figure2

# Только Figure 3
python spagnolo_scripts/generate_article_plots.py figure3

# Только Figure 4
python spagnolo_scripts/generate_article_plots.py figure4
```

## Параметры

### Конфигурации интерферометров:
- **7-mode**: 3 фотона в модах (3, 4, 5)
- **9-mode**: 3 фотона в модах (4, 5, 6)
- **13-mode**: 3 фотона в модах (6, 7, 8)

### Параметры тестов:
- **Тест Ааронсона-Архипова**: порог `n^n / m^n`
- **Тест отношения правдоподобия**: `k₁ = 0.9`, `k₂ = 1.5`

## Выходные файлы

После запуска создаются следующие файлы:

- `figure2_validation_test.png` - Figure 2a-d
- `figure2_Nmin_vs_m.png` - Figure 2e (требует много времени)
- `figure3_probability_comparison.png` - Figure 3a-c
- `figure3_aaronson_arkhipov_test.png` - Figure 3d-g
- `figure4_likelihood_ratio_test.png` - Figure 4a-c
- `figure4_Nmin_likelihood_ratio.png` - Figure 4d (требует много времени)

## Производительность

**Быстрые графики** (несколько секунд):
- Figure 3a-c (сравнение вероятностей)
- Figure 3d-g (тест Ааронсона-Архипова)
- Figure 4a-c (тест отношения правдоподобия)

**Медленные графики** (могут занять часы):
- Figure 2a-d (требует множественных симуляций)
- Figure 2e (требует поиска N_min для многих конфигураций)
- Figure 4d (требует поиска N_min для теста отношения правдоподобия)

Для медленных графиков можно:
1. Уменьшить `num_trials` в функциях
2. Уменьшить диапазон `N_set_candidates`
3. Уменьшить количество повторений в циклах

## Примечания

- Для воспроизводимости используется `np.random.seed(42)`
- Графики генерируются с разрешением 300 DPI
- Все графики сохраняются в текущую директорию
- Для больших интерферометров вычисления могут быть медленными

## Зависимости

- numpy
- matplotlib
- scipy (stats, special)
- tqdm (для прогресс-баров)
- bsnet, check, u2net, spagnolo_tests (локальные модули)

