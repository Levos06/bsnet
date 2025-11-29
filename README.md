## Project Structure

```
qe1/
├── docs/                 # Technical notes and reference material
├── bentivegna_figures/   # Plots generated for Bentivegna et al. (auto-created)
├── bentivegna_scripts/   # Bayesian validation scripts (Bentivegna et al.)
├── spagnolo_figures/     # Plots generated for Spagnolo et al. (auto-created)
├── spagnolo_scripts/     # High-level experiments and plotting entry points
│   ├── generate_article_plots.py
│   ├── sampling_tests.py
│   └── spagnolo_tests.py
├── src/                  # Reusable library code
│   ├── optics/           # Beam splitters, layers, networks, decompositions
│   └── utils/            # Helper utilities
└── README.md
```

### Working With Scripts

- Spagnolo article: run the scripts under `spagnolo_scripts/`. All outputs land inside `spagnolo_figures/`.
- Bentivegna article:
  - `python bentivegna_scripts/generate_bayesian_plots.py [...]` — аналитические распределения (перманенты).
  - `python bentivegna_scripts/generate_bayesian_plots_bsnet.py [...]` — те же графики, но выборки берутся напрямую из симулятора `BSNet`.
  - Оба скрипта сохраняют PDF в `bentivegna_figures/`.

### Documentation

Reference notes and PDFs sit under `docs/`:

- `docs/README_article_plots.md`
- `docs/README_sampling_tests.md`
- `docs/README_spagnolo_tests.md`
- `docs/README_bentivegna_plots.md`
- `docs/spagnolo2014.pdf`
+ `Bentivegna.pdf`

### Figures

All PNG/PDF outputs live in dedicated folders per article (`spagnolo_figures/`, `bentivegna_figures/`). The scripts create the directories automatically if they are missing.

### Tips

- Run scripts from the repository root (`python spagnolo_scripts/...` or `python bentivegna_scripts/...`) so that imports from `src` resolve correctly.
- When adding new plotting scripts, point their outputs to article-specific `*_figures/` folders for clarity.

