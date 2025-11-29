## Bentivegna et al. – Bayesian Validation Figures

The script `bentivegna_scripts/generate_bayesian_plots.py` reproduces the Bayesian validation plots from Bentivegna *et al.*:

- **Figure 2** – Boson Sampling vs. uniform sampler.
- **Figure 3** – Boson Sampling vs. fully distinguishable photons.
- **Figure 4** – Boson Sampling vs. partially distinguishable photons (one photon is distinguishable in each subplot).

### Running the scripts

Run from the project root so imports resolve correctly:

```bash
python bentivegna_scripts/generate_bayesian_plots.py all
python bentivegna_scripts/generate_bayesian_plots.py figure2
python bentivegna_scripts/generate_bayesian_plots.py figure3
python bentivegna_scripts/generate_bayesian_plots.py figure4

# Same plots, but data sampled via the BSNet simulator
python bentivegna_scripts/generate_bayesian_plots_bsnet.py all
```

Each command creates the corresponding PDF(s) inside `bentivegna_figures/`.

### Implementation details

- Random Haar unitaries are generated per configuration (7-mode and 9-mode interferometers with the relevant three-photon inputs).
- Probabilities for each collision-free output are pre-computed:
  - `q_x` – fully indistinguishable photons (`|Per(A)|²`).
  - `u_x` – uniform distribution over outputs.
  - `d_x` – fully distinguishable photons (`Per(|A|²)`).
  - `p_x` – partially distinguishable case (two indistinguishable photons + one distinguishable).
- Synthetic data sets are sampled once per configuration, then 100 random reorderings are used to perform Bayesian updates and build mean ±1σ envelopes, matching the description in the paper.
- All figures share the same cached probability tables per configuration to keep comparisons consistent.

### Notes

- Update `bentivegna_scripts/generate_bayesian_plots.py` or `generate_bayesian_plots_bsnet.py` if you want to change the number of events, reorderings, or which photons are considered distinguishable in Figure 4.
- The reference PDF (`Bentivegna.pdf`) lives in the project root for quick consultation.

