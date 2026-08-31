# MSRC: Multi-Scale Reservoir Computing for Tipping-Point Detection

This repository contains the implementation and experiment entry points for
**Multi-Scale Reservoir Computing for Detection and Early Warning of Tipping
Points**.

MSRC decomposes each time series into a causal slow component and a fast
residual. The slow branch uses prediction-augmented reservoir features and
adjacent readout-weight differences; the fast branch supplies local prediction
error and fluctuation statistics. A unified window-level risk score supports
offline localization and causal early warning.

Final framework and result figures belong in [`images/`](images/README.md).

<p align="center">
  <img src="images/fig1_framework.png" alt="MSRC framework" width="900">
</p>

## Main results

The current paper contains ten main figures. Each final figure is available in
PNG, PDF, and SVG under [`images/`](images/README.md).

| Figure | Final export | Supporting result directory |
|---|---|---|
| 1 | [`fig1_framework`](images/fig1_framework.png) | [`figure1_framework`](results/reported/figure1_framework/) |
| 2 | [`fig2_baseline_comparison`](images/fig2_baseline_comparison.png) | [`figure2_baseline_comparison`](results/reported/figure2_baseline_comparison/) |
| 3 | [`fig3_robustness_ablation`](images/fig3_robustness_ablation.png) | [`figure3_robustness_ablation`](results/reported/figure3_robustness_ablation/) |
| 4 | [`fig4_repeated_stability`](images/fig4_repeated_stability.png) | [`figure4_repeated_stability`](results/reported/figure4_repeated_stability/) |
| 5 | [`fig5_robustness_initialization_model_specification`](images/fig5_robustness_initialization_model_specification.png) | [`initialization_robustness`](results/reported/initialization_robustness/) and [`model_specification_robustness`](results/reported/model_specification_robustness/) |
| 6 | [`fig6_causal_early_warning`](images/fig6_causal_early_warning.png) | [`figure5_causal_early_warning`](results/reported/figure5_causal_early_warning/) |
| 7 | [`fig7_parameter_sensitivity`](images/fig7_parameter_sensitivity.png) | [`figure6_parameter_sensitivity`](results/reported/figure6_parameter_sensitivity/) |
| 8 | [`fig8_ice_core_case`](images/fig8_ice_core_case.png) | [`figure7_real_world`](results/reported/figure7_real_world/) and [`figure8_ice_core_case`](results/reported/figure8_ice_core_case/) |
| 9 | [`fig9_greenland_detection_significance`](images/fig9_greenland_detection_significance.png) | [`greenland_detection`](results/reported/greenland_detection/) and [`greenland_pseudo_event_significance`](results/reported/greenland_pseudo_event_significance/) |
| 10 | [`fig10_greenland_DO2_causal_warning`](images/fig10_greenland_DO2_causal_warning.png) | [`greenland_causal_warning`](results/reported/greenland_causal_warning/) |

Some retained result directories keep their original experiment-number names;
the table above is the authoritative mapping to the current paper figures.

## 1. System requirements

- Python 3.10 or 3.11
- Windows, Linux, or macOS
- CPU execution is supported; CUDA is used only by neural baselines when
  available

## 2. Installation

```bash
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -e .
python -m tools.verify_install
```

EWSNet requires the optional TensorFlow dependency:

```bash
python -m pip install -e ".[ewsnet]"
```

## 3. Repository structure

```text
MSRC/
├── core/          # MSRC feature construction, decomposition, and scoring
├── ablations/     # raw, raw-pre, slow-only, and slow-only-pre
├── experiments/   # Paper experiment and figure entry points
├── baselines/     # RC-TPD, RNN, LSTM, PELT, and EWSNet implementations
├── configs/       # Code-verified experiment settings
├── data/          # Source data and frozen train/validation/test splits
├── results/       # Generated outputs and committed per-figure CSV tables
├── images/        # Main/supplementary figures and editable sources
├── tools/         # Environment and release checks
├── docs/          # Experiment map, parameters, and references
├── pyproject.toml
└── LICENSE
```

## 4. Main execution pipeline

Run all commands from the repository root with Python's module mode.

```bash
# Prepare the synthetic train/validation/test splits
python -m tools.prepare_synthetic_data

# Synthetic baseline comparison (manuscript Figure 2)
python -m experiments.exp_baseline_comparison

# Robustness and ablation (Figure 3; requires prepared synthetic splits)
python -m experiments.exp_robustness_ablation \
  --data-root data/processed/synthetic

# Run one paper-defined ablation independently
python -m experiments.run_ablation \
  --variant raw-pre \
  --dataset bistable_2d_nongrad_light \
  --sigma 0.24

# Repeated-series stability export (Figure 4)
python -m experiments.exp_repeated_stability

# Reservoir initialization and local model-specification robustness (Figure 5)
python -m experiments.exp_initialization_robustness
python -m experiments.exp_model_specification_robustness

# Causal early-warning sweep and representative case (Figure 6)
python -m experiments.exp_early_warning
python -m experiments.exp_synthetic_warning_case

# Alpha/prediction-ratio sensitivity (Figure 7)
python -m experiments.exp_parameter_sensitivity \
  --data-root data/processed/synthetic

# Real-world comparisons (Figure 8)
python -m experiments.exp_real_world_msrc --data-root data/processed/real
python -m experiments.exp_real_world_baselines --data-root data/processed/real

# Current high-resolution Greenland chronology (Figures 9-10 and S3-S5)
python -m experiments.exp_greenland_regularization
python -m experiments.exp_greenland_detection
python -m experiments.exp_greenland_pseudo_event
python -m experiments.exp_greenland_warning
python -m experiments.exp_greenland_event_alignment

# London and CSCO Supplementary warning-case export (Figure S2)
python -m experiments.exp_real_world_warning_cases

# Verify the committed DeLong/BH-FDR tables for Figures 3 and 4
python -m experiments.exp_delong_tests
```

The full input/output contract and manuscript mapping are documented in
[`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md). Some full sweeps are
computationally expensive; start with each script's `--help` options and a
reduced noise/model set.

The committed additions were organized from already completed formal runs; no
experiment rerun is required. They contain all 80 seed runs, all 60 OFAT design
rows, the frozen Greenland continuous risk stream, and all 1000 constrained
pseudo-event null realizations.

## 5. Data

Synthetic bistable data are generated by `experiments/synthetic_suite.py`.
Real-world source and preprocessing instructions are listed in
[`data/README.md`](data/README.md). The repository contains the exact source
snapshots and frozen splits used for the paper; original providers remain the
authoritative source for dataset licensing and updates.

All CSV files used for the manuscript figures are retained under
[`results/reported/`](results/reported/). Verify dataset and result integrity:

```bash
python -m tools.verify_data
python -m tools.check_release
```

## 6. Reproducibility conventions

- Train/validation/test splits are kept separate.
- EMA decomposition and causal warning rules use no future observations.
- Every experiment writes its configuration, window-level scores, summary
  metrics, and plots beneath `results/`.
- Canonical method labels are `MSRC`, `raw`, `raw-pre`, `slow-only`, and
  `slow-only-pre`.
- Offline localization and causal early warning are evaluated as different
  readout modes of the same risk score.

## 7. Citation

If you use this repository, cite the accompanying manuscript and software:

```bibtex
@software{msrc_tipping_point_2026,
  author  = {{MSRC Authors}},
  title   = {MSRC: Multi-Scale Reservoir Computing for Detection and Early
             Warning of Tipping Points},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/huazi8112/MSRC},
  license = {MIT}
}
```

See [`CITATION.cff`](CITATION.cff) and
[`docs/REFERENCES.md`](docs/REFERENCES.md) for method and dataset references.

## 8. License

Released under the MIT License. See [`LICENSE`](LICENSE).
