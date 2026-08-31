# Manuscript-to-code map

Run every command from the repository root.

| Experiment name | Public entry point | Input data | Primary output | Manuscript mapping |
|---|---|---|---|---|
| Synthetic baseline comparison | `python -m experiments.exp_baseline_comparison` | Frozen synthetic splits | `results/reported/figure2_baseline_comparison/` | Original Figure 2 |
| Robustness and ablation | `python -m experiments.exp_robustness_ablation --data-root data/processed/synthetic` | Frozen synthetic splits | `results/reported/figure3_robustness_ablation/` | Original Figure 3 and Tables 1-2 |
| Repeated-series stability | `python -m experiments.exp_repeated_stability` | Frozen synthetic splits | `results/reported/figure4_repeated_stability/` | Original Figure 4 |
| Synthetic causal warning | `python -m experiments.exp_early_warning` | Frozen synthetic splits | `results/reported/figure5_causal_early_warning/` | Original Figure 5 |
| Parameter sensitivity | `python -m experiments.exp_parameter_sensitivity --data-root data/processed/synthetic` | Frozen synthetic splits | `results/reported/figure6_parameter_sensitivity/` | Original Figure 6 |
| Real-world comparison | `python -m experiments.exp_real_world_msrc` and `python -m experiments.exp_real_world_baselines` | London and CSCO splits | `results/reported/figure7_real_world/` | Original Figure 7 |
| Reservoir initialization robustness | `python -m experiments.exp_initialization_robustness` | Synthetic sigma 0.26/0.46 splits | `results/reported/initialization_robustness/` | Current robustness supplement |
| Local model-specification robustness | `python -m experiments.exp_model_specification_robustness` | Synthetic sigma 0.26/0.46 splits | `results/reported/model_specification_robustness/` | Current robustness supplement |
| Greenland temporal regularization | `python -m experiments.exp_greenland_regularization` | High-resolution NGRIP raw/REG5 data | `results/reported/greenland_temporal_regularization/` | Current Greenland diagnostics |
| Greenland chronology detection | `python -m experiments.exp_greenland_detection` | Frozen continuous risk and published onsets | `results/reported/greenland_detection/` | Current Greenland detection |
| Greenland constrained pseudo-events | `python -m experiments.exp_greenland_pseudo_event` | Frozen risk and nine-event chronology | `results/reported/greenland_pseudo_event_significance/` | Current significance panel |
| Greenland final causal warning | `python -m experiments.exp_greenland_warning` | DO-8/DO-7-selected frozen protocol | `results/reported/greenland_causal_warning/` | Current DO-2/DO-1 warning panels |
| Greenland event-aligned risk | `python -m experiments.exp_greenland_event_alignment` | Frozen risk and nine-event chronology | `results/reported/greenland_event_alignment/` | Current Supplementary diagnostic |
| London/CSCO warning cases | `python -m experiments.exp_real_world_warning_cases` | Existing real-data alarm audit | `results/reported/real_world_warning_cases/` | Current Supplementary cases |
| Legacy Greenland 20-year pseudo-label case | `python -m experiments.exp_ice_core_case` | Old 20-year pseudo-label split | `results/reported/figure8_ice_core_case/` | Historical only; not current paper |
| AUROC significance tests | `python -m experiments.exp_delong_tests` | Committed score tables | DeLong/BH-FDR tables | Original Figures 3-4 |

## Core implementation

| Method component | File |
|---|---|
| Causal EMA decomposition and scale search | `core/multiscale.py` |
| Reservoir state/readout feature extraction | `core/features.py` |
| Prediction-augmented windows | `core/prediction_augmented_rctpd.py` |
| One-step predictor and fast features | `core/prediction_detection.py` |
| Feature fusion and Random Forest classifier | `core/pipeline.py` |
| Offline localization utilities | `core/batch_experiment.py` |
| Causal warning metrics | `core/warning_metrics.py` |
| Canonical MSRC real-data readout | `experiments/msrc_model.py` |

## Model names

| Public name | Stored result key |
|---|---|
| `MSRC` | `slow-fast`, `two_stage_pre`, or `two-stage` |
| `raw` | `raw_noore` or `raw_rc` |
| `raw-pre` | `raw_predict` |
| `slow-only` | `slow_nopre` |
| `slow-only-pre` | `slow_predict` |

Stored keys are retained so archived result tables remain traceable. Figures
and manuscript-facing tables use the public names.
