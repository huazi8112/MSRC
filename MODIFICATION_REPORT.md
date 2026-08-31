# Modification report

## Preserved from the original package

- Existing `core/`, `ablations/`, `baselines/`, `experiments/`, `configs/`,
  `data/`, `results/`, `images/`, `docs/`, and `tools/` structure.
- The MSRC implementation in `core/` was not rewritten.
- Existing synthetic, London, CSCO, baseline, ablation, repeated-stability,
  early-warning, sensitivity, real-world, and DeLong experiment entry points
  and reported tables remain available.
- The old 20-year Greenland script/data/result/image path is retained only for
  historical reproducibility and is now explicitly labeled legacy.

## Modified original files

- `README.md`, `docs/EXPERIMENTS.md`, `docs/PARAMETERS.md`,
  `docs/REFERENCES.md`, `data/README.md`, `results/README.md`,
  `configs/README.md`, `images/README.md`, `images/FIGURE_INVENTORY.md`, and
  `images/supplementary/README.md` were incrementally updated with
  experiment-first navigation and current-paper provenance.
- `experiments/exp_ice_core_case.py` and its reported README now state that the
  20-year pseudo-label case is not the current Greenland experiment.
- Data, result, and image manifests were refreshed with SHA-256 hashes.
- `tools/check_release.py` was extended with static presence, syntax, link, and
  release-path checks for the current-paper additions.

## Added code

- `exp_initialization_robustness.py`
- `exp_model_specification_robustness.py`
- `exp_greenland_regularization.py`
- `exp_greenland_detection.py`
- `exp_greenland_pseudo_event.py`
- `exp_greenland_warning.py`
- `exp_greenland_event_alignment.py`
- `exp_real_world_warning_cases.py`
- `greenland_current.py` shared chronology/evaluation utilities

Final repository assembly and verification use only committed artifacts and do
not invoke any experiment entry point. The scripts document the formal
protocols and validate/export already completed official outputs.

## Added configuration and frozen inputs

- `configs/greenland_warning_final.json` records the frozen final warning
  configuration.
- `data/raw/real/greenland_highres/` contains the official NGRIP workbook,
  frozen irregular/REG5 representations, causal-safe 5-year table,
  preprocessing metadata, and published onset reference used by the completed
  analyses.

## Added formal CSV results

- Complete 80-row initialization runs and four-condition summary.
- Complete 60-row OFAT model-specification design with AUPRC retention.
- Greenland sampling, representative raw/REG5, duration-weighted distribution,
  physical-lag, spectral, resolution-sensitivity, and summary tables.
- Greenland nine-event chronology/split, frozen continuous risk stream, and
  detection metrics.
- All 1000 constrained pseudo-event null realizations and empirical-p summary.
- Frozen DO-2/DO-1 warning events, full result-producing time series, and
  continuous-background burden.
- Nine-event aligned risk trajectories and median curve.
- London and CSCO Supplementary case-level warning records.

## Added formal images

- Initialization and local model-specification robustness PNGs.
- Greenland temporal-regularization, pseudo-event significance,
  event-aligned-risk, and DO-2/DO-1 causal-warning PNGs.

No exploratory, debug, failed-run, per-task intermediate, or unused sweep
figures were copied into the final package.

## Excluded or superseded material

- Reviewer work directories, per-task probability/localization caches, debug
  plots, failed/blocked experiment directories, and exploratory parameter
  searches were excluded.
- The old 20-year Greenland pseudo-label output is not presented as current.

## Remaining missing experiments

None of the requested formal experiments lacks an existing source result in
the supplied computer workspace. Every requested result category is represented
by code and committed CSV output without fabricating values from manuscript
targets.
