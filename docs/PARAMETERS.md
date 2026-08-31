# Code-verified parameter conventions

The repository contains two experiment-specific parameter profiles. Values are
reported by profile rather than described only as "synthetic" or "real".

| Parameter | Canonical MSRC path | Full-suite/ablation path |
|---|---:|---:|
| Window length | 45 | 45 |
| Stride | 8 | 8 |
| Slow prediction fraction | 0.20 | 0.20 |
| Reservoir units | 60 | 120 |
| Spectral radius | 0.80 | configuration dependent |
| Leak rate | 0.12 | configuration dependent |
| Ridge coefficient | 1e-5 | configuration dependent |
| Washout | 5 | configuration dependent |
| Random Forest trees | 80 | 200 |
| Random Forest seed | 20260411 | 0 |
| EMA candidates | 8 log-spaced values in [0.01, 0.30] | 17 log-spaced values in [0.008, 0.25] |

For a 45-sample window and prediction fraction 0.20, the implementation uses
`round(45 * 0.8) = 36` observed samples. With the one-step shifted prediction
target, it recursively generates 10 values; 9 of those values occupy the
45 readout-input positions.

## Current robustness protocols

Initialization robustness fixes the canonical 60-unit, spectral-radius 0.80,
leak-rate 0.120, ridge 1e-5, prediction-ratio 0.20 configuration and changes
only the reservoir/model and Random Forest seed from 1 through 20. It evaluates
both synthetic systems at sigma 0.26 and 0.46.

The model-specification experiment is one-factor-at-a-time around the same
reference: reservoir units 48/60/72; spectral radius 0.64/0.80/0.96; leak rate
0.096/0.120/0.144; ridge 5e-6/1e-5/2e-5; prediction ratio 0.15/0.20/0.25.

## Final Greenland causal-warning protocol

The machine-readable configuration is
[`configs/greenland_warning_final.json`](../configs/greenland_warning_final.json).
REG5 uses 5 years/sample; the window is 180 samples (900 years); the frozen
slow timescale is 60 years (EMA alpha 0.079955585370677). The alarm rule uses
kappa 3.0, five previous scores, floor 0.58, slow-gate threshold 0.57,
consecutive count 1, complete-window availability timestamps, and a 900-year
valid horizon. DO-8 and DO-7 were used for validation; DO-2 and DO-1 remained
held out until after configuration freeze.
