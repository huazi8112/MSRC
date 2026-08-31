# MSRC ablations

The four paper-defined ablations are exposed as independent modules:

| Variant | Scale decomposition | Prediction augmentation | Fast features |
|---|---:|---:|---:|
| `raw` | No | No | No |
| `raw-pre` | No | Yes | No |
| `slow-only` | EMA slow component | No | No |
| `slow-only-pre` | EMA slow component | Yes | No |

Each module provides `fit(...)` and `score(...)`. The canonical definitions in
this directory use adjacent readout-weight differences for both `raw` and
`slow-only`.

Archived result tables use `raw_noore` for a flattened raw-window classifier
and `two_stage_pre` for fast-gated fusion. These stored keys are preserved for
result traceability.
