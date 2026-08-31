# Results

Experiment outputs are written here and are ignored by Git by default.
The exact CSV tables retained for the original manuscript plots remain under
`results/reported/figure*/`. Current additions are organized by experiment name:
`initialization_robustness`, `model_specification_robustness`,
`greenland_temporal_regularization`, `greenland_detection`,
`greenland_pseudo_event_significance`, `greenland_causal_warning`,
`greenland_event_alignment`, and `real_world_warning_cases`.

Current-paper result mapping:

| Result directory | Manuscript output |
|---|---|
| `initialization_robustness`, `model_specification_robustness` | Figure 5 |
| `greenland_temporal_regularization` | Figure S3 |
| `greenland_detection`, `greenland_pseudo_event_significance` | Figure 9 |
| `greenland_event_alignment` | Figure S4 |
| `greenland_causal_warning` | Figure 10 and Figure S5 |
| `real_world_warning_cases` | Figure S2 |

Each complete run should preserve:

- the resolved configuration and random seed;
- train/validation/test split metadata;
- window-level labels and risk scores;
- localization and alarm timing records;
- summary metrics in CSV format;
- publication figures in PDF/SVG and PNG formats.

Final publication figure files are stored under [`../images/`](../images/README.md).
`results/reported/MANIFEST.csv` records the SHA-256 hash of retained result
files. The Greenland continuous risk stream and all 1000 constrained null
realizations are retained because they are required to verify the reported
statistics. The old `figure8_ice_core_case` directory is legacy and does not
represent the current high-resolution chronology experiment.
