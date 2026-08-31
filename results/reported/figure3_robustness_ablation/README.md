# Figure 3: robustness and ablation

Public entry point:
`python -m experiments.exp_robustness_ablation --data-root data/processed/synthetic`.

- `summary.csv`: per-dataset, per-noise, per-model results.
- `plot_data_binned.csv`: mean/SD values for the five manuscript noise bins.
- `delong_auroc_bh_fdr.csv`: 40 pairwise two-sided DeLong AUROC tests with
  Benjamini-Hochberg FDR-adjusted p-values.

This source reproduces the final high-noise MSRC AUPRC means of 0.571800 for
the 2D non-gradient bistable system and 0.650766 for the tilted bistable system.
Twenty-eight of the 40 DeLong comparisons are significant at adjusted
`p < 0.05`.
