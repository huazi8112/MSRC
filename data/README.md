# Data

This release contains both the source real-world CSV files used by the paper
and the frozen synthetic/real train-validation-test splits.

```text
data/
├── raw/        # downloaded third-party source files
└── processed/  # deterministic train/validation/test splits
```

## Included synthetic systems

The 2D non-gradient bistable and tilted bistable generators are implemented in
`core/transfer_synthetic.py`. `experiments/synthetic_suite.py` creates the
clean sequences, adds AR(1) colored noise, and writes split files.

The frozen split grid is stored under `data/processed/synthetic/` for:

- `bistable_2d_nongrad_light`;
- `tilted_bistable`;
- colored-noise sigma values from 0.02 to 0.50 in increments of 0.02;
- `train_series.npz`, `val_series.npz`, and `test_series.npz` for every
  dataset/noise pair.

The same grid can be regenerated with:

```bash
python -m tools.prepare_synthetic_data
```

The robustness and sensitivity entry points expect:

```text
data/processed/synthetic/
└── <dataset>/
    └── sigma_<value>/
        ├── train_series.npz
        ├── val_series.npz
        └── test_series.npz
```

## Included real-world datasets

- `data/raw/real/greenland_highres/`: current-paper NGRIP 5-cm observations,
  GICC05 ages, natural-cubic-spline/anti-alias REG5 and REG10 products,
  causal-safe REG5 product, preprocessing metadata, and published GS-to-GI
  onset chronology.
- `data/raw/real/greenland_ice_core/gicc05-60ka-20yr.csv`: legacy 20-year
  Greenland source retained for historical reproducibility only; it is not the
  current paper's Greenland input.
- `data/raw/real/london_measles/meas_raw.csv`: London measles incidence.
- `data/raw/real/csco/csco_us_d.csv`: CSCO daily price-volume sequence.

The old `do_ice_core` NPZ splits use pseudo/local-structural-change labels and
are not externally adjudicated event labels. The current Greenland path instead
uses the independently published chronology in
`results/reported/greenland_detection/greenland_event_chronology.csv`; its event
selection and split do not depend on MSRC risk scores.

The high-resolution Greenland inputs support Figures 9-10 and Supplementary
Figures S3-S5. Their committed output tables are documented in
[`results/README.md`](../results/README.md).

See `MANIFEST.csv` for file sizes and SHA-256 hashes. Bibliographic citations
and source links for all three real-world datasets are listed in
[`docs/REFERENCES.md`](../docs/REFERENCES.md). Original data providers remain
the authoritative source for licensing and updated records.
