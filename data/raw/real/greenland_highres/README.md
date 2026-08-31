# Current high-resolution Greenland inputs

- `NGRIP_d18O_and_dust_5cm.xls`: frozen official source workbook.
- `NGRIP_raw_5cm.csv`: physically spliced irregular 5-cm observations on GICC05.
- `NGRIP_regular_5yr.csv`: natural cubic spline on a 1-year grid, Kaiser
  anti-alias filtering, then 5-year downsampling for retrospective detection.
- `NGRIP_regular_10yr.csv`: corresponding 10-year sensitivity representation.
- `NGRIP_causal_safe_5yr.csv`: one-sided 5-year representation for causal use.
- `published_DO_reference_final.csv`: published onsets mapped to the current
  complete 5-year chronology; event selection is independent of model scores.
- `preprocessing_metadata.json`: frozen implementation and source metadata.

These frozen inputs support the current-paper Greenland detection,
significance, temporal-regularization, event-alignment, and causal-warning
outputs (Figures 9-10 and Supplementary Figures S3-S5).

The legacy `data/raw/real/greenland_ice_core/gicc05-60ka-20yr.csv` and
`data/processed/real/do_ice_core/` path are not used by the current paper.
