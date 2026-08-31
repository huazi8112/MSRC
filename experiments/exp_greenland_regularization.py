"""Validate and export the high-resolution NGRIP temporal-regularization results."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.greenland_current import GREENLAND_DATA, ROOT, assert_close


OUTPUT = ROOT / "results" / "reported" / "greenland_temporal_regularization"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(GREENLAND_DATA / "NGRIP_raw_5cm.csv")
    reg5 = pd.read_csv(GREENLAND_DATA / "NGRIP_regular_5yr.csv")
    ages = np.sort(raw["age_b2k"].to_numpy(dtype=float))
    intervals = pd.DataFrame(
        {
            "younger_age_b2k": ages[:-1],
            "older_age_b2k": ages[1:],
            "sampling_interval_years": np.diff(ages),
        }
    )
    intervals.to_csv(args.output_dir / "sampling_intervals.csv", index=False)

    raw_segment = raw[raw["age_b2k"].between(30_000, 32_000)][["age_b2k", "d18O_permille"]].copy()
    raw_segment.insert(0, "series", "raw_irregular")
    reg_segment = reg5[reg5["age_b2k"].between(30_000, 32_000)][["age_b2k", "d18O_permille"]].copy()
    reg_segment.insert(0, "series", "REG5")
    pd.concat([raw_segment, reg_segment], ignore_index=True).sort_values(
        ["series", "age_b2k"], ascending=[True, False]
    ).to_csv(args.output_dir / "raw_reg5_comparison.csv", index=False)

    distribution = pd.read_csv(args.output_dir / "distribution_preservation.csv")
    spectral = pd.read_csv(args.output_dir / "spectral_preservation.csv")
    resolution = pd.read_csv(args.output_dir / "resolution_sensitivity.csv")
    metric = distribution.set_index("metric")["normalized_difference"]
    similarity = spectral.dropna(subset=["similarity_metric"]).set_index("similarity_metric")["similarity_value"]
    assert_close(abs(metric["relative_SD_change"]), 0.029269471411165097, "relative SD change")
    assert_close(abs(metric["relative_IQR_change"]), 0.04430514121038469, "relative IQR change")
    assert_close(abs(metric["median_shift_over_weighted_RAW_SD"]), 0.00352706849433908, "median shift")
    assert_close(metric["weighted_Wasserstein_over_weighted_RAW_SD"], 0.031799833485070934, "Wasserstein")
    assert_close(similarity["Spearman_log_fractional_spectral_density"], 0.9287356855245087, "spectral Spearman")
    assert_close(similarity["Pearson_log_fractional_spectral_density"], 0.9194891757715824, "spectral Pearson")
    mae = resolution.set_index("resolution_years")["localization_MAE_years"]
    if {int(k): float(v) for k, v in mae.items()} != {20: 380.0, 10: 180.0, 5: 65.0}:
        raise RuntimeError("Frozen resolution-sensitivity localization values changed")

    summary = pd.DataFrame(
        [
            {
                "relative_sd_change": metric["relative_SD_change"],
                "relative_iqr_change": metric["relative_IQR_change"],
                "median_shift_weighted_raw_sd": metric["median_shift_over_weighted_RAW_SD"],
                "normalized_wasserstein": metric["weighted_Wasserstein_over_weighted_RAW_SD"],
                "spectral_spearman": similarity["Spearman_log_fractional_spectral_density"],
                "spectral_pearson": similarity["Pearson_log_fractional_spectral_density"],
                "regularization_preservation": "PARTIAL",
            }
        ]
    )
    summary.to_csv(args.output_dir / "regularization_summary.csv", index=False)
    print(f"validated {len(raw)} irregular observations and {len(reg5)} REG5 samples")


if __name__ == "__main__":
    main()
