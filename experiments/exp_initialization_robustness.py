"""Reservoir-initialization robustness for the four manuscript conditions."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import common
from experiments import msrc_model


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "reported" / "initialization_robustness"
DATA_ROOT = ROOT / "data" / "processed" / "synthetic"
CONDITIONS = (
    ("bistable_2d_nongrad_light", 0.26),
    ("bistable_2d_nongrad_light", 0.46),
    ("tilted_bistable", 0.26),
    ("tilted_bistable", 0.46),
)


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    if len(runs) != 80 or runs.groupby(["dataset", "noise_sigma"])["seed"].nunique().ne(20).any():
        raise ValueError("Expected all 20 seeds for each of four conditions")
    rows = []
    for (dataset, sigma), group in runs.groupby(["dataset", "noise_sigma"], sort=False):
        auprc = group["auprc"].to_numpy(dtype=float)
        mae = group["localization_mae"].to_numpy(dtype=float)
        q1, q3 = np.quantile(auprc, [0.25, 0.75])
        lower, upper = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        rows.append(
            {
                "dataset": dataset,
                "noise_sigma": sigma,
                "n_runs": len(group),
                "auprc_mean": np.mean(auprc),
                "auprc_median": np.median(auprc),
                "auprc_sd": np.std(auprc, ddof=1),
                "mae_mean": np.mean(mae),
                "mae_median": np.median(mae),
                "mae_sd": np.std(mae, ddof=1),
                "auprc_outlier_count": int(np.sum((auprc < lower) | (auprc > upper))),
            }
        )
    return pd.DataFrame(rows)


def import_completed(source: Path) -> pd.DataFrame:
    raw = pd.read_csv(source)
    required = {"dataset", "noise_sigma", "seed", "auprc", "event_mae", "status"}
    if not required.issubset(raw.columns) or not raw["status"].eq("ok").all():
        raise ValueError("Completed seed source is incomplete or contains failed runs")
    return raw.rename(columns={"event_mae": "localization_mae"})[
        ["dataset", "noise_sigma", "seed", "auprc", "localization_mae"]
    ].sort_values(["dataset", "noise_sigma", "seed"]).reset_index(drop=True)


def execute(seeds: list[int], data_root: Path, run_root: Path) -> pd.DataFrame:
    rows = []
    for dataset, sigma in CONDITIONS:
        train, val, test = msrc_model._load_existing_split(data_root / dataset / f"sigma_{sigma:.2f}", dataset)
        for seed in seeds:
            cfg = replace(common.MiniConfig(), seed=seed)
            common.seed_everything(seed)
            metrics = msrc_model.run_unified_multiscale_model(
                train,
                val,
                test,
                run_root / dataset / f"sigma_{sigma:.2f}" / f"seed_{seed:02d}",
                cfg,
                msrc_model.WarningRule(),
                msrc_model.LearnedReadoutConfig(useful_horizon=45, min_lead=0),
                include_fast_aux=True,
                use_prediction_aug=True,
            )
            rows.append(
                {
                    "dataset": dataset,
                    "noise_sigma": sigma,
                    "seed": seed,
                    "auprc": metrics["auprc"],
                    "localization_mae": metrics["event_mae"],
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--import-completed", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--seeds", default="1-20")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    runs_path = args.output_dir / "initialization_robustness_runs.csv"
    if args.import_completed:
        runs = import_completed(args.import_completed)
    elif args.execute:
        start, stop = (int(x) for x in args.seeds.split("-", 1))
        runs = execute(list(range(start, stop + 1)), args.data_root, args.output_dir / "runs")
    else:
        runs = pd.read_csv(runs_path)
    summary = summarize(runs)
    runs.to_csv(runs_path, index=False)
    summary.to_csv(args.output_dir / "initialization_robustness_summary.csv", index=False)
    print(f"validated {len(runs)} initialization runs; AUPRC outliers={summary.auprc_outlier_count.sum()}")


if __name__ == "__main__":
    main()
