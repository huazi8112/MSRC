"""One-factor-at-a-time local MSRC model-specification robustness."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd

from experiments import common
from experiments import msrc_model


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "reported" / "model_specification_robustness"
DATA_ROOT = ROOT / "data" / "processed" / "synthetic"
CONDITIONS = (
    ("bistable_2d_nongrad_light", 0.26),
    ("bistable_2d_nongrad_light", 0.46),
    ("tilted_bistable", 0.26),
    ("tilted_bistable", 0.46),
)
PARAMETERS = {
    "reservoir_size": ("rc_reservoir_units", (48, 60, 72), 60),
    "spectral_radius": ("rc_spectral_radius", (0.64, 0.80, 0.96), 0.80),
    "leak_rate": ("rc_leak_rate", (0.096, 0.120, 0.144), 0.120),
    "ridge": ("rc_ridge", (5e-6, 1e-5, 2e-5), 1e-5),
    "prediction_ratio": ("rc_prediction_fraction_slow", (0.15, 0.20, 0.25), 0.20),
}


def import_completed(source: Path) -> pd.DataFrame:
    raw = pd.read_csv(source)
    required = {"dataset", "noise_sigma", "parameter", "parameter_value", "auprc", "event_mae", "is_default", "status"}
    if not required.issubset(raw.columns) or len(raw) != 60 or not raw["status"].eq("ok").all():
        raise ValueError("Expected the complete 60-row OFAT design without failed rows")
    raw["parameter"] = raw["parameter"].replace({"reservoir_units": "reservoir_size", "rho": "prediction_ratio"})
    raw = raw.rename(columns={"is_default": "is_reference", "event_mae": "localization_mae"})
    reference = raw[raw["is_reference"]].groupby(["dataset", "noise_sigma"])["auprc"].first()
    raw["auprc_retention"] = [
        row.auprc / reference.loc[(row.dataset, row.noise_sigma)] for row in raw.itertuples(index=False)
    ]
    return raw[
        ["parameter", "parameter_value", "is_reference", "dataset", "noise_sigma", "auprc", "auprc_retention", "localization_mae"]
    ].sort_values(["parameter", "dataset", "noise_sigma", "parameter_value"]).reset_index(drop=True)


def execute(data_root: Path, run_root: Path) -> pd.DataFrame:
    rows = []
    seed = 20260411
    for dataset, sigma in CONDITIONS:
        train, val, test = msrc_model._load_existing_split(data_root / dataset / f"sigma_{sigma:.2f}", dataset)
        cached_reference = None
        for parameter, (field, values, default) in PARAMETERS.items():
            for value in values:
                if value == default and cached_reference is not None:
                    metrics = cached_reference
                else:
                    cfg = replace(common.MiniConfig(seed=seed), **{field: value})
                    common.seed_everything(seed)
                    metrics = msrc_model.run_unified_multiscale_model(
                        train,
                        val,
                        test,
                        run_root / dataset / f"sigma_{sigma:.2f}" / f"{parameter}_{value}",
                        cfg,
                        msrc_model.WarningRule(),
                        msrc_model.LearnedReadoutConfig(useful_horizon=45, min_lead=0),
                        include_fast_aux=True,
                        use_prediction_aug=True,
                    )
                    if value == default:
                        cached_reference = metrics
                rows.append(
                    {
                        "parameter": parameter,
                        "parameter_value": value,
                        "is_reference": value == default,
                        "dataset": dataset,
                        "noise_sigma": sigma,
                        "auprc": metrics["auprc"],
                        "localization_mae": metrics["event_mae"],
                    }
                )
    frame = pd.DataFrame(rows)
    reference = frame[frame.is_reference].set_index(["dataset", "noise_sigma"])["auprc"]
    frame["auprc_retention"] = [row.auprc / reference.loc[(row.dataset, row.noise_sigma)] for row in frame.itertuples()]
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--import-completed", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "model_specification_results.csv"
    if args.import_completed:
        frame = import_completed(args.import_completed)
    elif args.execute:
        frame = execute(args.data_root, args.output_dir / "runs")
    else:
        frame = pd.read_csv(output)
    if len(frame) != 60 or frame.groupby(["parameter", "dataset", "noise_sigma"]).size().ne(3).any():
        raise ValueError("OFAT result must contain 3 values for 5 parameters in each of 4 conditions")
    frame.to_csv(output, index=False)
    print(f"validated {len(frame)} OFAT design rows")


if __name__ == "__main__":
    main()
