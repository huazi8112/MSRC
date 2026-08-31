from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for item in [str(ROOT), str(ROOT), str(ROOT / "experiments")]:
    if item not in sys.path:
        sys.path.insert(0, item)

from experiments import real_ablation_models as five  # noqa: E402
from experiments import common as real  # noqa: E402
from experiments import msrc_model as slowfast  # noqa: E402


DEFAULT_DATA_ROOT = ROOT / "data" / "processed" / "real"
DEFAULT_OUTPUT_ROOT = ROOT / "results" / "real_non_eeg_minimal"


def _canonical_model_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    mapped = []
    name_map = {
        "raw": "raw",
        "rawpre": "raw-pre",
        "slownpre": "slow-only",
        "slowpre": "slow-only-pre",
        "two-stage": "two-stage",
        "slow-fast-no-pre": "slow-fast-no-pre",
    }
    for row in rows:
        row2 = dict(row)
        row2["model"] = name_map.get(str(row.get("model")), str(row.get("model")))
        mapped.append(row2)
    return mapped


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RC-family real-data models from existing split directories.")
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--run-name", default="real_world_msrc")
    parser.add_argument("--datasets", default="")
    parser.add_argument("--models", default="raw,raw-pre,slow-only,slow-only-pre,slow-fast")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    output_root = real.ensure_dir(Path(args.output_root) / args.run_name)
    requested = [x.strip() for x in str(args.datasets).split(",") if x.strip()]
    datasets = requested or sorted([p.name for p in data_root.iterdir() if p.is_dir()])
    models = {x.strip().lower() for x in str(args.models).split(",") if x.strip()}

    rc_cfg = real.MiniConfig()
    fusion_cfg = five.fusion.AblationConfig(seed=rc_cfg.seed, warning_useful_horizon=45)
    warning_rule = slowfast.WarningRule()
    readout_cfg = slowfast.LearnedReadoutConfig(useful_horizon=45, min_lead=0)

    rows: list[dict[str, object]] = []
    for dataset in datasets:
        split_root = data_root / dataset
        if not split_root.exists():
            print(f"skip missing dataset: {dataset}")
            continue
        train, val, test = slowfast._load_existing_split(split_root, dataset)
        model_root = real.ensure_dir(output_root / "results" / dataset / "real")

        five_names = set()
        if "raw" in models:
            five_names.add("raw")
        if "raw-pre" in models:
            five_names.add("rawpre")
        if "slow-only" in models:
            five_names.add("slownpre")
        if "slow-only-pre" in models:
            five_names.add("slowpre")
        if "two-stage" in models:
            five_names.add("two-stage")

        if five_names:
            local_rows: list[dict[str, object]] = []
            if "rawpre" in five_names:
                out_dir = five.fusion.ensure_dir(model_root / "raw_predict")
                metrics = five.run_rawpre(train, val, test, fusion_cfg, out_dir)
                local_rows.append({"model": "rawpre", "model_impl": "raw_predict", **metrics})
            if "raw" in five_names:
                out_dir = five.fusion.ensure_dir(model_root / "raw_noore")
                metrics = five.run_raw(train, val, test, fusion_cfg, out_dir)
                local_rows.append({"model": "raw", "model_impl": "raw_noore", **metrics})
            if {"slowpre", "slownpre", "two-stage"} & five_names:
                local_rows.extend(five.run_slow_variants(train, val, test, fusion_cfg, five_names, model_root))
            for row in _canonical_model_rows(local_rows):
                row["dataset"] = dataset
                rows.append(row)
                print(
                    f"{dataset} {row['model']}: auprc={float(row.get('auprc', float('nan'))):.4f}, "
                    f"f1={float(row.get('f1', float('nan'))):.4f}, event_mae={float(row.get('event_mae', float('nan'))):.2f}"
                )

        if "slow-fast" in models:
            out_dir = real.ensure_dir(model_root / "slow-fast")
            metrics = slowfast.run_unified_multiscale_model(
                train,
                val,
                test,
                out_dir,
                rc_cfg,
                warning_rule,
                readout_cfg,
                include_fast_aux=True,
            )
            row = {"dataset": dataset, "model": "slow-fast", **metrics}
            rows.append(row)
            print(
                f"{dataset} slow-fast: auprc={float(metrics.get('auprc', float('nan'))):.4f}, "
                f"f1={float(metrics.get('f1', float('nan'))):.4f}, event_mae={float(metrics.get('event_mae', float('nan'))):.2f}"
            )

        if "slow-fast-no-pre" in models:
            out_dir = real.ensure_dir(model_root / "slow-fast-no-pre")
            metrics = slowfast.run_unified_multiscale_model(
                train,
                val,
                test,
                out_dir,
                rc_cfg,
                warning_rule,
                readout_cfg,
                include_fast_aux=True,
                use_prediction_aug=False,
            )
            row = {"dataset": dataset, "model": "slow-fast-no-pre", **metrics}
            rows.append(row)
            print(
                f"{dataset} slow-fast-no-pre: auprc={float(metrics.get('auprc', float('nan'))):.4f}, "
                f"f1={float(metrics.get('f1', float('nan'))):.4f}, event_mae={float(metrics.get('event_mae', float('nan'))):.2f}"
            )

    summary = pd.DataFrame(rows)
    summary.to_csv(output_root / "summary.csv", index=False)
    print(f"saved {output_root}")


if __name__ == "__main__":
    main()
