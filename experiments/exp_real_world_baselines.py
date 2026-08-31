from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
for item in [str(ROOT), str(ROOT)]:
    if item not in sys.path:
        sys.path.insert(0, item)

from experiments import common as real  # noqa: E402


DEFAULT_DATA_ROOT = ROOT / "data" / "processed" / "real"
DEFAULT_OUTPUT_ROOT = ROOT / "results" / "real_non_eeg_minimal"


def _copy_split_files(src_dir: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for name in (
        "train_series.npz",
        "val_series.npz",
        "test_series.npz",
        "train_windows.npz",
        "val_windows.npz",
        "test_windows.npz",
    ):
        shutil.copy2(src_dir / name, dst_dir / name)


def _flatten(metrics: dict[str, float]) -> dict[str, float]:
    return real.flatten_metrics(metrics) | {
        "accuracy": float(metrics.get("test_accuracy", metrics.get("accuracy", float("nan")))),
        "threshold": float(metrics.get("threshold", float("nan"))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real-data non-RC baselines from existing split directories.")
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--run-name", default="real_world_baselines")
    parser.add_argument("--datasets", default="")
    parser.add_argument("--models", default="rnn,lstm,pelt,ewsnet")
    parser.add_argument("--max-epochs", type=int, default=5)
    args = parser.parse_args()

    data_root = Path(args.data_root)
    output_root = real.ensure_dir(Path(args.output_root) / args.run_name)
    requested = [x.strip() for x in str(args.datasets).split(",") if x.strip()]
    models = [x.strip().lower() for x in str(args.models).split(",") if x.strip()]
    datasets = requested or sorted([p.name for p in data_root.iterdir() if p.is_dir()])

    cfg = real.MiniConfig(
        max_epochs=int(args.max_epochs),
        ewsnet_max_epochs=int(args.max_epochs),
    )
    suite_cfg = real.mini_suite_config(cfg)
    device = torch.device("cpu")

    rows: list[dict[str, object]] = []
    for dataset in datasets:
        src_dir = data_root / dataset
        if not src_dir.exists():
            print(f"skip missing dataset: {dataset}")
            continue
        work_dir = real.ensure_dir(output_root / "data" / dataset)
        _copy_split_files(src_dir, work_dir)
        for model in models:
            model_dir = real.ensure_dir(output_root / "results" / dataset / model)
            if model in {"rnn", "lstm"}:
                metrics = real.base.run_torch_model(model, work_dir, suite_cfg, device)
            elif model == "pelt":
                metrics = real.base.run_pelt_model(work_dir, suite_cfg, model_dir)
            elif model == "ewsnet":
                metrics = real.base.run_ewsnet_model(work_dir, suite_cfg, model_dir)
            else:
                raise ValueError(f"Unsupported non-RC model: {model}")
            row = {"dataset": dataset, "model": model, **_flatten(metrics)}
            rows.append(row)
            print(
                f"{dataset} {model}: auprc={row['auprc']:.4f}, "
                f"f1={row['f1']:.4f}, event_mae={row['event_mae']:.2f}"
            )

    summary = pd.DataFrame(rows)
    summary.to_csv(output_root / "summary.csv", index=False)
    print(f"saved {output_root}")


if __name__ == "__main__":
    main()
