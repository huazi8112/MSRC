from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from core.noise import add_noise_to_batch
from experiments.synthetic_suite import SuiteConfig, build_transfer_batches, save_raw_split


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASETS = ("bistable_2d_nongrad_light", "tilted_bistable")
DEFAULT_SIGMAS = tuple(float(x) for x in np.arange(0.02, 0.50 + 1e-9, 0.02))


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare deterministic colored-noise synthetic splits.")
    parser.add_argument("--output-root", default=str(ROOT / "data" / "processed" / "synthetic"))
    parser.add_argument("--datasets", default=",".join(DEFAULT_DATASETS))
    parser.add_argument("--noise-sigmas", default=",".join(f"{x:.2f}" for x in DEFAULT_SIGMAS))
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    datasets = tuple(x.strip() for x in args.datasets.split(",") if x.strip())
    unknown = sorted(set(datasets) - set(DEFAULT_DATASETS))
    if unknown:
        raise ValueError(f"Unsupported synthetic datasets: {unknown}")
    sigmas = tuple(float(x.strip()) for x in args.noise_sigmas.split(",") if x.strip())
    config = SuiteConfig(seed=int(args.seed), noise_sigmas=sigmas)
    output_root = Path(args.output_root).resolve()

    for dataset_index, dataset in enumerate(datasets):
        clean_splits = build_transfer_batches(config, dataset)
        for sigma_index, sigma in enumerate(sigmas):
            output_dir = output_root / dataset / f"sigma_{sigma:.2f}"
            output_dir.mkdir(parents=True, exist_ok=True)
            for split_index, (split_name, clean_batch) in enumerate(
                zip(("train", "val", "test"), clean_splits, strict=True)
            ):
                noisy = add_noise_to_batch(
                    clean_batch,
                    noise_type="colored",
                    sigma=sigma,
                    seed=config.seed + 1000 + dataset_index * 100 + sigma_index + split_index * 100,
                )
                save_raw_split(noisy, split_name, output_dir)

    manifest = {
        "datasets": datasets,
        "noise_sigmas": sigmas,
        "suite_config": asdict(config),
        "noise_model": "AR(1) colored noise, tau=12",
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Prepared synthetic splits under {output_root}")


if __name__ == "__main__":
    main()
