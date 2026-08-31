"""Run one paper-defined MSRC ablation on one frozen dataset condition."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from ablations import fit_raw, fit_raw_pre, fit_slow_only, fit_slow_only_pre
from ablations.raw import score as score_raw
from ablations.raw_pre import score as score_raw_pre
from ablations.slow_only import score as score_slow_only
from ablations.slow_only_pre import score as score_slow_only_pre
from experiments.exp_robustness_ablation import (
    AblationConfig,
    alpha_search_config,
    load_existing_batches,
    make_pipeline,
)


ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("raw", "raw-pre", "slow-only", "slow-only-pre")


def _flatten(rows: list[dict[str, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    labels = np.concatenate([np.asarray(row["labels"], dtype=int) for row in rows])
    scores = np.concatenate([np.asarray(row["scores"], dtype=float) for row in rows])
    valid = labels >= 0
    return labels[valid], scores[valid]


def _best_threshold(rows: list[dict[str, np.ndarray]]) -> float:
    labels, scores = _flatten(rows)
    candidates = np.unique(np.concatenate(([0.0, 0.5, 1.0], scores)))
    values = [f1_score(labels, scores >= threshold, zero_division=0) for threshold in candidates]
    return float(candidates[int(np.argmax(values))])


def _export_rows(rows: list[dict[str, np.ndarray]], output: Path) -> None:
    records: list[dict[str, object]] = []
    for row in rows:
        series_id = int(np.asarray(row["series_id"]).item())
        for index, label, score in zip(row["indices"], row["labels"], row["scores"]):
            records.append(
                {
                    "series_id": series_id,
                    "window_index": int(index),
                    "label": int(label),
                    "score": float(score),
                }
            )
    pd.DataFrame(records).to_csv(output, index=False)


def _localization_mae(rows: list[dict[str, np.ndarray]]) -> float:
    errors: list[float] = []
    for row in rows:
        if not len(row["scores"]) or "event_steps" not in row:
            continue
        predicted = float(row["indices"][int(np.argmax(row["scores"]))])
        truth = np.asarray(row["event_steps"], dtype=float)
        if truth.size:
            errors.append(float(np.min(np.abs(truth - predicted))))
    return float(np.mean(errors)) if errors else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--dataset", choices=("bistable_2d_nongrad_light", "tilted_bistable"), required=True)
    parser.add_argument("--sigma", type=float, required=True)
    parser.add_argument(
        "--data-root",
        default=str(ROOT / "data" / "processed" / "synthetic"),
    )
    parser.add_argument("--output-root", default=str(ROOT / "results" / "ablations"))
    args = parser.parse_args()

    config = AblationConfig()
    pipeline = make_pipeline(config)
    train, validation, test = load_existing_batches(
        Path(args.data_root),
        args.dataset,
        float(args.sigma),
    )
    scorers = {
        "raw": score_raw,
        "raw-pre": score_raw_pre,
        "slow-only": score_slow_only,
        "slow-only-pre": score_slow_only_pre,
    }
    if args.variant == "raw":
        bundle = fit_raw(train, pipeline)
    elif args.variant == "raw-pre":
        bundle = fit_raw_pre(
            train,
            pipeline,
            prediction_fraction=config.prediction_fraction,
        )
    elif args.variant == "slow-only":
        bundle = fit_slow_only(
            train,
            pipeline,
            alpha_config=alpha_search_config(config),
        )
    else:
        bundle = fit_slow_only_pre(
            train,
            pipeline,
            prediction_fraction=config.prediction_fraction,
            alpha_config=alpha_search_config(config),
        )
    score_function = scorers[args.variant]
    validation_rows = score_function(bundle, validation)
    threshold = _best_threshold(validation_rows)
    test_rows = score_function(bundle, test)
    labels, scores = _flatten(test_rows)

    output_dir = (
        Path(args.output_root)
        / args.dataset
        / f"sigma_{args.sigma:.2f}"
        / args.variant
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    _export_rows(test_rows, output_dir / "window_probabilities.csv")
    summary = {
        "variant": args.variant,
        "dataset": args.dataset,
        "noise_sigma": float(args.sigma),
        "threshold": threshold,
        "auroc": float(roc_auc_score(labels, scores)),
        "auprc": float(average_precision_score(labels, scores)),
        "f1": float(f1_score(labels, scores >= threshold, zero_division=0)),
        "event_mae": _localization_mae(test_rows),
        "alpha": float(getattr(bundle, "alpha", np.nan)),
    }
    pd.DataFrame([summary]).to_csv(output_dir / "summary.csv", index=False)
    (output_dir / "config.json").write_text(
        json.dumps(
            {
                "variant": args.variant,
                "dataset": args.dataset,
                "sigma": args.sigma,
                "pipeline": pipeline.__dict__,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
