from __future__ import annotations

import argparse
import math
import sys
import traceback
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
for item in [str(ROOT), str(ROOT), str(ROOT / "experiments")]:
    if item not in sys.path:
        sys.path.insert(0, item)

from experiments import common as real  # noqa: E402
from experiments import msrc_model as slowfast  # noqa: E402
from core.batch_experiment import BatchRCTPDConfig, _top_k_peak_indices  # noqa: E402
from core.multiscale import transform_batch_to_slow  # noqa: E402
from core.pipeline import build_classifier  # noqa: E402
from core.prediction_augmented_rctpd import (  # noqa: E402
    PredictionAugmentedRCTPDConfig,
    _build_fast_residual_batch,
    _observed_length,
    _prediction_suffix_length,
    _smooth_scores,
)  # noqa: E402
from core.prediction_detection import ReservoirOneStepPredictor  # noqa: E402


DEFAULT_DATA_ROOT = ROOT / "data" / "processed" / "synthetic"
DEFAULT_OUTPUT_DIR = ROOT / "results" / "parameter_sensitivity"
DEFAULT_DATASETS = ("bistable_2d_nongrad_light", "tilted_bistable")
DEFAULT_ALPHA_GRID = (0.01, 0.02, 0.04, 0.08, 0.16)
DEFAULT_RHO_GRID = (0.05, 0.10, 0.20, 0.30, 0.40)
DEFAULT_NOISE = 0.24


def _parse_floats(text: str) -> list[float]:
    return [float(item.strip()) for item in str(text).split(",") if item.strip()]


def _parse_ints(text: str) -> list[int]:
    return [int(item.strip()) for item in str(text).split(",") if item.strip()]


def _format_grid(values: list[float]) -> list[str]:
    return [f"{value:.2f}" for value in values]


def _run_detection_only(
    train,
    val,
    test,
    output_dir: Path,
    *,
    alpha: float,
    rho: float,
    seed: int,
    base_cfg: real.MiniConfig,
) -> dict[str, float]:
    real.ensure_dir(output_dir)
    cfg = replace(base_cfg, seed=int(seed), rc_prediction_fraction_slow=float(rho))
    pipeline = real.make_pipeline(cfg)
    batch_cfg = BatchRCTPDConfig(
        pipeline=pipeline,
        event_source="response_steps",
        test_stride=1,
        peak_tolerance=cfg.positive_radius,
        output_dir=str(output_dir),
    )
    slow_train = transform_batch_to_slow(train, alpha=float(alpha))
    slow_val = transform_batch_to_slow(val, alpha=float(alpha))
    slow_test = transform_batch_to_slow(test, alpha=float(alpha))
    fast_train = _build_fast_residual_batch(train, slow_train)
    fast_val = _build_fast_residual_batch(val, slow_val)
    fast_test = _build_fast_residual_batch(test, slow_test)

    fit_cfg = PredictionAugmentedRCTPDConfig(
        batch=batch_cfg,
        prediction_fraction=float(rho),
        score_smoothing_mode="causal_mean",
        score_smoothing_kernel=3,
        fast_gate_smooth_kernel=3,
    )
    slow_predictor, slow_extractor, slow_model, *_ = slowfast._fit_prediction_augmented_branch(slow_train, fit_cfg)
    fast_predictor = ReservoirOneStepPredictor(batch_cfg.pipeline)
    fast_predictor.fit(fast_train)

    train_rows_raw = slowfast._collect_unified_sequences(
        slow_train,
        fast_train,
        slow_extractor=slow_extractor,
        slow_model=slow_model,
        slow_predictor=slow_predictor,
        fast_predictor=fast_predictor,
        cfg=fit_cfg,
        use_prediction_aug=True,
    )
    train_fast = np.vstack([row["fast_features"][row["labels"] >= 0] for row in train_rows_raw])
    fast_mean = np.mean(train_fast, axis=0, keepdims=True)
    fast_std = np.std(train_fast, axis=0, keepdims=True)
    fast_std = np.where(fast_std < 1e-8, 1.0, fast_std)

    train_rows = slowfast._collect_unified_sequences(
        slow_train,
        fast_train,
        slow_extractor=slow_extractor,
        slow_model=slow_model,
        slow_predictor=slow_predictor,
        fast_predictor=fast_predictor,
        cfg=fit_cfg,
        fast_feature_mean=fast_mean,
        fast_feature_std=fast_std,
        use_prediction_aug=True,
    )
    val_rows = slowfast._collect_unified_sequences(
        slow_val,
        fast_val,
        slow_extractor=slow_extractor,
        slow_model=slow_model,
        slow_predictor=slow_predictor,
        fast_predictor=fast_predictor,
        cfg=fit_cfg,
        fast_feature_mean=fast_mean,
        fast_feature_std=fast_std,
        use_prediction_aug=True,
    )
    test_rows = slowfast._collect_unified_sequences(
        slow_test,
        fast_test,
        slow_extractor=slow_extractor,
        slow_model=slow_model,
        slow_predictor=slow_predictor,
        fast_predictor=fast_predictor,
        cfg=fit_cfg,
        fast_feature_mean=fast_mean,
        fast_feature_std=fast_std,
        use_prediction_aug=True,
    )

    x_train = []
    y_train = []
    for row in train_rows:
        valid = row["labels"] >= 0
        x_train.append(np.hstack([row["slow_features"][valid], row["fast_features"][valid]]))
        y_train.append(row["labels"][valid])
    X_train = np.vstack(x_train)
    y_train_vec = np.concatenate(y_train)
    model = build_classifier(batch_cfg.pipeline)
    model.fit(X_train, y_train_vec)

    val_y = []
    val_s = []
    for row in val_rows:
        features = np.hstack([row["slow_features"], row["fast_features"]])
        scores = _smooth_scores(
            model.predict_proba(features)[:, 1],
            kernel_size=int(fit_cfg.score_smoothing_kernel),
            mode=fit_cfg.score_smoothing_mode,
        )
        valid = row["labels"] >= 0
        val_y.append(row["labels"][valid])
        val_s.append(scores[valid])
    threshold = slowfast._best_threshold(np.concatenate(val_y), np.concatenate(val_s))

    prob_rows = []
    loc_rows = []
    test_y = []
    test_s = []
    event_errs = []
    for row in test_rows:
        features = np.hstack([row["slow_features"], row["fast_features"]])
        scores = _smooth_scores(
            model.predict_proba(features)[:, 1],
            kernel_size=int(fit_cfg.score_smoothing_kernel),
            mode=fit_cfg.score_smoothing_mode,
        )
        valid = row["labels"] >= 0
        test_y.append(row["labels"][valid])
        test_s.append(scores[valid])
        truth = row["truth"].astype(int)
        pred = _top_k_peak_indices(scores, row["indices"], max(1, truth.shape[0]))
        err = real._event_error(pred, truth)
        if np.isfinite(err):
            event_errs.append(float(err))
        sid = int(row["series_id"])
        loc_rows.append(
            {
                "series_id": sid,
                "predicted_event_step": float(pred[0]) if pred.size else math.nan,
                "true_event_step": float(np.min(truth)) if truth.size else math.nan,
                "localization_mae": float(err) if np.isfinite(err) else math.nan,
            }
        )
        for idx, label, score in zip(row["indices"], row["labels"], scores):
            prob_rows.append(
                {
                    "series_id": sid,
                    "score_index": int(idx),
                    "true_label": int(label),
                    "slow_fast_probability": float(score),
                    "pred_label": int(float(score) >= float(threshold)),
                }
            )

    y_true = np.concatenate(test_y)
    y_score = np.concatenate(test_s)
    pd.DataFrame(prob_rows).to_csv(output_dir / "window_probabilities.csv", index=False)
    pd.DataFrame(loc_rows).to_csv(output_dir / "localization.csv", index=False)

    return {
        "auroc": float(roc_auc_score(y_true, y_score)) if np.unique(y_true).size > 1 else math.nan,
        "auprc": float(average_precision_score(y_true, y_score)) if np.unique(y_true).size > 1 else math.nan,
        "mae": float(np.mean(event_errs)) if event_errs else math.nan,
        "threshold": float(threshold),
        "observed_len": float(_observed_length(batch_cfg.pipeline.window_size, float(rho))),
        "prediction_suffix_len": float(
            _prediction_suffix_length(batch_cfg.pipeline.window_size, batch_cfg.pipeline.forecast_horizon, float(rho))
        ),
        "n_train_samples": float(X_train.shape[0]),
        "n_features": float(X_train.shape[1]),
    }


def _write_notes(summary: pd.DataFrame, output_dir: Path, *, noise_level: float, seeds: list[int], datasets: list[str]) -> None:
    lines = [
        "# Alpha-Rho Sensitivity Notes",
        "",
        f"- Noise level: colored-noise intensity sigma = {noise_level:.2f}.",
        f"- Seeds: {', '.join(str(seed) for seed in seeds)}.",
        "- Pipeline: synthetic slow-fast detection pipeline with fixed existing train/validation/test splits; warning/readout metrics were not used.",
        "- Prediction fraction implementation: `observed_len = max(2, round(window_size * (1 - rho)))`, then clipped to at most `window_size - 1`; suffix length is `window_size + forecast_horizon - observed_len`.",
        "",
    ]
    for dataset in datasets:
        sub = summary[summary["dataset"] == dataset].copy()
        if sub.empty:
            continue
        best_auprc = sub.sort_values(["auprc_mean", "mae_mean"], ascending=[False, True]).iloc[0]
        best_mae = sub.sort_values(["mae_mean", "auprc_mean"], ascending=[True, False]).iloc[0]
        lines.extend(
            [
                f"## {dataset}",
                "",
                f"- Best AUPRC: alpha={best_auprc['alpha']:.2f}, rho={best_auprc['rho']:.2f}, AUPRC={best_auprc['auprc_mean']:.4f} ± {best_auprc['auprc_std']:.4f}, MAE={best_auprc['mae_mean']:.2f} ± {best_auprc['mae_std']:.2f}.",
                f"- Best MAE: alpha={best_mae['alpha']:.2f}, rho={best_mae['rho']:.2f}, MAE={best_mae['mae_mean']:.2f} ± {best_mae['mae_std']:.2f}, AUPRC={best_mae['auprc_mean']:.4f} ± {best_mae['auprc_std']:.4f}.",
            ]
        )
        alpha_mid = sub["alpha"].between(0.02, 0.08)
        rho_mid = sub["rho"].between(0.10, 0.30)
        mid = sub[alpha_mid & rho_mid]
        if not mid.empty:
            mid_rank_auprc = int((sub["auprc_mean"] > best_auprc["auprc_mean"] - 1e-12).sum())
            best_mid = mid.sort_values(["auprc_mean", "mae_mean"], ascending=[False, True]).iloc[0]
            trend = (
                "The strongest AUPRC setting lies in the middle alpha/rho range."
                if bool(alpha_mid.loc[best_auprc.name] and rho_mid.loc[best_auprc.name])
                else "A middle alpha/rho setting is competitive, but the top AUPRC is outside the middle range."
            )
            lines.append(
                f"- Middle-range trend: {trend} Best middle-range point is alpha={best_mid['alpha']:.2f}, rho={best_mid['rho']:.2f}, AUPRC={best_mid['auprc_mean']:.4f}, MAE={best_mid['mae_mean']:.2f}.",
            )
            lines.append(f"- AUPRC tie/top-count diagnostic: {mid_rank_auprc} grid point(s) match the top AUPRC within numerical tolerance.")
        lines.append("")
    (output_dir / "alpha_rho_sensitivity_notes.md").write_text("\n".join(lines), encoding="utf-8")


def _plot_heatmaps(summary: pd.DataFrame, output_dir: Path, *, alphas: list[float], rhos: list[float]) -> None:
    datasets = list(DEFAULT_DATASETS)
    titles = {
        "bistable_2d_nongrad_light": "2D non-gradient bistable",
        "tilted_bistable": "Tilted bistable",
    }
    auprc_min = float(np.nanmin(summary["auprc_mean"].to_numpy()))
    auprc_max = float(np.nanmax(summary["auprc_mean"].to_numpy()))
    mae_min = float(np.nanmin(summary["mae_mean"].to_numpy()))
    mae_max = float(np.nanmax(summary["mae_mean"].to_numpy()))

    fig, axes = plt.subplots(2, 2, figsize=(8.8, 7.2), constrained_layout=True)
    panels = [
        (axes[0, 0], datasets[0], "auprc_mean", "A", "AUPRC", "viridis", auprc_min, auprc_max, "{:.3f}"),
        (axes[0, 1], datasets[0], "mae_mean", "B", "MAE", "viridis_r", mae_min, mae_max, "{:.2f}"),
        (axes[1, 0], datasets[1], "auprc_mean", "C", "AUPRC", "viridis", auprc_min, auprc_max, "{:.3f}"),
        (axes[1, 1], datasets[1], "mae_mean", "D", "MAE", "viridis_r", mae_min, mae_max, "{:.2f}"),
    ]
    for ax, dataset, metric, letter, metric_label, cmap, vmin, vmax, fmt in panels:
        sub = summary[summary["dataset"] == dataset]
        grid = sub.pivot(index="rho", columns="alpha", values=metric).reindex(index=rhos, columns=alphas)
        arr = grid.to_numpy(dtype=float)
        im = ax.imshow(arr, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xticks(np.arange(len(alphas)), labels=_format_grid(alphas))
        ax.set_yticks(np.arange(len(rhos)), labels=_format_grid(rhos))
        ax.set_xlabel("EMA coefficient alpha")
        ax.set_ylabel("prediction fraction rho")
        ax.set_title(f"{letter}. {titles[dataset]} - {metric_label}", loc="left", fontsize=11, fontweight="bold")
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                value = arr[i, j]
                if np.isfinite(value):
                    color = "white" if (value - vmin) / (vmax - vmin + 1e-12) < 0.35 or (cmap.endswith("_r") and (value - vmin) / (vmax - vmin + 1e-12) > 0.65) else "black"
                    ax.text(j, i, fmt.format(value), ha="center", va="center", fontsize=8, color=color)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cbar.set_label(metric_label)

    for suffix in ("png", "pdf"):
        fig.savefig(output_dir / f"fig6_alpha_rho_heatmaps.{suffix}", dpi=300, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run detection-only MSRC alpha/rho sensitivity heatmaps.")
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--datasets", default=",".join(DEFAULT_DATASETS))
    parser.add_argument("--noise-level", type=float, default=DEFAULT_NOISE)
    parser.add_argument("--alphas", default=",".join(f"{x:.2f}" for x in DEFAULT_ALPHA_GRID))
    parser.add_argument("--rhos", default=",".join(f"{x:.2f}" for x in DEFAULT_RHO_GRID))
    parser.add_argument("--seeds", default="0")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    output_dir = real.ensure_dir(Path(args.output_dir))
    datasets = [item.strip() for item in str(args.datasets).split(",") if item.strip()]
    alphas = _parse_floats(args.alphas)
    rhos = _parse_floats(args.rhos)
    seeds = _parse_ints(args.seeds)
    condition = f"sigma_{float(args.noise_level):.2f}"
    base_cfg = real.MiniConfig()

    rows: list[dict[str, object]] = []
    for dataset in datasets:
        split_root = data_root / dataset / condition
        train, val, test = slowfast._load_existing_split(split_root, dataset)
        for seed in seeds:
            for alpha in alphas:
                for rho in rhos:
                    run_dir = output_dir / "runs" / dataset / condition / f"seed_{seed}" / f"alpha_{alpha:.2f}_rho_{rho:.2f}"
                    row: dict[str, object] = {
                        "dataset": dataset,
                        "noise_level": float(args.noise_level),
                        "alpha": float(alpha),
                        "rho": float(rho),
                        "seed": int(seed),
                        "auprc": math.nan,
                        "mae": math.nan,
                        "status": "ok",
                        "error": "",
                    }
                    try:
                        metrics = _run_detection_only(
                            train,
                            val,
                            test,
                            run_dir,
                            alpha=float(alpha),
                            rho=float(rho),
                            seed=int(seed),
                            base_cfg=base_cfg,
                        )
                        row.update(metrics)
                    except Exception as exc:  # keep failed grid points visible
                        row["status"] = "error"
                        row["error"] = f"{type(exc).__name__}: {exc}"
                        real.ensure_dir(run_dir)
                        (run_dir / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
                    rows.append(row)
                    pd.DataFrame(rows).to_csv(output_dir / "alpha_rho_sensitivity_results.csv", index=False)
                    print(
                        f"{dataset} {condition} seed={seed} alpha={alpha:.2f} rho={rho:.2f} "
                        f"status={row['status']} auprc={row['auprc']} mae={row['mae']}"
                    )

    results = pd.DataFrame(rows)
    results.to_csv(output_dir / "alpha_rho_sensitivity_results.csv", index=False)
    ok = results[results["status"] == "ok"].copy()
    summary = (
        ok.groupby(["dataset", "noise_level", "alpha", "rho"], as_index=False)
        .agg(
            auprc_mean=("auprc", "mean"),
            auprc_std=("auprc", "std"),
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            n_seeds=("seed", "nunique"),
        )
        .fillna({"auprc_std": 0.0, "mae_std": 0.0})
    )
    summary.to_csv(output_dir / "alpha_rho_sensitivity_summary.csv", index=False)
    _plot_heatmaps(summary, output_dir, alphas=alphas, rhos=rhos)
    _write_notes(summary, output_dir, noise_level=float(args.noise_level), seeds=seeds, datasets=datasets)
    print(f"saved outputs under {output_dir}")


if __name__ == "__main__":
    main()
