from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
for item in [str(ROOT), str(ROOT)]:
    if item not in sys.path:
        sys.path.insert(0, item)

from core.batch_experiment import BatchRCTPDConfig, _classification_labels  # noqa: E402
from core.batch_experiment import _event_steps  # noqa: E402
from core.data_schema import TimeSeriesBatch, TimeSeriesSample, TippingAnnotation  # noqa: E402
from core.multiscale import search_ema_alpha, transform_batch_to_slow  # noqa: E402
from core.noise import add_noise_to_batch  # noqa: E402
from core.pipeline import PipelineConfig, build_classifier, extract_sequence_features  # noqa: E402
from core.prediction_augmented_rctpd import (  # noqa: E402
    PredictionAugmentedRCTPDConfig,
    _build_fast_residual_batch,
    _fit_prediction_augmented_branch,
    _fuse_scores_with_fast_gate,
    _match_event_error,
    _match_first_alarm_error,
    _score_prediction_augmented_sample,
)
from core.prediction_detection import ReservoirOneStepPredictor, _window_fast_gate_signal  # noqa: E402
from core.transfer_synthetic import generate_bistable_2d_nongrad_light_dataset, generate_tilted_bistable_dataset  # noqa: E402


@dataclass(frozen=True)
class AblationConfig:
    seed: int = 17
    train_series: int = 30
    val_series: int = 8
    test_series: int = 8
    n_steps: int = 1000
    noise_sigmas: tuple[float, ...] = tuple(float(x) for x in np.arange(0.02, 0.50 + 1e-9, 0.02))
    warning_useful_horizon: int = 120
    prediction_fraction: float = 0.20
    alpha_min: float = 0.008
    alpha_max: float = 0.25
    n_alpha: int = 17
    reservoir_units: int = 120
    spectral_radius: float = 0.8
    leak_rate: float = 0.12
    ridge: float = 1e-5
    warmup: int = 5
    window_size: int = 45
    stride: int = 8
    forecast_horizon: int = 1
    n_estimators: int = 200
    random_state: int = 0
    gate_a: float = 1.0
    gate_b: float = 0.0
    gate_min: float = 0.1
    gate_max: float = 0.9
    fast_gate_smooth_kernel: int = 3


DATASETS = ("tilted_bistable", "bistable_2d_nongrad_light")
MODELS = ("raw_predict", "slow_predict", "two_stage_pre", "slow_nopre", "raw_noore")
DEFAULT_DATA_ROOT = ROOT / "data" / "processed" / "synthetic"
METRICS_FOR_PLOTS = (
    "auroc",
    "auprc",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "event_mae",
    "event_rmse",
    "first_alarm_mae",
    "first_alarm_signed_error",
    "warning_mean_lead_steps",
    "warning_hit_rate",
    "warning_false_alarm_rate",
)


def parse_args() -> tuple[AblationConfig, tuple[str, ...], tuple[float, ...], str | None, Path]:
    parser = argparse.ArgumentParser(description="Run raw-vs-full fusion warning ablation over transfer datasets.")
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--noise-sigmas", default="")
    parser.add_argument("--run-name", default="")
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT), help="Existing data root containing dataset/sigma_xx/*_series.npz.")
    parser.add_argument("--alpha-min", type=float, default=AblationConfig.alpha_min)
    parser.add_argument("--alpha-max", type=float, default=AblationConfig.alpha_max)
    parser.add_argument("--n-alpha", type=int, default=AblationConfig.n_alpha)
    args = parser.parse_args()
    datasets = tuple(x.strip() for x in args.datasets.split(",") if x.strip())
    if not datasets:
        datasets = DATASETS
    invalid = sorted(set(datasets) - set(DATASETS))
    if invalid:
        raise ValueError(f"Unsupported datasets: {', '.join(invalid)}")
    noise_sigmas = tuple(float(x.strip()) for x in args.noise_sigmas.split(",") if x.strip()) or AblationConfig().noise_sigmas
    cfg = AblationConfig(alpha_min=float(args.alpha_min), alpha_max=float(args.alpha_max), n_alpha=int(args.n_alpha))
    return cfg, datasets, noise_sigmas, (args.run_name.strip() or None), Path(args.data_root)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_pipeline(cfg: AblationConfig) -> PipelineConfig:
    return PipelineConfig(
        reservoir_units=cfg.reservoir_units,
        spectral_radius=cfg.spectral_radius,
        leak_rate=cfg.leak_rate,
        ridge=cfg.ridge,
        warmup=cfg.warmup,
        seed=cfg.seed,
        window_size=cfg.window_size,
        stride=cfg.stride,
        forecast_horizon=cfg.forecast_horizon,
        n_estimators=cfg.n_estimators,
        random_state=cfg.random_state,
    )


def alpha_search_config(cfg: AblationConfig):
    from core.multiscale import AlphaSearchConfig  # noqa: E402

    return AlphaSearchConfig(
        alpha_min=cfg.alpha_min,
        alpha_max=cfg.alpha_max,
        n_alpha=cfg.n_alpha,
        low_band_fraction=0.10,
        max_lag=20,
        min_variance_ratio=0.10,
    )


def build_transfer_batches(cfg: AblationConfig, dataset_name: str):
    builder = generate_tilted_bistable_dataset if dataset_name == "tilted_bistable" else generate_bistable_2d_nongrad_light_dataset
    return (
        builder(n_series=cfg.train_series, n_steps=cfg.n_steps, forcing_range=(280, 640), seed=cfg.seed + 10),
        builder(n_series=cfg.val_series, n_steps=cfg.n_steps, forcing_range=(280, 640), seed=cfg.seed + 11),
        builder(n_series=cfg.test_series, n_steps=cfg.n_steps, forcing_range=(280, 640), seed=cfg.seed + 12),
    )


def load_series_npz(path: Path, *, dataset_name: str, sigma: float, split_name: str) -> TimeSeriesBatch:
    if not path.exists():
        raise FileNotFoundError(f"Missing split file: {path}")
    data = np.load(path, allow_pickle=True)
    values = np.asarray(data["values"], dtype=float)
    event_steps = np.asarray(data["event_steps"], dtype=int)
    dts = np.asarray(data["dts"], dtype=float)
    if values.ndim != 3:
        raise ValueError(f"{path} values must have shape (N, T, C), got {values.shape}")
    if event_steps.shape[0] != values.shape[0]:
        raise ValueError(f"{path} event_steps length does not match values.")
    if dts.shape[0] != values.shape[0]:
        raise ValueError(f"{path} dts length does not match values.")

    samples = []
    for sample_idx in range(values.shape[0]):
        dt = float(dts[sample_idx])
        n_steps = int(values.shape[1])
        samples.append(
            TimeSeriesSample(
                values=values[sample_idx],
                time=np.arange(n_steps, dtype=float) * dt,
                dt=dt,
                annotations=TippingAnnotation(response_steps=(int(event_steps[sample_idx]),)),
                metadata={
                    "dataset_name": dataset_name,
                    "noise_sigma": float(sigma),
                    "split": split_name,
                    "series_id": int(sample_idx),
                    "source_npz": str(path),
                },
            )
        )
    return TimeSeriesBatch(
        samples=tuple(samples),
        metadata={
            "dataset_name": dataset_name,
            "noise_sigma": float(sigma),
            "split": split_name,
            "source_npz": str(path),
        },
    )


def load_existing_batches(data_root: Path, dataset_name: str, sigma: float) -> tuple[TimeSeriesBatch, TimeSeriesBatch, TimeSeriesBatch]:
    sigma_dir = data_root / dataset_name / f"sigma_{sigma:.2f}"
    return (
        load_series_npz(sigma_dir / "train_series.npz", dataset_name=dataset_name, sigma=sigma, split_name="train"),
        load_series_npz(sigma_dir / "val_series.npz", dataset_name=dataset_name, sigma=sigma, split_name="val"),
        load_series_npz(sigma_dir / "test_series.npz", dataset_name=dataset_name, sigma=sigma, split_name="test"),
    )


def save_rows(rows: list[dict[str, float]], path: Path) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def best_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    from sklearn.metrics import f1_score

    thresholds = np.linspace(0.1, 0.9, 81)
    best_t = 0.5
    best_f1 = -1.0
    for t in thresholds:
        pred = (probs >= t).astype(int)
        score = f1_score(y_true, pred, zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_t = float(t)
    return best_t


def select_threshold_from_sequences(sequences: list[dict[str, np.ndarray]]) -> float:
    labels = [row["valid_labels"] for row in sequences if np.asarray(row["valid_labels"]).size]
    scores = [row["valid_scores"] for row in sequences if np.asarray(row["valid_scores"]).size]
    if not labels or not scores:
        return 0.5
    y_true = np.concatenate(labels)
    probs = np.concatenate(scores)
    if y_true.size == 0 or np.unique(y_true).size < 2:
        return 0.5
    return best_threshold(y_true, probs)


def compute_detection_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, float]:
    from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

    pred = (probs >= threshold).astype(int)
    return {
        "auroc": float(roc_auc_score(y_true, probs)) if np.unique(y_true).size > 1 else float("nan"),
        "auprc": float(average_precision_score(y_true, probs)) if np.unique(y_true).size > 1 else float("nan"),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, pred)),
    }


def _smooth_curve(scores: np.ndarray, kernel: int = 3) -> np.ndarray:
    values = np.asarray(scores, dtype=float)
    if values.size == 0 or kernel <= 1:
        return values.copy()
    pad = kernel // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    filt = np.ones(kernel, dtype=float) / float(kernel)
    return np.convolve(padded, filt, mode="valid")


def _first_robust_alarm(scores: np.ndarray, indices: np.ndarray, threshold: float, *, warmup_windows: int = 4) -> float:
    """
    A naive "first score >= threshold" rule fires on the very first available
    window whenever the classifier assigns a high left-boundary score. That is
    exactly what caused raw / slow-only-pre runs to alarm at the beginning of
    the sequence.

    To avoid boundary-triggered false alarms at run time, we require the first
    warning to be a non-boundary local peak after a short causal warm-up.
    If no such peak exists, we fall back to the first threshold crossing after
    the warm-up, but we never allow the very first window to define the alarm.
    """
    scores = np.asarray(scores, dtype=float)
    indices = np.asarray(indices, dtype=float)
    if scores.size == 0 or indices.size != scores.size:
        return float("nan")

    smooth = _smooth_curve(scores, kernel=3)
    start = int(max(1, warmup_windows))
    stop = int(scores.shape[0] - 1)
    if stop <= start:
        crossings = np.flatnonzero(scores[start:] >= threshold)
        if crossings.size == 0:
            return float("nan")
        return float(indices[start + int(crossings[0])])

    for pos in range(start, stop):
        if scores[pos] < threshold:
            continue
        if smooth[pos] >= smooth[pos - 1] and smooth[pos] >= smooth[pos + 1]:
            return float(indices[pos])

    crossings = np.flatnonzero(scores[start:] >= threshold)
    if crossings.size == 0:
        return float("nan")
    return float(indices[start + int(crossings[0])])


def plot_alarm_score(
    *,
    sample,
    score_indices: np.ndarray,
    score_values: np.ndarray,
    predicted_event_step: float,
    true_event_step: float,
    first_alarm_step: float,
    threshold: float,
    output_path: Path,
    title: str,
) -> None:
    t = np.asarray(sample.time, dtype=float)
    y = np.asarray(sample.values[:, 0], dtype=float)

    fig, axes = plt.subplots(2, 1, figsize=(12.8, 7.2), sharex=True, gridspec_kw={"height_ratios": [1.1, 1.0]})
    ax_sig, ax_score = axes

    ax_sig.plot(t, y, lw=1.4, color="black", label="signal[ch0]")
    ax_sig.axvline(true_event_step * sample.dt, color="tab:green", linestyle="--", linewidth=1.2, label="true event")
    if np.isfinite(predicted_event_step):
        ax_sig.axvline(predicted_event_step * sample.dt, color="tab:red", linestyle="-.", linewidth=1.2, label="pred event")
    if np.isfinite(first_alarm_step):
        ax_sig.axvline(first_alarm_step * sample.dt, color="tab:orange", linestyle=":", linewidth=1.2, label="first alarm")
    ax_sig.set_ylabel("signal")
    ax_sig.set_title(title)
    ax_sig.grid(True, alpha=0.25)
    ax_sig.legend(loc="best")

    ax_score.plot(score_indices * sample.dt, score_values, lw=1.6, color="tab:blue", label="risk / score curve")
    ax_score.axhline(threshold, color="tab:purple", linestyle="--", linewidth=1.0, label="threshold")
    ax_score.axvline(true_event_step * sample.dt, color="tab:green", linestyle="--", linewidth=1.2, label="true event")
    if np.isfinite(predicted_event_step):
        ax_score.axvline(predicted_event_step * sample.dt, color="tab:red", linestyle="-.", linewidth=1.2, label="pred event")
    if np.isfinite(first_alarm_step):
        ax_score.axvline(first_alarm_step * sample.dt, color="tab:orange", linestyle=":", linewidth=1.2, label="first alarm")
    ax_score.set_xlabel("time")
    ax_score.set_ylabel("score")
    ax_score.grid(True, alpha=0.25)
    ax_score.legend(loc="best")

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def summarize_sequences(
    *,
    sequences: list[dict[str, np.ndarray]],
    test_batch,
    threshold: float,
    useful_horizon: int,
    output_dir: Path,
    title_prefix: str,
) -> dict[str, float]:
    ensure_dir(output_dir)
    sample_plot_dir = ensure_dir(output_dir / "sample_plots")
    y_true_all = []
    y_score_all = []
    loc_rows = []
    warn_rows = []
    prob_rows = []
    event_mae = []
    event_rmse = []
    event_signed = []
    first_alarm_mae = []
    first_alarm_signed = []
    warning_leads = []
    warning_hits = []
    warning_false = []
    gate_lambda_all = []
    fast_z_all = []

    for row in sequences:
        valid_labels = np.asarray(row["valid_labels"], dtype=int)
        valid_scores = np.asarray(row["valid_scores"], dtype=float)
        if valid_labels.size:
            y_true_all.append(valid_labels)
            y_score_all.append(valid_scores)

        pred_steps = np.asarray(row["predicted_steps"], dtype=float)
        truth = np.asarray(row["truth"], dtype=float)
        mae, rmse, signed = _match_event_error(pred_steps.astype(int), truth.astype(int))
        if np.isfinite(mae):
            event_mae.append(float(mae))
            event_rmse.append(float(rmse))
            event_signed.append(float(signed))

        first_alarm = float(row["first_alarm_step"])
        fa_mae, fa_signed = _match_first_alarm_error(first_alarm, truth.astype(int))
        if np.isfinite(fa_mae):
            first_alarm_mae.append(float(fa_mae))
            first_alarm_signed.append(float(fa_signed))

        lead = float(np.min(truth) - first_alarm) if np.isfinite(first_alarm) else float("nan")
        hit = float(np.isfinite(first_alarm) and first_alarm <= np.min(truth) and first_alarm >= np.min(truth) - useful_horizon)
        false_alarm = float(np.isfinite(first_alarm) and first_alarm < np.min(truth) - useful_horizon)
        if np.isfinite(lead):
            warning_leads.append(lead)
            warning_hits.append(hit)
            warning_false.append(false_alarm)

        loc_rows.append(
            {
                "series_id": row["series_id"],
                "predicted_event_step": float(pred_steps[0]) if pred_steps.size else float("nan"),
                "true_event_step": float(np.min(truth)),
                "localization_mae": float(mae) if np.isfinite(mae) else float("nan"),
                "first_alarm_step": first_alarm,
                "first_alarm_signed_error": float(fa_signed) if np.isfinite(fa_signed) else float("nan"),
            }
        )
        warn_rows.append(
            {
                "series_id": row["series_id"],
                "true_event_step": float(np.min(truth)),
                "predicted_event_step": float(pred_steps[0]) if pred_steps.size else float("nan"),
                "first_warning_center": first_alarm,
                "first_warning_window_start": float(first_alarm - 22) if np.isfinite(first_alarm) else float("nan"),
                "first_warning_window_end": float(first_alarm + 22) if np.isfinite(first_alarm) else float("nan"),
                "warning_lead_steps": lead,
                "warning_hit": hit,
                "warning_false_alarm": false_alarm,
            }
        )
        for idx, label, score in zip(row["indices"], row["labels"], row["scores"]):
            prob_rows.append(
                {
                    "series_id": row["series_id"],
                    "window_start": int(idx - 22),
                    "window_end": int(idx + 22),
                    "center_idx": int(idx),
                    "true_label": int(label),
                    "probability": float(score),
                    "pred_label": int(score >= threshold),
                }
            )

        if "gate_lambdas" in row:
            gate_lambda_all.extend(np.asarray(row["gate_lambdas"], dtype=float).tolist())
        if "fast_z" in row:
            fast_z_all.extend(np.asarray(row["fast_z"], dtype=float).tolist())

        sample = test_batch.samples[int(row["series_id"])]
        plot_alarm_score(
            sample=sample,
            score_indices=np.asarray(row["indices"], dtype=float),
            score_values=np.asarray(row["scores"], dtype=float),
            predicted_event_step=float(pred_steps[0]) if pred_steps.size else float("nan"),
            true_event_step=float(np.min(truth)),
            first_alarm_step=first_alarm,
            threshold=threshold,
            output_path=sample_plot_dir / f"test_sample_{int(row['series_id']):02d}.png",
            title=f"{title_prefix} | sample {int(row['series_id']):02d}",
        )

    y_true = np.concatenate(y_true_all) if y_true_all else np.empty((0,), dtype=int)
    y_score = np.concatenate(y_score_all) if y_score_all else np.empty((0,), dtype=float)
    det = compute_detection_metrics(y_true, y_score, threshold) if y_true.size else {k: float("nan") for k in ("auroc", "auprc", "precision", "recall", "f1", "accuracy")}

    save_rows(loc_rows, output_dir / "localization.csv")
    save_rows(warn_rows, output_dir / "warning_positions.csv")
    pd.DataFrame(prob_rows).to_csv(output_dir / "window_probabilities.csv", index=False)

    return {
        **det,
        "event_mae": float(np.mean(event_mae)) if event_mae else float("nan"),
        "event_rmse": float(np.mean(event_rmse)) if event_rmse else float("nan"),
        "event_signed_error": float(np.mean(event_signed)) if event_signed else float("nan"),
        "first_alarm_mae": float(np.mean(first_alarm_mae)) if first_alarm_mae else float("nan"),
        "first_alarm_signed_error": float(np.mean(first_alarm_signed)) if first_alarm_signed else float("nan"),
        "warning_mean_lead_steps": float(np.mean(warning_leads)) if warning_leads else float("nan"),
        "warning_hit_rate": float(np.mean(warning_hits)) if warning_hits else 0.0,
        "warning_false_alarm_rate": float(np.mean(warning_false)) if warning_false else 0.0,
        "threshold": float(threshold),
        "gate_lambda_mean": float(np.mean(gate_lambda_all)) if gate_lambda_all else float("nan"),
        "gate_lambda_std": float(np.std(gate_lambda_all)) if gate_lambda_all else float("nan"),
        "fast_z_mean": float(np.mean(fast_z_all)) if fast_z_all else float("nan"),
        "fast_z_std": float(np.std(fast_z_all)) if fast_z_all else float("nan"),
        "sample_plot_dir": str(sample_plot_dir),
    }


def collect_pred_sequences(batch, predictor, extractor, model, fit_cfg: PredictionAugmentedRCTPDConfig, threshold: float) -> list[dict[str, np.ndarray]]:
    rows = []
    for sample_idx, sample in enumerate(batch.samples):
        seq, labels, scores = _score_prediction_augmented_sample(sample, predictor, extractor, model, fit_cfg)
        valid = labels >= 0
        truth = np.asarray(_event_steps(sample, fit_cfg.batch.event_source), dtype=np.int64)
        pred = np.asarray([seq.indices[int(np.argmax(scores))]], dtype=int) if scores.size else np.empty((0,), dtype=int)
        first_alarm = _first_robust_alarm(scores, seq.indices, threshold)
        rows.append(
            {
                "series_id": sample_idx,
                "indices": seq.indices.astype(np.int64),
                "labels": labels.astype(np.int64),
                "scores": scores.astype(np.float64),
                "valid_labels": labels[valid].astype(np.int64),
                "valid_scores": scores[valid].astype(np.float64),
                "truth": truth,
                "predicted_steps": pred,
                "first_alarm_step": first_alarm,
            }
        )
    return rows


def fit_raw_predict(train_batch, cfg: AblationConfig, output_dir: Path):
    fit_cfg = PredictionAugmentedRCTPDConfig(
        batch=BatchRCTPDConfig(pipeline=make_pipeline(cfg), event_source="response_steps", test_stride=1, output_dir=str(output_dir)),
        prediction_fraction=cfg.prediction_fraction,
    )
    predictor, extractor, model, *_ = _fit_prediction_augmented_branch(train_batch, fit_cfg)
    return fit_cfg, predictor, extractor, model


def collect_raw_predict(batch, fit_cfg, predictor, extractor, model, threshold: float) -> list[dict[str, np.ndarray]]:
    return collect_pred_sequences(batch, predictor, extractor, model, fit_cfg, threshold)


def fit_rc_classifier(train_batch, cfg: AblationConfig, output_dir: Path, family: str):
    fit_cfg = BatchRCTPDConfig(
        pipeline=make_pipeline(cfg),
        event_source="response_steps",
        test_stride=1,
        output_dir=str(output_dir),
    )
    x_parts = []
    y_parts = []
    for sample in train_batch.samples:
        seq = extract_sequence_features(sample, fit_cfg.pipeline, family)
        labels = _classification_labels(sample, seq.indices, fit_cfg)
        valid = labels >= 0
        x_parts.append(seq.features[valid])
        y_parts.append(labels[valid])
    X_train = np.vstack(x_parts)
    y_train = np.concatenate(y_parts)
    model = build_classifier(fit_cfg.pipeline)
    model.fit(X_train, y_train)
    return fit_cfg, model


def collect_rc_classifier(batch, fit_cfg: BatchRCTPDConfig, model, family: str, threshold: float) -> list[dict[str, np.ndarray]]:
    rows = []
    for sample_idx, sample in enumerate(batch.samples):
        seq = extract_sequence_features(sample, fit_cfg.pipeline, family)
        labels = _classification_labels(sample, seq.indices, fit_cfg)
        scores = model.predict_proba(seq.features)[:, 1]
        valid = labels >= 0
        truth = np.asarray(_event_steps(sample, fit_cfg.event_source), dtype=np.int64)
        pred = np.asarray([seq.indices[int(np.argmax(scores))]], dtype=int) if scores.size else np.empty((0,), dtype=int)
        first_alarm = _first_robust_alarm(scores, seq.indices, threshold)
        rows.append(
            {
                "series_id": sample_idx,
                "indices": seq.indices.astype(np.int64),
                "labels": labels.astype(np.int64),
                "scores": scores.astype(np.float64),
                "valid_labels": labels[valid].astype(np.int64),
                "valid_scores": scores[valid].astype(np.float64),
                "truth": truth,
                "predicted_steps": pred,
                "first_alarm_step": first_alarm,
            }
        )
    return rows


def fit_full_fusion(raw_train, slow_train, cfg: AblationConfig, output_dir: Path, raw_bundle=None):
    fit_cfg = PredictionAugmentedRCTPDConfig(
        batch=BatchRCTPDConfig(pipeline=make_pipeline(cfg), event_source="response_steps", test_stride=1, output_dir=str(output_dir)),
        prediction_fraction=cfg.prediction_fraction,
        use_fast_gate_fusion=True,
        gate_a=cfg.gate_a,
        gate_b=cfg.gate_b,
        gate_min=cfg.gate_min,
        gate_max=cfg.gate_max,
        fast_gate_smooth_kernel=cfg.fast_gate_smooth_kernel,
        raw_train_batch=raw_train,
        raw_test_batch=raw_train,
    )
    slow_predictor, slow_extractor, slow_model, *_ = _fit_prediction_augmented_branch(slow_train, fit_cfg)
    if raw_bundle is None:
        raw_predictor, raw_extractor, raw_model, *_ = _fit_prediction_augmented_branch(raw_train, fit_cfg)
    else:
        raw_predictor, raw_extractor, raw_model = raw_bundle
    fast_train = _build_fast_residual_batch(raw_train, slow_train)
    fast_predictor = ReservoirOneStepPredictor(fit_cfg.batch.pipeline)
    fast_predictor.fit(fast_train)
    return fit_cfg, slow_predictor, slow_extractor, slow_model, raw_predictor, raw_extractor, raw_model, fast_predictor


def collect_full_fusion(
    raw_batch,
    slow_batch,
    fit_cfg,
    slow_predictor,
    slow_extractor,
    slow_model,
    raw_predictor,
    raw_extractor,
    raw_model,
    fast_predictor,
    threshold: float,
) -> list[dict[str, np.ndarray]]:
    rows = []
    fast_batch = _build_fast_residual_batch(raw_batch, slow_batch)
    for sample_idx, (raw_sample, slow_sample, fast_sample) in enumerate(zip(raw_batch.samples, slow_batch.samples, fast_batch.samples)):
        slow_seq, labels, slow_scores = _score_prediction_augmented_sample(slow_sample, slow_predictor, slow_extractor, slow_model, fit_cfg)
        raw_seq, _raw_labels, raw_scores = _score_prediction_augmented_sample(raw_sample, raw_predictor, raw_extractor, raw_model, fit_cfg)
        fast_indices, _fast_mae, z_fast = _window_fast_gate_signal(fast_predictor, fast_sample.values, fit_cfg)
        fused_indices, fused_scores, gate_lambdas = _fuse_scores_with_fast_gate(
            slow_seq.indices,
            slow_scores,
            raw_seq.indices,
            raw_scores,
            fast_indices,
            z_fast,
            gate_a=fit_cfg.gate_a,
            gate_b=fit_cfg.gate_b,
            gate_min=fit_cfg.gate_min,
            gate_max=fit_cfg.gate_max,
        )
        valid = labels >= 0
        truth = np.asarray(_event_steps(slow_sample, fit_cfg.batch.event_source), dtype=np.int64)
        pred = np.asarray([fused_indices[int(np.argmax(fused_scores))]], dtype=int) if fused_scores.size else np.empty((0,), dtype=int)
        first_alarm = np.nan
        crossings = np.flatnonzero(fused_scores >= threshold)
        if crossings.size:
            first_alarm = float(fused_indices[int(crossings[0])])
        rows.append(
            {
                "series_id": sample_idx,
                "indices": fused_indices.astype(np.int64),
                "labels": labels.astype(np.int64),
                "scores": fused_scores.astype(np.float64),
                "valid_labels": labels[valid].astype(np.int64),
                "valid_scores": fused_scores[valid].astype(np.float64),
                "truth": truth,
                "predicted_steps": pred,
                "first_alarm_step": first_alarm,
                "gate_lambdas": np.asarray(gate_lambdas, dtype=float),
                "fast_z": np.asarray(z_fast, dtype=float),
            }
        )
    return rows


def write_split_arrays(batch, split_name: str, out_dir: Path) -> None:
    values = np.stack([np.asarray(sample.values, dtype=np.float32) for sample in batch.samples], axis=0)
    event_steps = np.asarray([int(sample.annotations.response_steps[0]) for sample in batch.samples], dtype=np.int64)
    dts = np.asarray([float(sample.dt) for sample in batch.samples], dtype=np.float32)
    np.savez_compressed(out_dir / f"{split_name}_series.npz", values=values, event_steps=event_steps, dts=dts)


def plot_metric_trends(summary_df: pd.DataFrame, dataset_name: str, output_path: Path) -> None:
    fig, axes = plt.subplots(4, 4, figsize=(18, 16), sharex=True)
    axes = axes.ravel()
    for ax, metric in zip(axes, METRICS_FOR_PLOTS):
        for model_name in MODELS:
            sub = summary_df[(summary_df["dataset_name"] == dataset_name) & (summary_df["model"] == model_name)].sort_values("noise_sigma")
            ax.plot(sub["noise_sigma"], sub[metric], marker="o", linewidth=1.4, label=model_name)
        ax.set_title(metric)
        ax.grid(True, alpha=0.25)
    for ax in axes[len(METRICS_FOR_PLOTS):]:
        ax.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=2)
    fig.suptitle(f"{dataset_name}: noise-metric trends")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def run_one_sigma(
    *,
    cfg: AblationConfig,
    dataset_name: str,
    sigma: float,
    train_batch,
    val_batch,
    test_batch,
    out_root: Path,
    dataset_idx: int,
    sigma_idx: int,
) -> list[dict[str, object]]:
    sigma_tag = f"sigma_{sigma:.2f}"
    run_rows: list[dict[str, object]] = []
    model_root = ensure_dir(out_root / "results" / dataset_name / sigma_tag)

    raw_dir = ensure_dir(model_root / "raw_predict")
    raw_fit_cfg, raw_predictor, raw_extractor, raw_model = fit_raw_predict(train_batch, cfg, raw_dir)
    raw_val_sequences = collect_raw_predict(val_batch, raw_fit_cfg, raw_predictor, raw_extractor, raw_model, threshold=0.5)
    raw_threshold = select_threshold_from_sequences(raw_val_sequences)
    raw_test_sequences = collect_raw_predict(test_batch, raw_fit_cfg, raw_predictor, raw_extractor, raw_model, threshold=raw_threshold)
    raw_metrics = summarize_sequences(
        sequences=raw_test_sequences,
        test_batch=test_batch,
        threshold=raw_threshold,
        useful_horizon=cfg.warning_useful_horizon,
        output_dir=raw_dir,
        title_prefix="Raw prediction-augmented RC-TPD",
    )
    run_rows.append({"dataset_name": dataset_name, "noise_sigma": float(sigma), "model": "raw_predict", **raw_metrics})

    alpha_result = search_ema_alpha(train_batch, alpha_search_config(cfg))
    best_alpha = float(alpha_result.best_alpha)
    alpha_rows = [asdict(row) for row in alpha_result.candidates]
    pd.DataFrame(alpha_rows).to_csv(model_root / "alpha_search.csv", index=False)
    (model_root / "alpha_search.json").write_text(json.dumps(alpha_rows, indent=2), encoding="utf-8")
    slow_train = transform_batch_to_slow(train_batch, alpha=best_alpha)
    slow_val = transform_batch_to_slow(val_batch, alpha=best_alpha)
    slow_test = transform_batch_to_slow(test_batch, alpha=best_alpha)

    slow_pred_dir = ensure_dir(model_root / "slow_predict")
    slow_fit_cfg, slow_predictor_standalone, slow_extractor_standalone, slow_model_standalone = fit_raw_predict(
        slow_train,
        cfg,
        slow_pred_dir,
    )
    slow_val_sequences = collect_raw_predict(
        slow_val,
        slow_fit_cfg,
        slow_predictor_standalone,
        slow_extractor_standalone,
        slow_model_standalone,
        threshold=0.5,
    )
    slow_threshold = select_threshold_from_sequences(slow_val_sequences)
    slow_test_sequences = collect_raw_predict(
        slow_test,
        slow_fit_cfg,
        slow_predictor_standalone,
        slow_extractor_standalone,
        slow_model_standalone,
        threshold=slow_threshold,
    )
    slow_metrics = summarize_sequences(
        sequences=slow_test_sequences,
        test_batch=slow_test,
        threshold=slow_threshold,
        useful_horizon=cfg.warning_useful_horizon,
        output_dir=slow_pred_dir,
        title_prefix="Slow prediction-augmented RC-TPD",
    )
    run_rows.append(
        {
            "dataset_name": dataset_name,
            "noise_sigma": float(sigma),
            "model": "slow_predict",
            "best_alpha": best_alpha,
            **slow_metrics,
        }
    )

    slow_nopre_dir = ensure_dir(model_root / "slow_nopre")
    slow_nopre_fit_cfg, slow_nopre_model = fit_rc_classifier(slow_train, cfg, slow_nopre_dir, family="delta_wout")
    slow_nopre_val_sequences = collect_rc_classifier(slow_val, slow_nopre_fit_cfg, slow_nopre_model, "delta_wout", threshold=0.5)
    slow_nopre_threshold = select_threshold_from_sequences(slow_nopre_val_sequences)
    slow_nopre_test_sequences = collect_rc_classifier(
        slow_test,
        slow_nopre_fit_cfg,
        slow_nopre_model,
        "delta_wout",
        threshold=slow_nopre_threshold,
    )
    slow_nopre_metrics = summarize_sequences(
        sequences=slow_nopre_test_sequences,
        test_batch=slow_test,
        threshold=slow_nopre_threshold,
        useful_horizon=cfg.warning_useful_horizon,
        output_dir=slow_nopre_dir,
        title_prefix="Slow RC-TPD without prediction",
    )
    run_rows.append(
        {
            "dataset_name": dataset_name,
            "noise_sigma": float(sigma),
            "model": "slow_nopre",
            "best_alpha": best_alpha,
            **slow_nopre_metrics,
        }
    )

    raw_noore_dir = ensure_dir(model_root / "raw_noore")
    raw_noore_fit_cfg, raw_noore_model = fit_rc_classifier(train_batch, cfg, raw_noore_dir, family="raw_window")
    raw_noore_val_sequences = collect_rc_classifier(val_batch, raw_noore_fit_cfg, raw_noore_model, "raw_window", threshold=0.5)
    raw_noore_threshold = select_threshold_from_sequences(raw_noore_val_sequences)
    raw_noore_test_sequences = collect_rc_classifier(
        test_batch,
        raw_noore_fit_cfg,
        raw_noore_model,
        "raw_window",
        threshold=raw_noore_threshold,
    )
    raw_noore_metrics = summarize_sequences(
        sequences=raw_noore_test_sequences,
        test_batch=test_batch,
        threshold=raw_noore_threshold,
        useful_horizon=cfg.warning_useful_horizon,
        output_dir=raw_noore_dir,
        title_prefix="Raw window classifier without reservoir readout embedding",
    )
    run_rows.append({"dataset_name": dataset_name, "noise_sigma": float(sigma), "model": "raw_noore", **raw_noore_metrics})

    fusion_dir = ensure_dir(model_root / "two_stage_pre")
    (
        fusion_fit_cfg,
        slow_predictor,
        slow_extractor,
        slow_model,
        fusion_raw_predictor,
        fusion_raw_extractor,
        fusion_raw_model,
        fast_predictor,
    ) = fit_full_fusion(
        train_batch,
        slow_train,
        cfg,
        fusion_dir,
        raw_bundle=(raw_predictor, raw_extractor, raw_model),
    )
    fusion_val_sequences = collect_full_fusion(
        val_batch,
        slow_val,
        fusion_fit_cfg,
        slow_predictor,
        slow_extractor,
        slow_model,
        fusion_raw_predictor,
        fusion_raw_extractor,
        fusion_raw_model,
        fast_predictor,
        threshold=0.5,
    )
    fusion_threshold = select_threshold_from_sequences(fusion_val_sequences)
    fusion_test_sequences = collect_full_fusion(
        test_batch,
        slow_test,
        fusion_fit_cfg,
        slow_predictor,
        slow_extractor,
        slow_model,
        fusion_raw_predictor,
        fusion_raw_extractor,
        fusion_raw_model,
        fast_predictor,
        threshold=fusion_threshold,
    )
    fusion_metrics = summarize_sequences(
        sequences=fusion_test_sequences,
        test_batch=test_batch,
        threshold=fusion_threshold,
        useful_horizon=cfg.warning_useful_horizon,
        output_dir=fusion_dir,
        title_prefix="Two-stage prediction and fast-gate fusion RC-TPD",
    )
    run_rows.append(
        {
            "dataset_name": dataset_name,
            "noise_sigma": float(sigma),
            "model": "two_stage_pre",
            "best_alpha": best_alpha,
            **fusion_metrics,
        }
    )

    return run_rows


def main() -> None:
    cfg, datasets, noise_sigmas, run_name, data_root = parse_args()
    seed_everything(cfg.seed)
    data_root = data_root.resolve()
    if not data_root.exists():
        raise FileNotFoundError(f"Data root does not exist: {data_root}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_root = ensure_dir(ROOT / "results" / (run_name or f"full_fusion_ablation_{timestamp()}"))
    summary_rows: list[dict[str, object]] = []

    for dataset_idx, dataset_name in enumerate(datasets):
        for sigma_idx, sigma in enumerate(noise_sigmas):
            train_batch, val_batch, test_batch = load_existing_batches(data_root, dataset_name, float(sigma))
            summary_rows.extend(
                run_one_sigma(
                    cfg=cfg,
                    dataset_name=dataset_name,
                    sigma=float(sigma),
                    train_batch=train_batch,
                    val_batch=val_batch,
                    test_batch=test_batch,
                    out_root=run_root,
                    dataset_idx=dataset_idx,
                    sigma_idx=sigma_idx,
                )
            )
            summary_df = pd.DataFrame(summary_rows).sort_values(["dataset_name", "noise_sigma", "model"]).reset_index(drop=True)
            summary_df.to_csv(run_root / "summary.csv", index=False)

    summary_df = pd.DataFrame(summary_rows).sort_values(["dataset_name", "noise_sigma", "model"]).reset_index(drop=True)
    summary_df.to_csv(run_root / "summary.csv", index=False)

    model_means = summary_df.groupby(["dataset_name", "model"], as_index=False)[list(METRICS_FOR_PLOTS)].mean()
    model_means.to_csv(run_root / "model_means.csv", index=False)

    plots_dir = ensure_dir(run_root / "trend_plots")
    for dataset_name in datasets:
        plot_metric_trends(summary_df, dataset_name, plots_dir / f"{dataset_name}_metric_trends.png")

    (run_root / "README.txt").write_text(
        "ablation=raw_predict_vs_slow_predict_vs_two_stage_pre_vs_slow_nopre_vs_raw_noore\n"
        + "datasets=" + ",".join(datasets) + "\n"
        + f"data_root={data_root}\n"
        + "data_policy=load existing train/val/test_series.npz; do not regenerate noise\n"
        + "noise_sigmas=" + ",".join(f"{v:.2f}" for v in noise_sigmas) + "\n"
        + f"alpha_search=search_ema_alpha(alpha_min={cfg.alpha_min},alpha_max={cfg.alpha_max},n_alpha={cfg.n_alpha},low_band_fraction=0.10,max_lag=20,min_variance_ratio=0.10)\n"
        + "model_definitions=raw_predict:raw prediction-augmented RC-TPD; slow_predict:alpha-searched slow prediction-augmented RC-TPD; two_stage_pre:alpha-searched slow+raw prediction with fast residual gate; slow_nopre:alpha-searched slow RC-TPD without prediction; raw_noore:raw-window classifier without reservoir readout embedding\n"
        + "metrics=auroc,auprc,precision,recall,f1,accuracy,event_mae,event_rmse,first_alarm_mae,first_alarm_signed_error,warning_mean_lead_steps,warning_hit_rate,warning_false_alarm_rate\n"
        + f"device_requested=auto\n"
        + f"device_used={device}\n"
        + f"torch_cuda_available={int(torch.cuda.is_available())}\n"
        + "gpu_note=Torch CUDA is detected above, but these RC ablation models use ReservoirPy/NumPy plus scikit-learn RandomForest, so the core RC path remains CPU-bound unless replaced by a torch-native RC backend.\n",
        encoding="utf-8",
    )
    print(json.dumps({"run_dir": str(run_root), "summary_csv": str(run_root / 'summary.csv'), "device_used": device}, indent=2))


if __name__ == "__main__":
    main()
