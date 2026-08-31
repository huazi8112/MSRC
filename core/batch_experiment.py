from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from .data_schema import TimeSeriesBatch, TimeSeriesSample
from .pipeline import FeatureFamily, PipelineConfig, build_classifier, extract_sequence_features
from .plotting import ensure_dir, save_event_score_plot, save_roc_pr_plots


@dataclass(frozen=True)
class BatchRCTPDConfig:
    pipeline: PipelineConfig
    event_source: str = "response_steps"
    test_stride: int = 1
    peak_tolerance: int = 0
    output_dir: str = "results/batch_demo"


def _event_steps(sample: TimeSeriesSample, source: str) -> tuple[int, ...]:
    if source == "response_steps":
        return tuple(int(x) for x in sample.annotations.response_steps)
    if source == "forcing_steps":
        return tuple(int(x) for x in sample.annotations.forcing_steps)
    raise ValueError(f"Unknown event source: {source}")


def _guard_band(config: BatchRCTPDConfig) -> int:
    return config.pipeline.window_size


def _positive_radius(config: BatchRCTPDConfig) -> int:
    return max(int(config.peak_tolerance), max(1, config.pipeline.stride // 2))


def _classification_labels(sample: TimeSeriesSample, indices: np.ndarray, config: BatchRCTPDConfig) -> np.ndarray:
    steps = _event_steps(sample, config.event_source)
    labels = np.full(indices.shape[0], fill_value=-1, dtype=int)
    if len(steps) == 0:
        labels[:] = 0
        return labels

    step_array = np.asarray(steps, dtype=int)
    min_dist = np.min(np.abs(indices[:, None] - step_array[None, :]), axis=1)
    labels[min_dist <= _positive_radius(config)] = 1
    labels[min_dist > _guard_band(config)] = 0
    return labels


def _top_k_peak_indices(scores: np.ndarray, indices: np.ndarray, k: int) -> np.ndarray:
    if k <= 0:
        return np.empty((0,), dtype=int)
    if scores.shape[0] == 0:
        return np.empty((0,), dtype=int)

    k = min(k, scores.shape[0])
    top_positions = np.argpartition(scores, -k)[-k:]
    ordered = top_positions[np.argsort(scores[top_positions])[::-1]]
    selected = np.sort(indices[ordered])
    return selected.astype(int)


def _match_event_error(predicted: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    if truth.shape[0] == 0 or predicted.shape[0] == 0:
        return float("nan"), float("nan")
    size = min(predicted.shape[0], truth.shape[0])
    pred = np.sort(predicted)[:size].astype(float)
    tgt = np.sort(truth)[:size].astype(float)
    return float(mean_absolute_error(tgt, pred)), float(np.sqrt(mean_squared_error(tgt, pred)))


def _first_crossing_index(scores: np.ndarray, indices: np.ndarray, threshold: float) -> float:
    scores = np.asarray(scores, dtype=float)
    indices = np.asarray(indices, dtype=float)
    if scores.shape[0] != indices.shape[0]:
        raise ValueError("scores and indices must have the same length.")
    crossings = np.flatnonzero(scores >= threshold)
    if crossings.shape[0] == 0:
        return float("nan")
    return float(indices[crossings[0]])


def _match_first_alarm_error(first_alarm: float, truth: np.ndarray) -> tuple[float, float]:
    if truth.shape[0] == 0 or not np.isfinite(first_alarm):
        return float("nan"), float("nan")
    signed = float(first_alarm - float(np.min(truth)))
    return abs(signed), signed


def _downsample(indices: np.ndarray, values: np.ndarray, stride: int) -> tuple[np.ndarray, np.ndarray]:
    if stride <= 1:
        return indices, values
    return indices[::stride], values[::stride]


def build_classification_training_set(
    batch: TimeSeriesBatch,
    config: BatchRCTPDConfig,
    family: FeatureFamily = "delta_wout",
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], tuple[TimeSeriesSample, ...]]:
    features = []
    labels = []
    indices_per_sample = []
    for sample in batch.samples:
        sequence = extract_sequence_features(sample, config.pipeline, family)
        y = _classification_labels(sample, sequence.indices, config)
        valid = y >= 0
        features.append(sequence.features[valid])
        labels.append(y[valid])
        indices_per_sample.append(sequence.indices[valid])

    return np.vstack(features), np.concatenate(labels), indices_per_sample, batch.samples


def run_batch_classification_experiment(
    train_batch: TimeSeriesBatch,
    test_batch: TimeSeriesBatch,
    config: BatchRCTPDConfig,
    family: FeatureFamily = "delta_wout",
) -> dict[str, float]:
    X_train, y_train, train_indices, train_samples = build_classification_training_set(train_batch, config, family)

    model = build_classifier(config.pipeline)
    model.fit(X_train, y_train)
    train_pred = model.predict(X_train)
    train_score = model.predict_proba(X_train)[:, 1]

    train_mae = []
    train_rmse = []
    offset = 0
    for sample, indices in zip(train_samples, train_indices):
        width = indices.shape[0]
        score_curve = train_score[offset : offset + width]
        offset += width
        truth = np.asarray(_event_steps(sample, config.event_source), dtype=int)
        pred = _top_k_peak_indices(score_curve, indices, max(1, truth.shape[0]))
        mae, rmse = _match_event_error(pred, truth)
        if np.isfinite(mae):
            train_mae.append(mae)
            train_rmse.append(rmse)

    test_mae = []
    test_rmse = []
    test_first_alarm_mae = []
    test_first_alarm_signed = []
    y_test_all = []
    y_score_all = []
    output_dir = ensure_dir(str(config.output_dir))
    sample_plot_dir = ensure_dir(Path(output_dir) / "sample_plots")
    for sample_idx, sample in enumerate(test_batch.samples):
        sequence = extract_sequence_features(sample, config.pipeline, family)
        y_valid = _classification_labels(sample, sequence.indices, config)
        valid_mask = y_valid >= 0
        if np.any(valid_mask):
            y_test_all.append(y_valid[valid_mask])
            score_valid = model.predict_proba(sequence.features[valid_mask])[:, 1]
            y_score_all.append(score_valid)
        else:
            score_valid = np.empty((0,), dtype=float)

        curve_indices, curve_scores = _downsample(
            sequence.indices,
            model.predict_proba(sequence.features)[:, 1],
            config.test_stride,
        )
        truth = np.asarray(_event_steps(sample, config.event_source), dtype=int)
        pred = _top_k_peak_indices(curve_scores, curve_indices, max(1, truth.shape[0]))
        mae, rmse = _match_event_error(pred, truth)
        if np.isfinite(mae):
            test_mae.append(mae)
            test_rmse.append(rmse)
        first_alarm = _first_crossing_index(curve_scores, curve_indices, threshold=0.5)
        first_alarm_mae, first_alarm_signed = _match_first_alarm_error(first_alarm, truth)
        if np.isfinite(first_alarm_mae):
            test_first_alarm_mae.append(first_alarm_mae)
            test_first_alarm_signed.append(first_alarm_signed)

        save_event_score_plot(
            sample=sample,
            score_indices=curve_indices,
            score_values=curve_scores,
            predicted_steps=pred,
            true_steps=tuple(int(x) for x in truth),
            output_path=sample_plot_dir / f"test_sample_{sample_idx:02d}.png",
            title=f"RC-TPD {family} test sample",
        )

    if y_test_all:
        y_test_vec = np.concatenate(y_test_all)
        y_score_vec = np.concatenate(y_score_all)
        if np.unique(y_test_vec).shape[0] >= 2:
            auroc = float(roc_auc_score(y_test_vec, y_score_vec))
            auprc = float(average_precision_score(y_test_vec, y_score_vec))
            roc_xy = roc_curve(y_test_vec, y_score_vec)[:2]
            pr_precision, pr_recall, _ = precision_recall_curve(y_test_vec, y_score_vec)
            plot_paths = save_roc_pr_plots(
                y_true=y_test_vec,
                y_score=y_score_vec,
                roc_curve_xy=roc_xy,
                pr_curve_xy=(pr_precision, pr_recall),
                output_dir=output_dir,
            )
        else:
            auroc = float("nan")
            auprc = float("nan")
            plot_paths = {}
        y_pred_vec = (y_score_vec >= 0.5).astype(int)
        precision = float(precision_score(y_test_vec, y_pred_vec, zero_division=0))
        recall = float(recall_score(y_test_vec, y_pred_vec, zero_division=0))
        f1 = float(f1_score(y_test_vec, y_pred_vec, zero_division=0))
    else:
        auroc = float("nan")
        auprc = float("nan")
        precision = float("nan")
        recall = float("nan")
        f1 = float("nan")
        plot_paths = {}

    result = {
        "n_train_samples": float(X_train.shape[0]),
        "n_features": float(X_train.shape[1]),
        "n_train_series": float(train_batch.n_samples),
        "n_test_series": float(test_batch.n_samples),
        "train_accuracy": float(accuracy_score(y_train, train_pred)),
        "train_f1": float(f1_score(y_train, train_pred)),
        "positive_rate": float(np.mean(y_train)),
        "train_event_mae": float(np.mean(train_mae)) if train_mae else float("nan"),
        "train_event_rmse": float(np.mean(train_rmse)) if train_rmse else float("nan"),
        "test_event_mae": float(np.mean(test_mae)) if test_mae else float("nan"),
        "test_event_rmse": float(np.mean(test_rmse)) if test_rmse else float("nan"),
        "test_first_alarm_mae_at_0_5": (
            float(np.mean(test_first_alarm_mae)) if test_first_alarm_mae else float("nan")
        ),
        "test_first_alarm_signed_error_at_0_5": (
            float(np.mean(test_first_alarm_signed)) if test_first_alarm_signed else float("nan")
        ),
        "test_auroc": auroc,
        "test_auprc": auprc,
        "test_precision_at_0_5": precision,
        "test_recall_at_0_5": recall,
        "test_f1_at_0_5": f1,
    }
    result.update(plot_paths)
    result["sample_plot_dir"] = str(sample_plot_dir)
    return result
