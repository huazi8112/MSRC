from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
for item in [str(ROOT), str(ROOT), str(ROOT / "experiments")]:
    if item not in sys.path:
        sys.path.insert(0, item)

from experiments import common as real  # noqa: E402
from core.batch_experiment import BatchRCTPDConfig, _event_steps, _top_k_peak_indices  # noqa: E402
from core.data_schema import TimeSeriesBatch, TimeSeriesSample, TippingAnnotation  # noqa: E402
from core.multiscale import AlphaSearchConfig, search_ema_alpha, transform_batch_to_slow  # noqa: E402
from core.pipeline import build_classifier, build_extractor  # noqa: E402
from core.prediction_augmented_rctpd import (  # noqa: E402
    PredictionAugmentedRCTPDConfig,
    _build_half_pred_segment,
    _build_fast_residual_batch,
    _classification_labels,
    _fit_prediction_augmented_branch,
    _observed_length,
    _prediction_suffix_length,
    _score_prediction_augmented_sample,
    _smooth_scores,
    extract_half_pred_delta_features,
)
from core.prediction_detection import ReservoirOneStepPredictor, _window_fast_gate_signal  # noqa: E402
from core.warning_metrics import classify_warning, timing_from_score_index  # noqa: E402
from core.windowing import make_windows  # noqa: E402


@dataclass(frozen=True)
class WarningRule:
    history: int = 5
    k: float = 2.5
    consecutive: int = 1
    floor_mult: float = 1.0


@dataclass(frozen=True)
class LearnedReadoutConfig:
    history: int = 5
    useful_horizon: int = 45
    min_lead: int = 0
    post_event_ignore: int = 16


def _mad(x: np.ndarray) -> float:
    values = np.asarray(x, dtype=float)
    med = float(np.median(values))
    return float(np.median(np.abs(values - med)))


def rolling_warning(
    indices: np.ndarray,
    scores: np.ndarray,
    *,
    rule: WarningRule,
    floor: float,
    gate_mask: np.ndarray | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    indices = np.asarray(indices, dtype=float)
    scores = np.asarray(scores, dtype=float)
    if gate_mask is None:
        gate_mask = np.ones(scores.shape[0], dtype=bool)
    else:
        gate_mask = np.asarray(gate_mask, dtype=bool)
    thresholds = np.full(scores.shape, np.nan, dtype=float)
    state = np.zeros(scores.shape, dtype=int)
    if scores.size == 0 or indices.size == 0:
        return float("nan"), thresholds, state

    # Strictly causal rolling warning: each decision uses only past and current
    # windows. This is intentionally separate from post-hoc peak localization.
    history = max(int(rule.history), 3)
    arm_idx = max(history, 2)
    consecutive = max(int(rule.consecutive), 1)
    if scores.shape[0] <= arm_idx:
        return float("nan"), thresholds, state

    streak = 0
    first_alarm = float("nan")
    for i in range(scores.shape[0]):
        if i < arm_idx:
            continue

        hist = scores[i - history : i]
        if hist.shape[0] < history or not np.all(np.isfinite(hist)):
            streak = 0
            continue

        mu = float(np.mean(hist))
        sigma = float(np.std(hist))
        dynamic_threshold = max(float(floor), mu + float(rule.k) * sigma)
        thresholds[i] = dynamic_threshold

        recent = scores[max(0, i - 2) : i + 1]
        if recent.shape[0] < 2 or not np.all(np.isfinite(recent)):
            streak = 0
            continue
        slope = float(np.mean(np.diff(recent)))
        lift = float(np.mean(recent) - np.mean(hist[-recent.shape[0] :]))
        background_high = float(scores[i] - np.median(hist))

        active = bool(
            gate_mask[i]
            and scores[i] >= dynamic_threshold
            and slope > 0.0
            and lift > 0.0
            and background_high > 0.0
        )
        if active:
            streak += 1
        else:
            streak = 0

        state[i] = 1 if active else 0
        if np.isfinite(first_alarm):
            continue
        if streak >= consecutive:
            first_alarm = float(indices[i - consecutive + 1])

    return first_alarm, thresholds, state


def _align_to_indices(target_indices: np.ndarray, source_indices: np.ndarray, values: np.ndarray) -> np.ndarray:
    value_map = {int(idx): np.asarray(val, dtype=float) for idx, val in zip(source_indices, values)}
    aligned = []
    for idx in target_indices:
        key = int(idx)
        if key in value_map:
            aligned.append(value_map[key])
        elif key - 1 in value_map:
            aligned.append(value_map[key - 1])
        elif key + 1 in value_map:
            aligned.append(value_map[key + 1])
        else:
            raise ValueError(f"Cannot align fast auxiliary feature for slow index {key}.")
    return np.asarray(aligned, dtype=float)


def _strict_prediction_horizon(window_size: int, forecast_horizon: int, prediction_fraction: float) -> int:
    return _prediction_suffix_length(window_size, forecast_horizon, prediction_fraction)


def _fast_local_features(fast_values: np.ndarray, cfg: PredictionAugmentedRCTPDConfig) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(fast_values, dtype=float)
    windows = make_windows(
        n_samples=values.shape[0],
        window_size=cfg.batch.pipeline.window_size,
        stride=cfg.batch.pipeline.stride,
    )
    rows = []
    indices = []
    for window in windows:
        segment = values[window.start : window.stop]
        energy = float(np.mean(segment**2))
        roughness = float(np.mean(np.abs(np.diff(segment, axis=0)))) if segment.shape[0] > 1 else 0.0
        spread = float(np.mean(np.std(segment, axis=0)))
        center_index = window.start + (window.stop - window.start) // 2
        indices.append(center_index + int(cfg.batch.pipeline.forecast_horizon))
        rows.append([energy, roughness, spread])
    return np.asarray(indices, dtype=int), np.asarray(rows, dtype=float)


def _standardize(train_x: np.ndarray, *others: np.ndarray) -> tuple[np.ndarray, ...]:
    mean = np.mean(train_x, axis=0, keepdims=True)
    std = np.std(train_x, axis=0, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    return tuple((x - mean) / std for x in (train_x, *others))


def _collect_unified_sequences(
    slow_batch: TimeSeriesBatch,
    fast_batch: TimeSeriesBatch,
    *,
    slow_extractor,
    slow_model,
    slow_predictor=None,
    fast_predictor,
    cfg: PredictionAugmentedRCTPDConfig,
    fast_feature_mean: np.ndarray | None = None,
    fast_feature_std: np.ndarray | None = None,
    use_prediction_aug: bool = True,
) -> list[dict[str, np.ndarray]]:
    rows = []
    for series_id, (slow_sample, fast_sample) in enumerate(zip(slow_batch.samples, fast_batch.samples)):
        if use_prediction_aug:
            seq = extract_half_pred_delta_features(
                slow_sample,
                slow_extractor,
                slow_predictor,
                prediction_fraction=cfg.prediction_fraction,
            )
            indices = seq.indices
            slow_features = seq.delta_features
        else:
            result = slow_extractor.transform(slow_sample.values, window_mode="real")
            indices = result.delta_end_indices
            slow_features = result.delta_features
        labels = _classification_labels(slow_sample, indices, cfg.batch)
        slow_scores = _smooth_scores(
            slow_model.predict_proba(slow_features)[:, 1],
            kernel_size=int(cfg.score_smoothing_kernel),
            mode=cfg.score_smoothing_mode,
        )
        fast_indices, fast_mae, fast_z = _window_fast_gate_signal(fast_predictor, fast_sample.values, cfg)
        local_indices, local_features = _fast_local_features(fast_sample.values, cfg)
        fast_mae_aligned = _align_to_indices(indices, fast_indices, fast_mae)[:, None]
        fast_z_aligned = _align_to_indices(indices, fast_indices, fast_z)[:, None]
        local_aligned = _align_to_indices(indices, local_indices, local_features)
        fast_features = np.hstack([fast_z_aligned, fast_mae_aligned, local_aligned])
        if fast_feature_mean is not None and fast_feature_std is not None:
            fast_features = (fast_features - fast_feature_mean) / fast_feature_std
        rows.append(
            {
                "series_id": np.asarray(series_id),
                "indices": indices.astype(np.int64),
                "labels": labels.astype(np.int64),
                "slow_features": slow_features.astype(float),
                "fast_features": fast_features.astype(float),
                "slow_probability": slow_scores.astype(float),
                "fast_z": fast_z_aligned[:, 0].astype(float),
                "fast_mae": fast_mae_aligned[:, 0].astype(float),
                "fast_energy": local_aligned[:, 0].astype(float),
                "fast_roughness": local_aligned[:, 1].astype(float),
                "fast_spread": local_aligned[:, 2].astype(float),
                "truth": np.asarray(_event_steps(slow_sample, cfg.batch.event_source), dtype=np.int64),
            }
        )
    return rows


def _collect_prediction_slow_windows(
    slow_batch: TimeSeriesBatch,
    *,
    slow_predictor,
    slow_extractor,
    cfg: PredictionAugmentedRCTPDConfig,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for series_id, slow_sample in enumerate(slow_batch.samples):
        series = np.asarray(slow_sample.values, dtype=float)
        inputs, _ = slow_extractor._prepare_supervised_data(series)
        windows = make_windows(
            n_samples=inputs.shape[0],
            window_size=slow_extractor.window_size,
            stride=slow_extractor.stride,
        )
        for window in windows[1:]:
            hybrid_segment, local_mae = _build_half_pred_segment(
                series,
                window,
                slow_predictor,
                window_size=slow_extractor.window_size,
                forecast_horizon=slow_extractor.forecast_horizon,
                prediction_fraction=cfg.prediction_fraction,
            )
            total_len = slow_extractor.window_size + slow_extractor.forecast_horizon
            observed_len = _observed_length(slow_extractor.window_size, cfg.prediction_fraction)
            future_len = total_len - observed_len

            context = hybrid_segment[:observed_len]
            pred_future = hybrid_segment[observed_len:]
            true_future = series[window.start + observed_len : window.start + observed_len + future_len]

            center_index = window.start + (window.stop - window.start) // 2
            score_index = int(center_index + slow_extractor.forecast_horizon)
            timing = timing_from_score_index(
                float(score_index),
                window_size=cfg.batch.pipeline.window_size,
                forecast_horizon=cfg.batch.pipeline.forecast_horizon,
                prediction_fraction=cfg.prediction_fraction,
                prediction_based=True,
            )

            rows.append(
                {
                    "series_id": int(series_id),
                    "score_index": score_index,
                    "window_start": float(timing.window_start),
                    "observed_end": float(timing.observed_end),
                    "predicted_start": float(timing.predicted_start),
                    "predicted_end": float(timing.predicted_end),
                    "available_t": float(timing.available_t),
                    "prediction_fraction": float(cfg.prediction_fraction),
                    "observed_len": int(observed_len),
                    "future_len": int(future_len),
                    "prediction_mae": float(local_mae),
                    "observed_slow_json": json.dumps(np.asarray(context, dtype=float).tolist()),
                    "predicted_slow_json": json.dumps(np.asarray(pred_future, dtype=float).tolist()),
                    "true_future_slow_json": json.dumps(np.asarray(true_future, dtype=float).tolist()),
                }
            )
    return rows


def _fit_standard_slow_branch(
    train_batch: TimeSeriesBatch,
    config: PredictionAugmentedRCTPDConfig,
) -> tuple[object, object, np.ndarray, np.ndarray, list[float]]:
    extractor = build_extractor(config.batch.pipeline)
    x_parts = []
    y_parts = []
    train_mae = []
    for sample in train_batch.samples:
        result = extractor.transform(sample.values, window_mode="real")
        labels = _classification_labels(sample, result.delta_end_indices, config.batch)
        valid = labels >= 0
        x_parts.append(result.delta_features[valid])
        y_parts.append(labels[valid])
        train_mae.append(float("nan"))
    X_train = np.vstack(x_parts)
    y_train = np.concatenate(y_parts)
    model = build_classifier(config.batch.pipeline)
    model.fit(X_train, y_train)
    return extractor, model, X_train, y_train, train_mae


def _best_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if y_true.size == 0 or np.unique(y_true).size < 2:
        return 0.5
    return float(real.base.best_threshold(y_true, y_score))


def _metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> dict[str, float]:
    if y_true.size == 0:
        return {"auroc": math.nan, "auprc": math.nan, "precision": math.nan, "recall": math.nan, "f1": math.nan}
    pred = (y_score >= float(threshold)).astype(int)
    return {
        "auroc": float(roc_auc_score(y_true, y_score)) if np.unique(y_true).size > 1 else math.nan,
        "auprc": float(average_precision_score(y_true, y_score)) if np.unique(y_true).size > 1 else math.nan,
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
    }


def _causal_readout_features(row: dict[str, np.ndarray], unified_scores: np.ndarray, cfg: LearnedReadoutConfig) -> np.ndarray:
    base = np.column_stack(
        [
            unified_scores,
            row["slow_probability"],
            row["fast_z"],
            row["fast_mae"],
            row["fast_energy"],
            row["fast_roughness"],
            row["fast_spread"],
        ]
    )
    feats = []
    for i in range(base.shape[0]):
        hist = base[max(0, i - cfg.history + 1) : i + 1]
        prev = base[max(0, i - 1)]
        cur = base[i]
        delta = cur - prev
        feats.append(
            np.concatenate(
                [
                    cur,
                    delta,
                    np.mean(hist, axis=0),
                    np.std(hist, axis=0),
                    np.max(hist, axis=0),
                    np.min(hist, axis=0),
                ]
            )
        )
    return np.asarray(feats, dtype=float)


def _warning_state_labels(
    row: dict[str, np.ndarray],
    cfg: LearnedReadoutConfig,
    batch_cfg: BatchRCTPDConfig,
    prediction_fraction: float,
) -> np.ndarray:
    indices = np.asarray(row["indices"], dtype=float)
    truth = np.asarray(row["truth"], dtype=float)
    labels = np.full(indices.shape[0], -1, dtype=int)
    if truth.size == 0:
        labels[:] = 0
        return labels
    event = float(np.min(truth))
    available = np.asarray(
        [_prediction_available_t(idx, batch_cfg, prediction_fraction) for idx in indices],
        dtype=float,
    )
    lead = event - available
    positive = (lead > float(cfg.min_lead)) & (lead <= float(cfg.useful_horizon))
    negative = (lead > float(cfg.useful_horizon)) | (lead <= 0.0) | (available > event + float(cfg.post_event_ignore))
    labels[positive] = 1
    labels[negative] = 0
    return labels


def _select_readout_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if y_true.size == 0 or np.unique(y_true).size < 2:
        return 0.5
    return float(real.base.best_threshold(y_true, y_score))


def _window_start_from_score_index(index: float, cfg: BatchRCTPDConfig) -> float:
    return _score_timing(index, cfg).window_start


def _window_end_from_score_index(index: float, cfg: BatchRCTPDConfig) -> float:
    return _score_timing(index, cfg).window_end


def _score_timing(index: float, cfg: BatchRCTPDConfig):
    return timing_from_score_index(
        index,
        window_size=cfg.pipeline.window_size,
        forecast_horizon=cfg.pipeline.forecast_horizon,
        prediction_fraction=cfg.pipeline.prediction_fraction if hasattr(cfg.pipeline, "prediction_fraction") else 0.20,
        prediction_based=True,
    )


def _prediction_available_t(index: float, cfg: BatchRCTPDConfig, prediction_fraction: float) -> float:
    timing = timing_from_score_index(
        index,
        window_size=cfg.pipeline.window_size,
        forecast_horizon=cfg.pipeline.forecast_horizon,
        prediction_fraction=prediction_fraction,
        prediction_based=True,
    )
    return timing.available_t


def _feature_available_t(index: float, cfg: BatchRCTPDConfig, prediction_fraction: float, use_prediction_aug: bool) -> float:
    if use_prediction_aug:
        return _prediction_available_t(index, cfg, prediction_fraction)
    return float(index)


def run_unified_multiscale_model(
    train: TimeSeriesBatch,
    val: TimeSeriesBatch,
    test: TimeSeriesBatch,
    output_dir: Path,
    cfg: real.MiniConfig,
    warning_rule: WarningRule,
    readout_cfg: LearnedReadoutConfig,
    include_fast_aux: bool = True,
    use_prediction_aug: bool = True,
) -> dict[str, float]:
    real.ensure_dir(output_dir)
    pipeline = real.make_pipeline(cfg)
    batch_cfg = BatchRCTPDConfig(
        pipeline=pipeline,
        event_source="response_steps",
        test_stride=1,
        peak_tolerance=cfg.positive_radius,
        output_dir=str(output_dir),
    )
    alpha = float(search_ema_alpha(train, AlphaSearchConfig(alpha_min=0.01, alpha_max=0.30, n_alpha=8)).best_alpha)
    slow_train = transform_batch_to_slow(train, alpha=alpha)
    slow_val = transform_batch_to_slow(val, alpha=alpha)
    slow_test = transform_batch_to_slow(test, alpha=alpha)
    fast_train = _build_fast_residual_batch(train, slow_train)
    fast_val = _build_fast_residual_batch(val, slow_val)
    fast_test = _build_fast_residual_batch(test, slow_test)
    fit_cfg = PredictionAugmentedRCTPDConfig(
        batch=batch_cfg,
        prediction_fraction=cfg.rc_prediction_fraction_slow,
        score_smoothing_mode="causal_mean",
        score_smoothing_kernel=3,
        fast_gate_smooth_kernel=3,
    )
    strict_useful_horizon = float(
        _strict_prediction_horizon(
            batch_cfg.pipeline.window_size,
            batch_cfg.pipeline.forecast_horizon,
            fit_cfg.prediction_fraction,
        )
    ) if use_prediction_aug else float(batch_cfg.pipeline.window_size)
    if use_prediction_aug:
        slow_predictor, slow_extractor, slow_model, *_ = _fit_prediction_augmented_branch(slow_train, fit_cfg)
    else:
        slow_predictor = None
        slow_extractor, slow_model, *_ = _fit_standard_slow_branch(slow_train, fit_cfg)
    fast_predictor = ReservoirOneStepPredictor(batch_cfg.pipeline)
    fast_predictor.fit(fast_train)

    train_rows_raw = _collect_unified_sequences(
        slow_train,
        fast_train,
        slow_extractor=slow_extractor,
        slow_model=slow_model,
        slow_predictor=slow_predictor,
        fast_predictor=fast_predictor,
        cfg=fit_cfg,
        use_prediction_aug=use_prediction_aug,
    )
    train_fast = np.vstack([row["fast_features"][row["labels"] >= 0] for row in train_rows_raw])
    fast_mean = np.mean(train_fast, axis=0, keepdims=True)
    fast_std = np.std(train_fast, axis=0, keepdims=True)
    fast_std = np.where(fast_std < 1e-8, 1.0, fast_std)

    train_rows = _collect_unified_sequences(
        slow_train,
        fast_train,
        slow_extractor=slow_extractor,
        slow_model=slow_model,
        slow_predictor=slow_predictor,
        fast_predictor=fast_predictor,
        cfg=fit_cfg,
        fast_feature_mean=fast_mean,
        fast_feature_std=fast_std,
        use_prediction_aug=use_prediction_aug,
    )
    val_rows = _collect_unified_sequences(
        slow_val,
        fast_val,
        slow_extractor=slow_extractor,
        slow_model=slow_model,
        slow_predictor=slow_predictor,
        fast_predictor=fast_predictor,
        cfg=fit_cfg,
        fast_feature_mean=fast_mean,
        fast_feature_std=fast_std,
        use_prediction_aug=use_prediction_aug,
    )
    test_rows = _collect_unified_sequences(
        slow_test,
        fast_test,
        slow_extractor=slow_extractor,
        slow_model=slow_model,
        slow_predictor=slow_predictor,
        fast_predictor=fast_predictor,
        cfg=fit_cfg,
        fast_feature_mean=fast_mean,
        fast_feature_std=fast_std,
        use_prediction_aug=use_prediction_aug,
    )
    prediction_window_rows = (
        _collect_prediction_slow_windows(
            slow_test,
            slow_predictor=slow_predictor,
            slow_extractor=slow_extractor,
            cfg=fit_cfg,
        )
        if use_prediction_aug
        else []
    )

    x_train = []
    y_train = []
    for row in train_rows:
        valid = row["labels"] >= 0
        features = (
            np.hstack([row["slow_features"][valid], row["fast_features"][valid]])
            if include_fast_aux
            else row["slow_features"][valid]
        )
        x_train.append(features)
        y_train.append(row["labels"][valid])
    X_train = np.vstack(x_train)
    y_train_vec = np.concatenate(y_train)
    model = build_classifier(batch_cfg.pipeline)
    model.fit(X_train, y_train_vec)

    val_y = []
    val_s = []
    val_slow_s = []
    for row in val_rows:
        features = np.hstack([row["slow_features"], row["fast_features"]]) if include_fast_aux else row["slow_features"]
        scores = _smooth_scores(
            model.predict_proba(features)[:, 1],
            kernel_size=int(fit_cfg.score_smoothing_kernel),
            mode=fit_cfg.score_smoothing_mode,
        )
        valid = row["labels"] >= 0
        val_y.append(row["labels"][valid])
        val_s.append(scores[valid])
        val_slow_s.append(row["slow_probability"][valid])
    val_y_vec = np.concatenate(val_y)
    val_s_vec = np.concatenate(val_s)
    val_slow_vec = np.concatenate(val_slow_s)
    threshold = _best_threshold(val_y_vec, val_s_vec)
    slow_gate_threshold = _best_threshold(val_y_vec, val_slow_vec)
    warning_floor = threshold * float(warning_rule.floor_mult)

    readout_x = []
    readout_y = []
    for row in train_rows:
        features = np.hstack([row["slow_features"], row["fast_features"]]) if include_fast_aux else row["slow_features"]
        scores = _smooth_scores(
            model.predict_proba(features)[:, 1],
            kernel_size=int(fit_cfg.score_smoothing_kernel),
            mode=fit_cfg.score_smoothing_mode,
        )
        labels = _warning_state_labels(row, readout_cfg, batch_cfg, fit_cfg.prediction_fraction)
        valid = labels >= 0
        if np.any(valid):
            readout_x.append(_causal_readout_features(row, scores, readout_cfg)[valid])
            readout_y.append(labels[valid])
    readout_model = None
    readout_threshold = 0.5
    if readout_x and np.unique(np.concatenate(readout_y)).size >= 2:
        X_readout = np.vstack(readout_x)
        y_readout = np.concatenate(readout_y)
        readout_model = build_classifier(batch_cfg.pipeline)
        readout_model.fit(X_readout, y_readout)
        val_readout_y = []
        val_readout_s = []
        for row in val_rows:
            features = np.hstack([row["slow_features"], row["fast_features"]]) if include_fast_aux else row["slow_features"]
            scores = _smooth_scores(
                model.predict_proba(features)[:, 1],
                kernel_size=int(fit_cfg.score_smoothing_kernel),
                mode=fit_cfg.score_smoothing_mode,
            )
            labels = _warning_state_labels(row, readout_cfg, batch_cfg, fit_cfg.prediction_fraction)
            valid = labels >= 0
            if np.any(valid):
                val_readout_y.append(labels[valid])
                val_readout_s.append(readout_model.predict_proba(_causal_readout_features(row, scores, readout_cfg)[valid])[:, 1])
        if val_readout_y:
            readout_threshold = _select_readout_threshold(np.concatenate(val_readout_y), np.concatenate(val_readout_s))

    # This experiment uses a single warning mechanism tied to the score peak
    # geometry. Disable the separate learned warning readout to avoid mixing
    # incompatible trigger definitions.
    readout_model = None
    readout_threshold = math.nan

    loc_rows = []
    prob_rows = []
    test_y = []
    test_s = []
    event_errs = []
    warning_leads = []
    warning_hits = []
    warning_false = []
    warning_late = []
    warning_no_alarm = []
    warning_delays = []
    learned_warning_leads = []
    learned_warning_hits = []
    learned_warning_false = []
    learned_warning_late = []
    learned_warning_no_alarm = []
    learned_warning_delays = []
    for row in test_rows:
        features = np.hstack([row["slow_features"], row["fast_features"]]) if include_fast_aux else row["slow_features"]
        unified_scores = _smooth_scores(
            model.predict_proba(features)[:, 1],
            kernel_size=int(fit_cfg.score_smoothing_kernel),
            mode=fit_cfg.score_smoothing_mode,
        )
        if readout_model is not None:
            warning_prob = _smooth_scores(
                readout_model.predict_proba(_causal_readout_features(row, unified_scores, readout_cfg))[:, 1],
                kernel_size=int(fit_cfg.score_smoothing_kernel),
                mode=fit_cfg.score_smoothing_mode,
            )
        else:
            warning_prob = np.full(unified_scores.shape, math.nan, dtype=float)
        valid = row["labels"] >= 0
        test_y.append(row["labels"][valid])
        test_s.append(unified_scores[valid])
        truth = row["truth"].astype(int)
        pred = _top_k_peak_indices(unified_scores, row["indices"], max(1, truth.shape[0]))
        err = real._event_error(pred, truth)
        if np.isfinite(err):
            event_errs.append(float(err))
        first_warning, rolling_thr, warning_state = rolling_warning(
            row["indices"],
            unified_scores,
            rule=warning_rule,
            floor=warning_floor,
            gate_mask=row["slow_probability"] >= slow_gate_threshold,
        )
        first_warning_available = (
            _feature_available_t(first_warning, batch_cfg, fit_cfg.prediction_fraction, use_prediction_aug)
            if np.isfinite(first_warning)
            else math.nan
        )
        true_event_t = float(np.min(truth)) if truth.size else math.nan
        outcome = classify_warning(
            true_event_t,
            first_warning_available,
            useful_horizon=strict_useful_horizon,
        )
        lead = outcome.lead_steps
        hit = outcome.valid_warning
        false = outcome.false_alarm
        late = outcome.late_alarm
        warning_no_alarm.append(outcome.no_alarm)
        if np.isfinite(lead):
            warning_leads.append(lead)
            warning_hits.append(hit)
            warning_false.append(false)
            warning_late.append(late)
            warning_delays.append(outcome.detection_delay_steps)
        learned_crossings = (
            np.flatnonzero((warning_prob >= readout_threshold) & (row["slow_probability"] >= slow_gate_threshold))
            if readout_model is not None
            else np.asarray([], dtype=int)
        )
        learned_warning = float(row["indices"][int(learned_crossings[0])]) if learned_crossings.size else math.nan
        learned_warning_available = (
            _feature_available_t(learned_warning, batch_cfg, fit_cfg.prediction_fraction, use_prediction_aug)
            if np.isfinite(learned_warning)
            else math.nan
        )
        learned_outcome = classify_warning(
            true_event_t,
            learned_warning_available,
            useful_horizon=strict_useful_horizon,
        )
        learned_lead = learned_outcome.lead_steps
        learned_hit = learned_outcome.valid_warning
        learned_false = learned_outcome.false_alarm
        learned_late = learned_outcome.late_alarm
        learned_warning_no_alarm.append(learned_outcome.no_alarm)
        if np.isfinite(learned_lead):
            learned_warning_leads.append(learned_lead)
            learned_warning_hits.append(learned_hit)
            learned_warning_false.append(learned_false)
            learned_warning_late.append(learned_late)
            learned_warning_delays.append(learned_outcome.detection_delay_steps)
        sid = int(row["series_id"])
        loc_rows.append(
            {
                "series_id": sid,
                "predicted_event_step": float(pred[0]) if pred.size else math.nan,
                "true_event_step": float(np.min(truth)) if truth.size else math.nan,
                "localization_mae": float(err) if np.isfinite(err) else math.nan,
                "rolling_warning_time": first_warning,
                "rolling_warning_center": first_warning,
                "rolling_warning_available_t": first_warning_available,
                "rolling_warning_lead_steps": lead,
                "rolling_warning_detection_delay_steps": outcome.detection_delay_steps,
                "warning_hit": hit,
                "warning_false_alarm": false,
                "warning_late_alarm": late,
                "warning_no_alarm": outcome.no_alarm,
                "learned_warning_time": learned_warning,
                "learned_warning_center": learned_warning,
                "learned_warning_available_t": learned_warning_available,
                "learned_warning_lead_steps": learned_lead,
                "learned_warning_detection_delay_steps": learned_outcome.detection_delay_steps,
                "learned_warning_hit": learned_hit,
                "learned_warning_false_alarm": learned_false,
                "learned_warning_late_alarm": learned_late,
                "learned_warning_no_alarm": learned_outcome.no_alarm,
            }
        )
        for idx, label, slow_p, fz, fmae, fene, frou, fspr, score, wprob, thr, state in zip(
            row["indices"],
            row["labels"],
            row["slow_probability"],
            row["fast_z"],
            row["fast_mae"],
            row["fast_energy"],
            row["fast_roughness"],
            row["fast_spread"],
            unified_scores,
            warning_prob,
            rolling_thr,
            warning_state,
        ):
            timing = timing_from_score_index(
                float(idx),
                window_size=batch_cfg.pipeline.window_size,
                forecast_horizon=batch_cfg.pipeline.forecast_horizon,
                prediction_fraction=fit_cfg.prediction_fraction,
                prediction_based=use_prediction_aug,
            )
            prob_rows.append(
                {
                    "series_id": sid,
                    "window_start": timing.window_start,
                    "observed_end": timing.observed_end,
                    "predicted_start": timing.predicted_start,
                    "predicted_end": timing.predicted_end,
                    "window_end": timing.window_end,
                    "available_t": timing.available_t,
                    "score_index": int(idx),
                    "true_label": int(label),
                    "slow_probability": float(slow_p),
                    "fast_z": float(fz),
                    "fast_mae": float(fmae),
                    "fast_energy": float(fene),
                    "fast_roughness": float(frou),
                    "fast_spread": float(fspr),
                    "slow_fast_probability": float(score),
                    "warning_probability": float(wprob) if np.isfinite(wprob) else math.nan,
                    "rolling_dynamic_threshold": float(thr) if np.isfinite(thr) else math.nan,
                    "slow_gate_threshold": float(slow_gate_threshold),
                    "slow_gate_pass": int(float(slow_p) >= slow_gate_threshold),
                    "rolling_warning_state": int(state),
                    "pred_label": int(float(score) >= threshold),
                }
            )

    y_true = np.concatenate(test_y)
    y_score = np.concatenate(test_s)
    metrics = _metrics(y_true, y_score, threshold)
    pd.DataFrame(prob_rows).to_csv(output_dir / "window_probabilities.csv", index=False)
    pd.DataFrame(loc_rows).to_csv(output_dir / "localization.csv", index=False)
    pd.DataFrame(prediction_window_rows).to_csv(output_dir / "prediction_slow_windows.csv", index=False)
    return {
        **metrics,
        "event_mae": float(np.mean(event_errs)) if event_errs else math.nan,
        "warning_mean_lead_steps": float(np.mean(warning_leads)) if warning_leads else math.nan,
        "warning_hit_rate": float(np.mean(warning_hits)) if warning_hits else 0.0,
        "warning_false_alarm_rate": float(np.mean(warning_false)) if warning_false else 0.0,
        "warning_late_alarm_rate": float(np.mean(warning_late)) if warning_late else 0.0,
        "warning_no_alarm_rate": float(np.mean(warning_no_alarm)) if warning_no_alarm else 0.0,
        "warning_mean_detection_delay_steps": float(np.mean(warning_delays)) if warning_delays else math.nan,
        "learned_warning_mean_lead_steps": float(np.mean(learned_warning_leads)) if learned_warning_leads else math.nan,
        "learned_warning_hit_rate": float(np.mean(learned_warning_hits)) if learned_warning_hits else 0.0,
        "learned_warning_false_alarm_rate": float(np.mean(learned_warning_false)) if learned_warning_false else 0.0,
        "learned_warning_late_alarm_rate": float(np.mean(learned_warning_late)) if learned_warning_late else 0.0,
        "learned_warning_no_alarm_rate": float(np.mean(learned_warning_no_alarm)) if learned_warning_no_alarm else 0.0,
        "learned_warning_mean_detection_delay_steps": float(np.mean(learned_warning_delays)) if learned_warning_delays else math.nan,
        "threshold": float(threshold),
        "slow_gate_threshold": float(slow_gate_threshold),
        "learned_warning_threshold": float(readout_threshold),
        "warning_floor": float(warning_floor),
        "strict_useful_horizon": float(strict_useful_horizon),
        "best_alpha": float(alpha),
        "n_train_samples": float(X_train.shape[0]),
        "n_features_slow": float(train_rows[0]["slow_features"].shape[1]) if train_rows else math.nan,
        "n_features_fast_aux": float(train_rows[0]["fast_features"].shape[1]) if train_rows and include_fast_aux else 0.0,
        "include_fast_aux": 1.0 if include_fast_aux else 0.0,
        "use_prediction_aug": 1.0 if use_prediction_aug else 0.0,
    }


def _batch_from_npz(path: Path, source: str) -> TimeSeriesBatch:
    data = np.load(path)
    values = np.asarray(data["values"], dtype=np.float32)
    event_steps = np.asarray(data["event_steps"], dtype=int)
    dts = np.asarray(data["dts"], dtype=float)
    samples = []
    for idx in range(values.shape[0]):
        dt = float(dts[idx]) if dts.shape[0] > idx else 1.0
        samples.append(
            TimeSeriesSample(
                values=values[idx],
                time=np.arange(values.shape[1], dtype=float) * dt,
                dt=dt,
                annotations=TippingAnnotation(response_steps=(int(event_steps[idx]),)),
                metadata={"source": source, "loaded_from_npz": str(path)},
            )
        )
    return TimeSeriesBatch(tuple(samples), {"source": source, "loaded_from_npz": str(path)})


def _load_existing_split(existing_data_root: Path, dataset: str) -> tuple[TimeSeriesBatch, TimeSeriesBatch, TimeSeriesBatch]:
    return (
        _batch_from_npz(existing_data_root / "train_series.npz", dataset),
        _batch_from_npz(existing_data_root / "val_series.npz", dataset),
        _batch_from_npz(existing_data_root / "test_series.npz", dataset),
    )


def _condition_from_existing_root(existing_data_root: Path | None) -> tuple[str, float]:
    if existing_data_root is None:
        return "colored_0.000", 0.0
    label = existing_data_root.name
    if label.startswith("sigma_"):
        try:
            return label, float(label.replace("sigma_", "", 1))
        except ValueError:
            return label, math.nan
    if label.startswith("colored_"):
        try:
            return label, float(label.replace("colored_", "", 1))
        except ValueError:
            return label, math.nan
    return label, math.nan


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the canonical slow-fast rolling prediction RC-TPD method.")
    parser.add_argument("--dataset-root", default=str(ROOT / "data" / "real"))
    parser.add_argument("--existing-data-root", default="", help="Optional directory containing train/val/test_series.npz.")
    parser.add_argument("--run-name", default="slow_fast_warning_20260413")
    parser.add_argument("--datasets", default="do_ice_core")
    parser.add_argument("--segment-len", type=int, default=200)
    parser.add_argument("--n-total", type=int, default=24)
    parser.add_argument("--history", type=int, default=5)
    parser.add_argument("--k", type=float, default=2.5)
    parser.add_argument("--consecutive", type=int, default=1)
    parser.add_argument("--floor-mult", type=float, default=1.0)
    parser.add_argument("--readout-history", type=int, default=5)
    parser.add_argument("--readout-useful-horizon", type=int, default=45)
    parser.add_argument("--readout-min-lead", type=int, default=0)
    parser.add_argument("--output-root", default=str(ROOT / "results" / "real_non_eeg_minimal"))
    parser.add_argument("--disable-fast-aux", action="store_true")
    args = parser.parse_args()

    cfg = real.MiniConfig(segment_len=int(args.segment_len), n_total=int(args.n_total))
    real.seed_everything(cfg.seed)
    existing_data_root = Path(args.existing_data_root) if str(args.existing_data_root).strip() else None
    datasets = {} if existing_data_root is not None else real.load_real_datasets(Path(args.dataset_root), cfg)
    selected = [item.strip() for item in str(args.datasets).split(",") if item.strip()]
    run_root = real.ensure_dir(Path(args.output_root) / args.run_name)
    rule = WarningRule(
        history=int(args.history),
        k=float(args.k),
        consecutive=int(args.consecutive),
        floor_mult=float(args.floor_mult),
    )
    readout_cfg = LearnedReadoutConfig(
        history=int(args.readout_history),
        useful_horizon=int(args.readout_useful_horizon),
        min_lead=int(args.readout_min_lead),
    )
    rows = []
    for name in selected:
        if existing_data_root is not None:
            train, val, test = _load_existing_split(existing_data_root, name)
        elif name not in datasets:
            print(f"skip missing dataset: {name}")
            continue
        else:
            train, val, test = real.split_batch(datasets[name], name)
            train, val, test = real.add_standard_scale_colored_noise(train, val, test, sigma=0.0, tau=12.0, seed=cfg.seed)
        condition_label, noise_sigma = _condition_from_existing_root(existing_data_root)
        dataset_dir = real.ensure_dir(run_root / "data" / name / condition_label)
        real.save_windows(train, val, test, dataset_dir, cfg)
        model_name = "slow-only-pre" if args.disable_fast_aux else "slow-fast"
        out = real.ensure_dir(run_root / "results" / name / condition_label / model_name)
        metrics = run_unified_multiscale_model(
            train,
            val,
            test,
            out,
            cfg,
            rule,
            readout_cfg,
            include_fast_aux=not args.disable_fast_aux,
        )
        row = {
            "dataset": name,
            "model": model_name,
            "condition": condition_label,
            "noise_sigma": noise_sigma,
            "noise_tau": 12.0,
            **metrics,
            "warning_history": rule.history,
            "warning_k": rule.k,
            "warning_consecutive": rule.consecutive,
            "warning_floor_mult": rule.floor_mult,
            "readout_history": readout_cfg.history,
            "readout_useful_horizon": readout_cfg.useful_horizon,
            "readout_min_lead": readout_cfg.min_lead,
            "warning_available_time_rule": "causal_feature_available_t",
            "useful_warning_horizon": metrics.get("strict_useful_horizon"),
            "window_size": cfg.window_size,
            "forecast_horizon": 1,
            "prediction_fraction": cfg.rc_prediction_fraction_slow,
        }
        rows.append(row)
        print(
            f"{name}: auroc={metrics['auroc']:.4f}, auprc={metrics['auprc']:.4f}, "
            f"event_mae={metrics['event_mae']:.2f}, warning_lead={metrics['warning_mean_lead_steps']:.2f}, "
            f"hit={metrics['warning_hit_rate']:.3f}, false={metrics['warning_false_alarm_rate']:.3f}"
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(run_root / "summary.csv", index=False)
    print(f"saved {run_root}")


if __name__ == "__main__":
    main()
