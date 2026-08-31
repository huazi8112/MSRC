from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import (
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

from .batch_experiment import BatchRCTPDConfig, _event_steps, _top_k_peak_indices
from .data_schema import TimeSeriesBatch, TimeSeriesSample
from .features import RCTPDFeatureExtractor, _temporal_smooth_matrix
from .pipeline import build_classifier, build_extractor
from .plotting import ensure_dir, save_event_score_plot, save_roc_pr_plots
from .prediction_detection import ReservoirOneStepPredictor, _window_fast_gate_signal
from .windowing import WindowSpec, make_windows


@dataclass(frozen=True)
class PredictionAugmentedRCTPDConfig:
    batch: BatchRCTPDConfig
    prediction_fraction: float = 0.25
    score_smoothing_mode: str = "causal_mean"
    score_smoothing_kernel: int = 3
    use_white_noise_sampled_pred: bool = False
    white_noise_sampling_mode: str = "gaussian"
    noise_scale_factor: float = 1.0
    use_fast_gate_fusion: bool = False
    gate_a: float = 1.0
    gate_b: float = 0.0
    gate_min: float = 0.1
    gate_max: float = 0.9
    fast_gate_smooth_kernel: int = 3
    raw_train_batch: TimeSeriesBatch | None = None
    raw_test_batch: TimeSeriesBatch | None = None


@dataclass(frozen=True)
class HalfPredSequence:
    indices: np.ndarray
    delta_features: np.ndarray
    half_window_mae: np.ndarray


def _observed_length(window_size: int, prediction_fraction: float) -> int:
    observed_len = max(2, int(round(float(window_size) * (1.0 - float(prediction_fraction)))))
    return min(observed_len, int(window_size) - 1)


def _prediction_suffix_length(window_size: int, forecast_horizon: int, prediction_fraction: float) -> int:
    return int(window_size + forecast_horizon - _observed_length(window_size, prediction_fraction))


def _smooth_scores(scores: np.ndarray, kernel_size: int = 3, mode: str = "causal_mean") -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1:
        raise ValueError(f"scores must have shape (T,), got {scores.shape}")
    if scores.shape[0] <= 1:
        return scores

    key = str(mode).strip().lower()
    if key == "none" or kernel_size <= 1:
        return scores

    if key == "causal_mean":
        out = np.empty_like(scores, dtype=float)
        csum = np.cumsum(scores, dtype=float)
        for i in range(scores.shape[0]):
            start = max(0, i - kernel_size + 1)
            total = csum[i] - (csum[start - 1] if start > 0 else 0.0)
            out[i] = total / float(i - start + 1)
        return out

    if key == "ema":
        alpha = 2.0 / float(kernel_size + 1)
        out = np.empty_like(scores, dtype=float)
        out[0] = scores[0]
        for i in range(1, scores.shape[0]):
            out[i] = alpha * scores[i] + (1.0 - alpha) * out[i - 1]
        return out

    raise ValueError(f"Unsupported score smoothing mode: {mode}")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return 1.0 / (1.0 + np.exp(-x))


def _positive_radius(config: BatchRCTPDConfig) -> int:
    return max(int(config.peak_tolerance), max(1, config.pipeline.stride // 2))


def _guard_band(config: BatchRCTPDConfig) -> int:
    return config.pipeline.window_size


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


def _match_event_error(predicted: np.ndarray, truth: np.ndarray) -> tuple[float, float, float]:
    if truth.shape[0] == 0 or predicted.shape[0] == 0:
        return float("nan"), float("nan"), float("nan")
    size = min(predicted.shape[0], truth.shape[0])
    pred = np.sort(predicted)[:size].astype(float)
    tgt = np.sort(truth)[:size].astype(float)
    signed = float(np.mean(pred - tgt))
    return (
        float(mean_absolute_error(tgt, pred)),
        float(np.sqrt(mean_squared_error(tgt, pred))),
        signed,
    )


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


def _build_fast_residual_batch(raw_batch: TimeSeriesBatch, slow_batch: TimeSeriesBatch) -> TimeSeriesBatch:
    if raw_batch.n_samples != slow_batch.n_samples:
        raise ValueError("raw_batch and slow_batch must have the same number of samples.")

    samples = []
    for raw_sample, slow_sample in zip(raw_batch.samples, slow_batch.samples):
        if raw_sample.values.shape != slow_sample.values.shape:
            raise ValueError("raw and slow samples must have the same shape to build fast residual.")
        fast_values = np.asarray(raw_sample.values, dtype=float) - np.asarray(slow_sample.values, dtype=float)
        metadata = dict(raw_sample.metadata)
        metadata["fast_residual"] = True
        samples.append(
            TimeSeriesSample(
                values=fast_values,
                time=raw_sample.time.copy(),
                dt=raw_sample.dt,
                annotations=raw_sample.annotations,
                metadata=metadata,
            )
        )
    batch_meta = dict(raw_batch.metadata)
    batch_meta["fast_residual"] = True
    return TimeSeriesBatch(samples=tuple(samples), metadata=batch_meta)


def _fit_prediction_augmented_branch(
    train_batch: TimeSeriesBatch,
    config: PredictionAugmentedRCTPDConfig,
) -> tuple[ReservoirOneStepPredictor, RCTPDFeatureExtractor, object, np.ndarray, np.ndarray, list[float]]:
    predictor = ReservoirOneStepPredictor(config.batch.pipeline)
    predictor.fit(train_batch)
    extractor = build_extractor(config.batch.pipeline)

    x_parts = []
    y_parts = []
    train_pred_mae = []
    for sample in train_batch.samples:
        seq = extract_half_pred_delta_features(
            sample,
            extractor,
            predictor,
            prediction_fraction=config.prediction_fraction,
        )
        labels = _classification_labels(sample, seq.indices, config.batch)
        valid = labels >= 0
        x_parts.append(seq.delta_features[valid])
        y_parts.append(labels[valid])
        train_pred_mae.append(float(np.mean(seq.half_window_mae)))

    X_train = np.vstack(x_parts)
    y_train = np.concatenate(y_parts)
    model = build_classifier(config.batch.pipeline)
    model.fit(X_train, y_train)
    return predictor, extractor, model, X_train, y_train, train_pred_mae


def _score_prediction_augmented_sample(
    sample: TimeSeriesSample,
    predictor: ReservoirOneStepPredictor,
    extractor: RCTPDFeatureExtractor,
    model: object,
    config: PredictionAugmentedRCTPDConfig,
) -> tuple[HalfPredSequence, np.ndarray, np.ndarray]:
    seq = extract_half_pred_delta_features(
        sample,
        extractor,
        predictor,
        prediction_fraction=config.prediction_fraction,
    )
    labels = _classification_labels(sample, seq.indices, config.batch)
    scores_full = model.predict_proba(seq.delta_features)[:, 1]
    scores_full = _smooth_scores(
        scores_full,
        kernel_size=int(config.score_smoothing_kernel),
        mode=config.score_smoothing_mode,
    )
    return seq, labels, scores_full


def _fuse_scores_with_fast_gate(
    indices_slow: np.ndarray,
    scores_slow: np.ndarray,
    indices_raw: np.ndarray,
    scores_raw: np.ndarray,
    indices_fast: np.ndarray,
    z_fast: np.ndarray,
    *,
    gate_a: float,
    gate_b: float,
    gate_min: float,
    gate_max: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    slow_map = {int(idx): float(score) for idx, score in zip(indices_slow, scores_slow)}
    raw_map = {int(idx): float(score) for idx, score in zip(indices_raw, scores_raw)}
    fast_map = {int(idx): float(score) for idx, score in zip(indices_fast, z_fast)}

    common = sorted(set(slow_map) & set(raw_map) & set(fast_map))
    if len(common) == 0:
        raise ValueError("No common indices found across slow, raw, and fast branches.")
    if len(common) != len(indices_slow) or len(common) != len(indices_raw):
        missing_slow = sorted(set(int(x) for x in indices_slow) - set(common))
        missing_raw = sorted(set(int(x) for x in indices_raw) - set(common))
        missing_fast = sorted(set(int(x) for x in indices_fast) - set(common))
        raise ValueError(
            f"Gate fusion alignment failed. missing_slow={missing_slow[:5]}, "
            f"missing_raw={missing_raw[:5]}, missing_fast={missing_fast[:5]}"
        )

    fused_indices = np.asarray(common, dtype=int)
    slow_aligned = np.asarray([slow_map[idx] for idx in common], dtype=float)
    raw_aligned = np.asarray([raw_map[idx] for idx in common], dtype=float)
    fast_aligned = np.asarray([fast_map[idx] for idx in common], dtype=float)

    lambdas = _sigmoid(-(float(gate_a) * fast_aligned + float(gate_b)))
    lambdas = np.clip(lambdas, float(gate_min), float(gate_max))
    fused_scores = lambdas * slow_aligned + (1.0 - lambdas) * raw_aligned
    return fused_indices, fused_scores, lambdas


def _build_half_pred_segment(
    series: np.ndarray,
    window: WindowSpec,
    predictor: ReservoirOneStepPredictor,
    *,
    window_size: int,
    forecast_horizon: int,
    prediction_fraction: float,
) -> tuple[np.ndarray, float]:
    total_len = window_size + forecast_horizon
    segment = np.asarray(series[window.start : window.start + total_len], dtype=float)
    if segment.shape[0] != total_len:
        raise ValueError(f"Expected segment length {total_len}, got {segment.shape[0]}.")

    observed_len = _observed_length(window_size, prediction_fraction)
    future_len = total_len - observed_len

    context = segment[:observed_len]
    target_future = segment[observed_len:]
    pred_future = predictor.rollout_from_context(context, horizon=future_len)
    hybrid = np.vstack([context, pred_future])
    pred_mae = float(np.mean(np.abs(pred_future - target_future)))
    return hybrid, pred_mae


def fit_white_noise_distribution_from_batch(
    raw_batch: TimeSeriesBatch,
    slow_batch: TimeSeriesBatch,
) -> dict[str, np.ndarray]:
    if raw_batch.n_samples != slow_batch.n_samples:
        raise ValueError("raw_batch and slow_batch must have the same number of samples.")

    residual_blocks = []
    for raw_sample, slow_sample in zip(raw_batch.samples, slow_batch.samples):
        if raw_sample.values.shape != slow_sample.values.shape:
            raise ValueError("raw and slow samples must have the same shape.")
        residual_blocks.append(np.asarray(raw_sample.values, dtype=float) - np.asarray(slow_sample.values, dtype=float))

    residual_all = np.concatenate(residual_blocks, axis=0)
    mean_per_channel = residual_all.mean(axis=0)
    std_per_channel = residual_all.std(axis=0)
    if np.any(std_per_channel <= 0.0):
        raise ValueError("Estimated white-noise residual std must be positive for every channel.")
    return {
        "mean_per_channel": mean_per_channel.astype(float),
        "std_per_channel": std_per_channel.astype(float),
    }


def sample_white_noise(
    dist_params: dict[str, np.ndarray],
    shape: tuple[int, int],
    rng: np.random.Generator,
    scale_factor: float = 1.0,
) -> np.ndarray:
    mean_per_channel = np.asarray(dist_params["mean_per_channel"], dtype=float)
    std_per_channel = np.asarray(dist_params["std_per_channel"], dtype=float)
    if shape[1] != mean_per_channel.shape[0] or shape[1] != std_per_channel.shape[0]:
        raise ValueError("Requested white-noise sample shape is incompatible with distribution parameters.")
    noise = rng.normal(loc=mean_per_channel, scale=std_per_channel, size=shape)
    return float(scale_factor) * noise


def _build_slow_noise_sampled_segment(
    series: np.ndarray,
    window: WindowSpec,
    predictor: ReservoirOneStepPredictor,
    *,
    window_size: int,
    forecast_horizon: int,
    prediction_fraction: float,
    noise_dist_params: dict[str, np.ndarray],
    rng: np.random.Generator,
    noise_scale_factor: float,
) -> tuple[np.ndarray, float]:
    total_len = window_size + forecast_horizon
    segment = np.asarray(series[window.start : window.start + total_len], dtype=float)
    if segment.shape[0] != total_len:
        raise ValueError(f"Expected segment length {total_len}, got {segment.shape[0]}.")

    observed_len = max(2, int(round(window_size * (1.0 - prediction_fraction))))
    observed_len = min(observed_len, window_size - 1)
    future_len = total_len - observed_len

    context = segment[:observed_len]
    target_future = segment[observed_len:]
    pred_future_slow = predictor.rollout_from_context(context, horizon=future_len)
    sampled_noise = sample_white_noise(
        noise_dist_params,
        shape=pred_future_slow.shape,
        rng=rng,
        scale_factor=noise_scale_factor,
    )
    pred_future_noisy = pred_future_slow + sampled_noise
    hybrid = np.vstack([context, pred_future_noisy])
    pred_mae = float(np.mean(np.abs(pred_future_noisy - target_future)))
    return hybrid, pred_mae


def extract_half_pred_delta_features(
    sample: TimeSeriesSample,
    extractor: RCTPDFeatureExtractor,
    predictor: ReservoirOneStepPredictor,
    *,
    prediction_fraction: float,
) -> HalfPredSequence:
    series = np.asarray(sample.values, dtype=float)
    if extractor.forecast_horizon != 1:
        raise ValueError("Prediction-augmented RC-TPD currently requires forecast_horizon=1.")

    inputs, _targets = extractor._prepare_supervised_data(series)
    windows = make_windows(
        n_samples=inputs.shape[0],
        window_size=extractor.window_size,
        stride=extractor.stride,
    )

    readout_vectors = []
    end_indices = []
    pred_mae = []
    for window in windows:
        hybrid_segment, local_mae = _build_half_pred_segment(
            series,
            window,
            predictor,
            window_size=extractor.window_size,
            forecast_horizon=extractor.forecast_horizon,
            prediction_fraction=prediction_fraction,
        )
        local_inputs = hybrid_segment[:-extractor.forecast_horizon]
        local_targets = hybrid_segment[extractor.forecast_horizon :]
        reservoir = extractor._build_reservoir(input_dim=local_inputs.shape[1])
        local_states = reservoir.run(local_inputs)
        readout_vectors.append(extractor._fit_window_readout(local_states, local_targets))
        center_index = window.start + (window.stop - window.start) // 2
        end_indices.append(center_index + extractor.forecast_horizon)
        pred_mae.append(local_mae)

    readout_matrix = np.vstack(readout_vectors)
    return HalfPredSequence(
        indices=np.asarray(end_indices[1:], dtype=int),
        delta_features=np.diff(readout_matrix, axis=0),
        half_window_mae=np.asarray(pred_mae[1:], dtype=float),
    )


def extract_white_noise_sampled_delta_features(
    sample: TimeSeriesSample,
    extractor: RCTPDFeatureExtractor,
    predictor: ReservoirOneStepPredictor,
    *,
    prediction_fraction: float,
    noise_dist_params: dict[str, np.ndarray],
    noise_scale_factor: float,
    rng: np.random.Generator,
) -> HalfPredSequence:
    series = np.asarray(sample.values, dtype=float)
    if extractor.forecast_horizon != 1:
        raise ValueError("Prediction-augmented RC-TPD currently requires forecast_horizon=1.")

    inputs, _targets = extractor._prepare_supervised_data(series)
    windows = make_windows(
        n_samples=inputs.shape[0],
        window_size=extractor.window_size,
        stride=extractor.stride,
    )

    readout_vectors = []
    end_indices = []
    pred_mae = []
    for window in windows:
        hybrid_segment, local_mae = _build_slow_noise_sampled_segment(
            series,
            window,
            predictor,
            window_size=extractor.window_size,
            forecast_horizon=extractor.forecast_horizon,
            prediction_fraction=prediction_fraction,
            noise_dist_params=noise_dist_params,
            rng=rng,
            noise_scale_factor=noise_scale_factor,
        )
        local_inputs = hybrid_segment[:-extractor.forecast_horizon]
        local_targets = hybrid_segment[extractor.forecast_horizon :]
        reservoir = extractor._build_reservoir(input_dim=local_inputs.shape[1])
        local_states = reservoir.run(local_inputs)
        readout_vectors.append(extractor._fit_window_readout(local_states, local_targets))
        center_index = window.start + (window.stop - window.start) // 2
        end_indices.append(center_index + extractor.forecast_horizon)
        pred_mae.append(local_mae)

    readout_matrix = np.vstack(readout_vectors)
    return HalfPredSequence(
        indices=np.asarray(end_indices[1:], dtype=int),
        delta_features=np.diff(readout_matrix, axis=0),
        half_window_mae=np.asarray(pred_mae[1:], dtype=float),
    )


def run_white_noise_sampled_prediction_augmented_rctpd_experiment(
    raw_train_batch: TimeSeriesBatch,
    raw_test_batch: TimeSeriesBatch,
    slow_train_batch: TimeSeriesBatch,
    slow_test_batch: TimeSeriesBatch,
    config: PredictionAugmentedRCTPDConfig,
) -> dict[str, float]:
    if config.white_noise_sampling_mode != "gaussian":
        raise ValueError(f"Unsupported white_noise_sampling_mode: {config.white_noise_sampling_mode}")

    noise_dist_params = fit_white_noise_distribution_from_batch(raw_train_batch, slow_train_batch)
    predictor = ReservoirOneStepPredictor(config.batch.pipeline)
    predictor.fit(slow_train_batch)
    extractor = build_extractor(config.batch.pipeline)

    train_rng = np.random.default_rng(config.batch.pipeline.seed + 7000)
    x_parts = []
    y_parts = []
    train_pred_mae = []
    for sample_idx, sample in enumerate(slow_train_batch.samples):
        seq = extract_white_noise_sampled_delta_features(
            sample,
            extractor,
            predictor,
            prediction_fraction=config.prediction_fraction,
            noise_dist_params=noise_dist_params,
            noise_scale_factor=config.noise_scale_factor,
            rng=np.random.default_rng(train_rng.integers(0, 2**32 - 1) + sample_idx),
        )
        labels = _classification_labels(sample, seq.indices, config.batch)
        valid = labels >= 0
        x_parts.append(seq.delta_features[valid])
        y_parts.append(labels[valid])
        train_pred_mae.append(float(np.mean(seq.half_window_mae)))

    X_train = np.vstack(x_parts)
    y_train = np.concatenate(y_parts)
    model = build_classifier(config.batch.pipeline)
    model.fit(X_train, y_train)
    train_pred = model.predict(X_train)

    test_event_mae = []
    test_event_rmse = []
    test_signed = []
    test_pred_mae = []
    test_first_alarm_mae = []
    test_first_alarm_signed = []
    y_test_all = []
    y_score_all = []
    output_dir = ensure_dir(config.batch.output_dir)
    sample_plot_dir = ensure_dir(Path(output_dir) / "sample_plots")

    test_rng = np.random.default_rng(config.batch.pipeline.seed + 9000)
    for sample_idx, sample in enumerate(slow_test_batch.samples):
        seq = extract_white_noise_sampled_delta_features(
            sample,
            extractor,
            predictor,
            prediction_fraction=config.prediction_fraction,
            noise_dist_params=noise_dist_params,
            noise_scale_factor=config.noise_scale_factor,
            rng=np.random.default_rng(test_rng.integers(0, 2**32 - 1) + sample_idx),
        )
        labels = _classification_labels(sample, seq.indices, config.batch)
        scores_full = model.predict_proba(seq.delta_features)[:, 1]
        scores_full = _smooth_scores(
            scores_full,
            kernel_size=int(config.score_smoothing_kernel),
            mode=config.score_smoothing_mode,
        )
        test_pred_mae.append(float(np.mean(seq.half_window_mae)))

        valid = labels >= 0
        if np.any(valid):
            y_test_all.append(labels[valid])
            y_score_all.append(scores_full[valid])

        truth = np.asarray(_event_steps(sample, config.batch.event_source), dtype=int)
        pred = _top_k_peak_indices(scores_full, seq.indices, max(1, truth.shape[0]))
        mae, rmse, signed = _match_event_error(pred, truth)
        if np.isfinite(mae):
            test_event_mae.append(mae)
            test_event_rmse.append(rmse)
            test_signed.append(signed)
        first_alarm = _first_crossing_index(scores_full, seq.indices, threshold=0.5)
        first_alarm_mae, first_alarm_signed = _match_first_alarm_error(first_alarm, truth)
        if np.isfinite(first_alarm_mae):
            test_first_alarm_mae.append(first_alarm_mae)
            test_first_alarm_signed.append(first_alarm_signed)

        save_event_score_plot(
            sample=sample,
            score_indices=seq.indices,
            score_values=scores_full,
            predicted_steps=pred,
            true_steps=tuple(int(x) for x in truth),
            output_path=sample_plot_dir / f"test_sample_{sample_idx:02d}.png",
            title="Slow white-noise sampled prediction-augmented RC-TPD",
        )

    if y_test_all:
        y_test_vec = np.concatenate(y_test_all)
        y_score_vec = np.concatenate(y_score_all)
        if np.unique(y_test_vec).shape[0] >= 2:
            test_auroc = float(roc_auc_score(y_test_vec, y_score_vec))
            test_auprc = float(average_precision_score(y_test_vec, y_score_vec))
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
            test_auroc = float("nan")
            test_auprc = float("nan")
            plot_paths = {}
        y_pred_vec = (y_score_vec >= 0.5).astype(int)
        precision = float(precision_score(y_test_vec, y_pred_vec, zero_division=0))
        recall = float(recall_score(y_test_vec, y_pred_vec, zero_division=0))
        f1 = float(f1_score(y_test_vec, y_pred_vec, zero_division=0))
    else:
        test_auroc = float("nan")
        test_auprc = float("nan")
        precision = float("nan")
        recall = float("nan")
        f1 = float("nan")
        plot_paths = {}

    return {
        "n_train_samples": float(X_train.shape[0]),
        "n_features": float(X_train.shape[1]),
        "n_train_series": float(slow_train_batch.n_samples),
        "n_test_series": float(slow_test_batch.n_samples),
        "train_accuracy": float(np.mean(train_pred == y_train)),
        "positive_rate": float(np.mean(y_train)),
        "train_half_window_mae": float(np.mean(train_pred_mae)) if train_pred_mae else float("nan"),
        "test_half_window_mae": float(np.mean(test_pred_mae)) if test_pred_mae else float("nan"),
        "test_event_mae": float(np.mean(test_event_mae)) if test_event_mae else float("nan"),
        "test_event_rmse": float(np.mean(test_event_rmse)) if test_event_rmse else float("nan"),
        "test_signed_error": float(np.mean(test_signed)) if test_signed else float("nan"),
        "test_first_alarm_mae_at_0_5": (
            float(np.mean(test_first_alarm_mae)) if test_first_alarm_mae else float("nan")
        ),
        "test_first_alarm_signed_error_at_0_5": (
            float(np.mean(test_first_alarm_signed)) if test_first_alarm_signed else float("nan")
        ),
        "test_auroc": test_auroc,
        "test_auprc": test_auprc,
        "test_precision_at_0_5": precision,
        "test_recall_at_0_5": recall,
        "test_f1_at_0_5": f1,
        "white_noise_sampling_mode": 1.0 if config.white_noise_sampling_mode == "gaussian" else float("nan"),
        "noise_scale_factor": float(config.noise_scale_factor),
        "white_residual_mean_abs_mean": float(np.mean(np.abs(noise_dist_params["mean_per_channel"]))),
        "white_residual_std_mean": float(np.mean(noise_dist_params["std_per_channel"])),
        "sample_plot_dir": str(sample_plot_dir),
        **plot_paths,
    }


def run_prediction_augmented_rctpd_experiment(
    train_batch: TimeSeriesBatch,
    test_batch: TimeSeriesBatch,
    config: PredictionAugmentedRCTPDConfig,
) -> dict[str, float]:
    use_gate = bool(config.use_fast_gate_fusion)
    if use_gate and (config.raw_train_batch is None or config.raw_test_batch is None):
        raise ValueError("raw_train_batch and raw_test_batch are required when use_fast_gate_fusion=True.")

    slow_predictor, slow_extractor, slow_model, X_train, y_train, train_pred_mae = _fit_prediction_augmented_branch(
        train_batch,
        config,
    )
    train_pred = slow_model.predict(X_train)

    raw_predictor = None
    raw_extractor = None
    raw_model = None
    fast_predictor = None
    fast_train_batch = None
    fast_test_batch = None
    if use_gate:
        assert config.raw_train_batch is not None
        assert config.raw_test_batch is not None
        raw_predictor, raw_extractor, raw_model, _x_raw, _y_raw, _train_raw_mae = _fit_prediction_augmented_branch(
            config.raw_train_batch,
            config,
        )
        fast_train_batch = _build_fast_residual_batch(config.raw_train_batch, train_batch)
        fast_test_batch = _build_fast_residual_batch(config.raw_test_batch, test_batch)
        fast_predictor = ReservoirOneStepPredictor(config.batch.pipeline)
        fast_predictor.fit(fast_train_batch)

    test_event_mae = []
    test_event_rmse = []
    test_signed = []
    test_pred_mae = []
    test_first_alarm_mae = []
    test_first_alarm_signed = []
    y_test_all = []
    y_score_all = []
    gate_lambda_values = []
    fast_gate_feature_values = []
    fast_z_values = []
    output_dir = ensure_dir(config.batch.output_dir)
    sample_plot_dir = ensure_dir(Path(output_dir) / "sample_plots")
    for sample_idx, sample in enumerate(test_batch.samples):
        slow_seq, labels, slow_scores_full = _score_prediction_augmented_sample(
            sample,
            slow_predictor,
            slow_extractor,
            slow_model,
            config,
        )
        test_pred_mae.append(float(np.mean(slow_seq.half_window_mae)))
        scores_full = slow_scores_full

        if use_gate:
            assert raw_predictor is not None
            assert raw_extractor is not None
            assert raw_model is not None
            assert fast_predictor is not None
            assert fast_test_batch is not None
            raw_sample = config.raw_test_batch.samples[sample_idx]
            raw_seq, _raw_labels, raw_scores_full = _score_prediction_augmented_sample(
                raw_sample,
                raw_predictor,
                raw_extractor,
                raw_model,
                config,
            )
            fast_sample = fast_test_batch.samples[sample_idx]
            fast_indices, fast_window_mae, z_fast = _window_fast_gate_signal(
                fast_predictor,
                fast_sample.values,
                config,
            )
            fused_indices, fused_scores, lambdas = _fuse_scores_with_fast_gate(
                slow_seq.indices,
                slow_scores_full,
                raw_seq.indices,
                raw_scores_full,
                fast_indices,
                z_fast,
                gate_a=config.gate_a,
                gate_b=config.gate_b,
                gate_min=config.gate_min,
                gate_max=config.gate_max,
            )
            if not np.array_equal(fused_indices, slow_seq.indices):
                raise ValueError("Fused indices do not match slow branch indices.")
            scores_full = fused_scores
            gate_lambda_values.extend(lambdas.tolist())
            fast_gate_feature_values.extend(fast_window_mae.tolist())
            fast_z_values.extend(z_fast.tolist())

        valid = labels >= 0
        if np.any(valid):
            y_test_all.append(labels[valid])
            y_score_all.append(scores_full[valid])

        truth = np.asarray(_event_steps(sample, config.batch.event_source), dtype=int)
        pred = _top_k_peak_indices(scores_full, slow_seq.indices, max(1, truth.shape[0]))
        mae, rmse, signed = _match_event_error(pred, truth)
        if np.isfinite(mae):
            test_event_mae.append(mae)
            test_event_rmse.append(rmse)
            test_signed.append(signed)
        first_alarm = _first_crossing_index(scores_full, slow_seq.indices, threshold=0.5)
        first_alarm_mae, first_alarm_signed = _match_first_alarm_error(first_alarm, truth)
        if np.isfinite(first_alarm_mae):
            test_first_alarm_mae.append(first_alarm_mae)
            test_first_alarm_signed.append(first_alarm_signed)

        save_event_score_plot(
            sample=sample,
            score_indices=slow_seq.indices,
            score_values=scores_full,
            predicted_steps=pred,
            true_steps=tuple(int(x) for x in truth),
            output_path=sample_plot_dir / f"test_sample_{sample_idx:02d}.png",
            title="Prediction-augmented RC-TPD" if not use_gate else "Fast-gate fusion RC-TPD",
        )

    if y_test_all:
        y_test_vec = np.concatenate(y_test_all)
        y_score_vec = np.concatenate(y_score_all)
        if np.unique(y_test_vec).shape[0] >= 2:
            test_auroc = float(roc_auc_score(y_test_vec, y_score_vec))
            test_auprc = float(average_precision_score(y_test_vec, y_score_vec))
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
            test_auroc = float("nan")
            test_auprc = float("nan")
            plot_paths = {}
        y_pred_vec = (y_score_vec >= 0.5).astype(int)
        precision = float(precision_score(y_test_vec, y_pred_vec, zero_division=0))
        recall = float(recall_score(y_test_vec, y_pred_vec, zero_division=0))
        f1 = float(f1_score(y_test_vec, y_pred_vec, zero_division=0))
    else:
        test_auroc = float("nan")
        test_auprc = float("nan")
        precision = float("nan")
        recall = float("nan")
        f1 = float("nan")
        plot_paths = {}

    return {
        "n_train_samples": float(X_train.shape[0]),
        "n_features": float(X_train.shape[1]),
        "n_train_series": float(train_batch.n_samples),
        "n_test_series": float(test_batch.n_samples),
        "train_accuracy": float(np.mean(train_pred == y_train)),
        "positive_rate": float(np.mean(y_train)),
        "train_half_window_mae": float(np.mean(train_pred_mae)) if train_pred_mae else float("nan"),
        "test_half_window_mae": float(np.mean(test_pred_mae)) if test_pred_mae else float("nan"),
        "test_event_mae": float(np.mean(test_event_mae)) if test_event_mae else float("nan"),
        "test_event_rmse": float(np.mean(test_event_rmse)) if test_event_rmse else float("nan"),
        "test_signed_error": float(np.mean(test_signed)) if test_signed else float("nan"),
        "test_first_alarm_mae_at_0_5": (
            float(np.mean(test_first_alarm_mae)) if test_first_alarm_mae else float("nan")
        ),
        "test_first_alarm_signed_error_at_0_5": (
            float(np.mean(test_first_alarm_signed)) if test_first_alarm_signed else float("nan")
        ),
        "test_auroc": test_auroc,
        "test_auprc": test_auprc,
        "test_precision_at_0_5": precision,
        "test_recall_at_0_5": recall,
        "test_f1_at_0_5": f1,
        "use_fast_gate_fusion": 1.0 if use_gate else 0.0,
        "gate_lambda_mean": float(np.mean(gate_lambda_values)) if gate_lambda_values else float("nan"),
        "gate_lambda_std": float(np.std(gate_lambda_values)) if gate_lambda_values else float("nan"),
        "fast_gate_feature_mean": (
            float(np.mean(fast_gate_feature_values)) if fast_gate_feature_values else float("nan")
        ),
        "fast_gate_feature_std": (
            float(np.std(fast_gate_feature_values)) if fast_gate_feature_values else float("nan")
        ),
        "fast_z_mean": float(np.mean(fast_z_values)) if fast_z_values else float("nan"),
        "fast_z_std": float(np.std(fast_z_values)) if fast_z_values else float("nan"),
        "gate_a": float(config.gate_a),
        "gate_b": float(config.gate_b),
        "gate_min": float(config.gate_min),
        "gate_max": float(config.gate_max),
        "sample_plot_dir": str(sample_plot_dir),
        **plot_paths,
    }
