from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge as SklearnRidge
from sklearn.metrics import average_precision_score, mean_absolute_error, mean_squared_error, roc_auc_score

from .data_schema import TimeSeriesBatch, TimeSeriesSample
from .pipeline import PipelineConfig
from .plotting import ensure_dir, save_event_score_plot
from .windowing import make_windows
from .upstream import ensure_upstream_on_path


ensure_upstream_on_path()

from reservoirpy.nodes import Reservoir  # noqa: E402


@dataclass(frozen=True)
class PredictionDetectionConfig:
    pipeline: PipelineConfig
    event_source: str = "response_steps"
    prediction_fraction: float = 0.25
    score_smoothing_mode: str = "causal_mean"
    score_name: str = "half_window_mae"
    fast_gate_smooth_kernel: int = 3
    output_dir: str = "results/prediction_detection"


def _event_steps(sample: TimeSeriesSample, source: str) -> tuple[int, ...]:
    if source == "response_steps":
        return tuple(int(x) for x in sample.annotations.response_steps)
    if source == "forcing_steps":
        return tuple(int(x) for x in sample.annotations.forcing_steps)
    raise ValueError(f"Unknown event source: {source}")


def _guard_band(config: PredictionDetectionConfig) -> int:
    return config.pipeline.window_size


def _positive_radius(config: PredictionDetectionConfig) -> int:
    return max(1, config.pipeline.stride // 2)


def _classification_labels(sample: TimeSeriesSample, indices: np.ndarray, config: PredictionDetectionConfig) -> np.ndarray:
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
    if k <= 0 or scores.shape[0] == 0:
        return np.empty((0,), dtype=int)
    k = min(k, scores.shape[0])
    top_positions = np.argpartition(scores, -k)[-k:]
    ordered = top_positions[np.argsort(scores[top_positions])[::-1]]
    return np.sort(indices[ordered]).astype(int)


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


def _observed_length(window_size: int, prediction_fraction: float) -> int:
    observed_len = max(2, int(round(float(window_size) * (1.0 - float(prediction_fraction)))))
    return min(observed_len, int(window_size) - 1)


def _smooth_scores_1d(scores: np.ndarray, kernel_size: int = 3, mode: str = "causal_mean") -> np.ndarray:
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


def _robust_zscore_1d(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    if x.ndim != 1:
        raise ValueError(f"values must have shape (T,), got {x.shape}")
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    scale = 1.4826 * mad + 1e-12
    return (x - med) / scale


def _pipeline_from_config(config: PredictionDetectionConfig | object) -> PipelineConfig:
    pipeline = getattr(config, "pipeline", None)
    if pipeline is not None:
        return pipeline
    batch = getattr(config, "batch", None)
    if batch is not None and getattr(batch, "pipeline", None) is not None:
        return batch.pipeline
    raise ValueError("Config does not provide a pipeline.")


class ReservoirOneStepPredictor:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.readout: SklearnRidge | None = None

    def _build_reservoir(self, input_dim: int) -> Reservoir:
        return Reservoir(
            units=self.config.reservoir_units,
            sr=self.config.spectral_radius,
            lr=self.config.leak_rate,
            input_scaling=1.0,
            input_connectivity=0.1,
            rc_connectivity=0.1,
            input_dim=input_dim,
            seed=self.config.seed,
        )

    def fit(self, batch: TimeSeriesBatch) -> None:
        states_blocks = []
        targets_blocks = []
        for sample in batch.samples:
            values = np.asarray(sample.values, dtype=float)
            if values.shape[0] < 3:
                continue
            inputs = values[:-1]
            targets = values[1:]
            reservoir = self._build_reservoir(input_dim=values.shape[1])
            states = reservoir.run(inputs)
            warmup = min(int(self.config.warmup), max(0, states.shape[0] - 1))
            states_blocks.append(states[warmup:])
            targets_blocks.append(targets[warmup:])

        X = np.vstack(states_blocks)
        y = np.vstack(targets_blocks)
        model = SklearnRidge(alpha=float(self.config.ridge))
        model.fit(X, y)
        self.readout = model

    def rollout_from_context(self, context: np.ndarray, horizon: int) -> np.ndarray:
        if self.readout is None:
            raise RuntimeError("Predictor must be fit before rollout.")
        x = np.asarray(context, dtype=float)
        if x.ndim != 2 or x.shape[0] < 2:
            raise ValueError(f"context must have shape (T, C) with T >= 2, got {x.shape}")
        if horizon <= 0:
            return np.zeros((0, x.shape[1]), dtype=float)

        reservoir = self._build_reservoir(input_dim=x.shape[1])
        state = None
        for step in x:
            state = reservoir.step(step)
        assert state is not None

        preds = []
        current_state = np.asarray(state, dtype=float).reshape(1, -1)
        current_input = x[-1]
        for _ in range(int(horizon)):
            nxt = self.readout.predict(current_state)[0]
            preds.append(nxt)
            current_state = np.asarray(reservoir.step(nxt), dtype=float).reshape(1, -1)
            current_input = nxt
        return np.vstack(preds)


def _window_prediction_score(
    predictor: ReservoirOneStepPredictor,
    sample: TimeSeriesSample,
    config: PredictionDetectionConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(sample.values, dtype=float)
    windows = make_windows(
        n_samples=sample.n_steps,
        window_size=config.pipeline.window_size,
        stride=config.pipeline.stride,
    )
    observed_len = _observed_length(config.pipeline.window_size, config.prediction_fraction)

    indices = []
    scores = []
    pred_mae = []
    for window in windows:
        segment = values[window.start : window.stop]
        context = segment[:observed_len]
        target_future = segment[observed_len:]
        pred_future = predictor.rollout_from_context(context, horizon=target_future.shape[0])
        error = pred_future - target_future
        score = float(np.mean(np.abs(error)))
        center_index = window.start + (window.stop - window.start) // 2
        indices.append(center_index + int(config.pipeline.forecast_horizon))
        scores.append(score)
        pred_mae.append(score)
    return np.asarray(indices, dtype=int), np.asarray(scores, dtype=float), np.asarray(pred_mae, dtype=float)


def _window_fast_gate_signal(
    predictor: ReservoirOneStepPredictor,
    fast_values: np.ndarray,
    config: PredictionDetectionConfig | BatchRCTPDConfig | object,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(fast_values, dtype=float)
    if values.ndim != 2:
        raise ValueError(f"fast_values must have shape (T, C), got {values.shape}")

    pipeline = _pipeline_from_config(config)
    prediction_fraction = float(getattr(config, "prediction_fraction", 0.25))
    smooth_kernel = int(getattr(config, "fast_gate_smooth_kernel", 3))

    windows = make_windows(
        n_samples=values.shape[0],
        window_size=pipeline.window_size,
        stride=pipeline.stride,
    )
    observed_len = _observed_length(pipeline.window_size, prediction_fraction)

    indices = []
    fast_window_mae = []
    for window in windows:
        segment = values[window.start : window.stop]
        context = segment[:observed_len]
        target_future = segment[observed_len:]
        pred_future = predictor.rollout_from_context(context, horizon=target_future.shape[0])
        local_mae = float(np.mean(np.abs(pred_future - target_future)))
        center_index = window.start + (window.stop - window.start) // 2
        indices.append(center_index + int(pipeline.forecast_horizon))
        fast_window_mae.append(local_mae)

    indices_arr = np.asarray(indices, dtype=int)
    fast_mae_arr = np.asarray(fast_window_mae, dtype=float)
    fast_mae_smooth = _smooth_scores_1d(
        fast_mae_arr,
        kernel_size=smooth_kernel,
        mode=getattr(config, "score_smoothing_mode", "causal_mean"),
    )
    z_fast = _robust_zscore_1d(fast_mae_smooth)
    return indices_arr, fast_mae_arr, z_fast


def run_prediction_detection_experiment(
    train_batch: TimeSeriesBatch,
    test_batch: TimeSeriesBatch,
    config: PredictionDetectionConfig,
) -> dict[str, float]:
    output_dir = ensure_dir(config.output_dir)
    predictor = ReservoirOneStepPredictor(config.pipeline)
    predictor.fit(train_batch)

    train_pred_window_mae = []
    train_event_mae = []
    train_event_rmse = []
    train_signed_error = []
    for sample in train_batch.samples:
        indices, scores, pred_mae = _window_prediction_score(predictor, sample, config)
        truth = np.asarray(_event_steps(sample, config.event_source), dtype=int)
        pred = _top_k_peak_indices(scores, indices, max(1, truth.shape[0]))
        mae, rmse, signed = _match_event_error(pred, truth)
        train_pred_window_mae.append(float(np.mean(pred_mae)))
        if np.isfinite(mae):
            train_event_mae.append(mae)
            train_event_rmse.append(rmse)
            train_signed_error.append(signed)

    y_test_all = []
    y_score_all = []
    test_pred_window_mae = []
    test_event_mae = []
    test_event_rmse = []
    test_signed_error = []
    test_first_alarm_mae = []
    test_first_alarm_signed_error = []
    sample_plot_dir = ensure_dir(Path(output_dir) / "sample_plots")
    for sample_idx, sample in enumerate(test_batch.samples):
        indices, scores, pred_mae = _window_prediction_score(predictor, sample, config)
        labels = _classification_labels(sample, indices, config)
        valid = labels >= 0
        if np.any(valid):
            y_test_all.append(labels[valid])
            y_score_all.append(scores[valid])

        truth = np.asarray(_event_steps(sample, config.event_source), dtype=int)
        pred = _top_k_peak_indices(scores, indices, max(1, truth.shape[0]))
        mae, rmse, signed = _match_event_error(pred, truth)
        test_pred_window_mae.append(float(np.mean(pred_mae)))
        if np.isfinite(mae):
            test_event_mae.append(mae)
            test_event_rmse.append(rmse)
            test_signed_error.append(signed)
        first_alarm = _first_crossing_index(scores, indices, threshold=0.5)
        if truth.shape[0] > 0 and np.isfinite(first_alarm):
            first_alarm_err = first_alarm - float(np.min(truth))
            test_first_alarm_mae.append(abs(first_alarm_err))
            test_first_alarm_signed_error.append(first_alarm_err)

        save_event_score_plot(
            sample=sample,
            score_indices=indices,
            score_values=scores,
            predicted_steps=pred,
            true_steps=tuple(int(x) for x in truth),
            output_path=sample_plot_dir / f"test_sample_{sample_idx:02d}.png",
            title="Prediction-based detection on slow scale",
        )

    if y_test_all:
        y_test_vec = np.concatenate(y_test_all)
        y_score_vec = np.concatenate(y_score_all)
        if np.unique(y_test_vec).shape[0] >= 2:
            test_auroc = float(roc_auc_score(y_test_vec, y_score_vec))
            test_auprc = float(average_precision_score(y_test_vec, y_score_vec))
        else:
            test_auroc = float("nan")
            test_auprc = float("nan")
    else:
        test_auroc = float("nan")
        test_auprc = float("nan")

    return {
        "train_half_window_mae": float(np.mean(train_pred_window_mae)) if train_pred_window_mae else float("nan"),
        "test_half_window_mae": float(np.mean(test_pred_window_mae)) if test_pred_window_mae else float("nan"),
        "train_event_mae": float(np.mean(train_event_mae)) if train_event_mae else float("nan"),
        "train_event_rmse": float(np.mean(train_event_rmse)) if train_event_rmse else float("nan"),
        "train_signed_error": float(np.mean(train_signed_error)) if train_signed_error else float("nan"),
        "test_event_mae": float(np.mean(test_event_mae)) if test_event_mae else float("nan"),
        "test_event_rmse": float(np.mean(test_event_rmse)) if test_event_rmse else float("nan"),
        "test_signed_error": float(np.mean(test_signed_error)) if test_signed_error else float("nan"),
        "test_first_alarm_mae_at_0_5": (
            float(np.mean(test_first_alarm_mae)) if test_first_alarm_mae else float("nan")
        ),
        "test_first_alarm_signed_error_at_0_5": (
            float(np.mean(test_first_alarm_signed_error))
            if test_first_alarm_signed_error
            else float("nan")
        ),
        "test_auroc": test_auroc,
        "test_auprc": test_auprc,
        "sample_plot_dir": str(sample_plot_dir),
    }
