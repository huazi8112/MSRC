from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .upstream import ensure_upstream_on_path
from .windowing import WindowSpec, make_windows, vectorize_matrix


ensure_upstream_on_path()

from reservoirpy.nodes import Reservoir, Ridge  # noqa: E402


def _signed_sqrt(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.sqrt(np.abs(x))


def _temporal_smooth_matrix(x: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim != 2:
        raise ValueError(f"x must have shape (T, F), got {x.shape}")
    if kernel_size <= 1 or x.shape[0] == 0:
        return x

    pad = kernel_size // 2
    kernel = np.full(kernel_size, 1.0 / kernel_size, dtype=float)
    padded = np.pad(x, ((pad, pad), (0, 0)), mode="edge")
    out = np.empty_like(x, dtype=float)
    for col in range(x.shape[1]):
        out[:, col] = np.convolve(padded[:, col], kernel, mode="valid")
    return out


@dataclass(frozen=True)
class ReservoirHyperparameters:
    units: int = 100
    sr: float = 0.9
    lr: float = 0.3
    input_scaling: float = 1.0
    input_connectivity: float = 0.1
    rc_connectivity: float = 0.1
    seed: int = 0


@dataclass(frozen=True)
class ReadoutHyperparameters:
    ridge: float = 1e-6
    warmup: int = 0


@dataclass(frozen=True)
class ExtractionResult:
    windows: list[WindowSpec]
    states: np.ndarray
    targets: np.ndarray
    readout_vectors: np.ndarray
    delta_features: np.ndarray
    state_mean_features: np.ndarray
    state_last_features: np.ndarray
    raw_window_features: np.ndarray
    readout_end_indices: np.ndarray
    delta_end_indices: np.ndarray


class RCTPDFeatureExtractor:
    def __init__(
        self,
        reservoir: ReservoirHyperparameters,
        readout: ReadoutHyperparameters,
        window_size: int,
        stride: int,
        forecast_horizon: int = 1,
        include_bias: bool = True,
    ) -> None:
        self.reservoir_hparams = reservoir
        self.readout_hparams = readout
        self.window_size = window_size
        self.stride = stride
        self.forecast_horizon = forecast_horizon
        self.include_bias = include_bias

    def _fit_local_linear_predictor(self, observed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(observed, dtype=float)
        if x.ndim != 2:
            raise ValueError(f"observed must have shape (T, C), got {x.shape}")
        if x.shape[0] < 2:
            raise ValueError("Need at least 2 observations to fit a local predictor.")

        inputs = x[:-1]
        targets = x[1:]
        bias = np.ones((inputs.shape[0], 1), dtype=float)
        design = np.hstack([inputs, bias])

        reg = float(self.readout_hparams.ridge)
        gram = design.T @ design
        penalty = reg * np.eye(gram.shape[0], dtype=float)
        weights = np.linalg.solve(gram + penalty, design.T @ targets)
        return weights[:-1], weights[-1]

    def _build_half_prediction_segment(self, series: np.ndarray, window: WindowSpec) -> np.ndarray:
        if self.forecast_horizon != 1:
            raise ValueError("half_pred window mode currently requires forecast_horizon=1.")

        total_len = self.window_size + self.forecast_horizon
        segment = np.asarray(series[window.start : window.start + total_len], dtype=float)
        if segment.shape[0] != total_len:
            raise ValueError(
                f"Expected a local segment of length {total_len}, got {segment.shape[0]}."
            )

        observed_len = max(2, self.window_size // 2)
        observed = segment[:observed_len]
        if observed.shape[0] < 2:
            return segment

        weights, bias = self._fit_local_linear_predictor(observed)
        future_steps = total_len - observed_len
        generated = [observed]
        current = observed[-1].astype(float, copy=True)
        for _ in range(future_steps):
            nxt = current @ weights + bias
            generated.append(nxt[None, :])
            current = nxt

        hybrid = np.vstack(generated)
        return hybrid

    def _window_state_mean_features(self, states: np.ndarray, windows: list[WindowSpec]) -> np.ndarray:
        return np.vstack([np.mean(states[window.start : window.stop], axis=0) for window in windows])

    def _window_state_last_features(self, states: np.ndarray, windows: list[WindowSpec]) -> np.ndarray:
        return np.vstack([states[window.stop - 1] for window in windows])

    def _window_raw_features(self, inputs: np.ndarray, windows: list[WindowSpec]) -> np.ndarray:
        return np.vstack([inputs[window.start : window.stop].reshape(-1) for window in windows])

    def _build_reservoir(self, input_dim: int) -> Reservoir:
        h = self.reservoir_hparams
        return Reservoir(
            units=h.units,
            sr=h.sr,
            lr=h.lr,
            input_scaling=h.input_scaling,
            input_connectivity=h.input_connectivity,
            rc_connectivity=h.rc_connectivity,
            input_dim=input_dim,
            seed=h.seed,
        )

    def _prepare_supervised_data(self, series: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        series = np.asarray(series, dtype=float)
        if series.ndim == 1:
            series = series[:, None]
        if series.ndim != 2:
            raise ValueError("series must be a 1D or 2D array.")
        if series.shape[0] <= self.forecast_horizon:
            raise ValueError("series is too short for the forecast horizon.")

        inputs = series[:-self.forecast_horizon]
        targets = series[self.forecast_horizon :]
        return inputs, targets

    def _fit_window_readout(self, states: np.ndarray, targets: np.ndarray) -> np.ndarray:
        output_dim = targets.shape[1]
        readout = Ridge(ridge=self.readout_hparams.ridge, output_dim=output_dim)
        readout.fit(states, targets, warmup=self.readout_hparams.warmup)

        parts = [vectorize_matrix(readout.Wout)]
        if self.include_bias:
            parts.append(vectorize_matrix(readout.bias))
        return np.concatenate(parts, axis=0)

    def transform(self, series: np.ndarray, window_mode: str = "real") -> ExtractionResult:
        inputs, targets = self._prepare_supervised_data(series)

        reservoir = self._build_reservoir(input_dim=inputs.shape[1])
        states = reservoir.run(inputs)

        windows = make_windows(
            n_samples=states.shape[0],
            window_size=self.window_size,
            stride=self.stride,
        )

        readout_vectors = []
        readout_end_indices = []
        state_mean_features = []
        state_last_features = []
        raw_window_features = []
        for window in windows:
            if window_mode == "real":
                local_inputs = inputs[window.start : window.stop]
                local_targets = targets[window.start : window.stop]
                local_states = states[window.start : window.stop]
            elif window_mode == "half_pred":
                hybrid_segment = self._build_half_prediction_segment(np.asarray(series, dtype=float), window)
                local_inputs = hybrid_segment[:-self.forecast_horizon]
                local_targets = hybrid_segment[self.forecast_horizon :]
                local_reservoir = self._build_reservoir(input_dim=local_inputs.shape[1])
                local_states = local_reservoir.run(local_inputs)
            else:
                raise ValueError(f"Unknown window_mode: {window_mode}")

            readout_vectors.append(self._fit_window_readout(local_states, local_targets))
            center_index = window.start + (window.stop - window.start) // 2
            readout_end_indices.append(center_index + self.forecast_horizon)
            state_mean_features.append(np.mean(local_states, axis=0))
            state_last_features.append(local_states[-1])
            raw_window_features.append(local_inputs.reshape(-1))

        readout_matrix = np.vstack(readout_vectors)
        delta_features = np.diff(readout_matrix, axis=0)
        delta_features = _signed_sqrt(delta_features)
        delta_features = _temporal_smooth_matrix(delta_features, kernel_size=3)
        delta_end_indices = np.asarray(readout_end_indices[1:], dtype=int)
        state_mean_features = np.vstack(state_mean_features)[1:]
        state_last_features = np.vstack(state_last_features)[1:]
        raw_window_features = np.vstack(raw_window_features)[1:]

        return ExtractionResult(
            windows=windows,
            states=states,
            targets=targets,
            readout_vectors=readout_matrix,
            delta_features=delta_features,
            state_mean_features=state_mean_features,
            state_last_features=state_last_features,
            raw_window_features=raw_window_features,
            readout_end_indices=np.asarray(readout_end_indices, dtype=int),
            delta_end_indices=delta_end_indices,
        )
