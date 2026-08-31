from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .data_schema import TimeSeriesBatch, TimeSeriesSample, TippingAnnotation


@dataclass(frozen=True)
class TransferSyntheticSample:
    values: np.ndarray
    event_step: int
    forcing_step: int
    metadata: dict[str, Any]


def _first_sustained_crossing(
    signal: np.ndarray,
    threshold: float,
    *,
    start_step: int,
    min_run: int = 10,
) -> int | None:
    x = np.asarray(signal, dtype=float).reshape(-1)
    run = 0
    for idx in range(max(int(start_step), 0), x.shape[0]):
        if x[idx] >= float(threshold):
            run += 1
            if run >= int(min_run):
                return int(idx - min_run + 1)
        else:
            run = 0
    return None


def _build_time_series_batch(
    samples: list[TransferSyntheticSample],
    *,
    dt: float,
    dataset_name: str,
) -> TimeSeriesBatch:
    schema_samples: list[TimeSeriesSample] = []
    for sample in samples:
        time = np.arange(sample.values.shape[0], dtype=float) * float(dt)
        metadata = dict(sample.metadata)
        metadata["dataset_name"] = dataset_name
        metadata["forcing_step"] = int(sample.forcing_step)
        metadata["event_step"] = int(sample.event_step)
        metadata["n_channels"] = int(sample.values.shape[1])
        schema_samples.append(
            TimeSeriesSample(
                values=np.asarray(sample.values, dtype=float),
                time=time,
                dt=float(dt),
                annotations=TippingAnnotation(
                    forcing_steps=(int(sample.forcing_step),),
                    response_steps=(int(sample.event_step),),
                ),
                metadata=metadata,
            )
        )
    return TimeSeriesBatch(samples=tuple(schema_samples), metadata={"source": dataset_name})


def _generate_tilted_bistable_sample(
    *,
    n_steps: int,
    forcing_step: int,
    dt: float,
    rng: np.random.Generator,
    h_before: float,
    h_after: float,
    x0_center: float = -0.95,
    x0_jitter: float = 0.08,
) -> TransferSyntheticSample:
    x = np.zeros((n_steps,), dtype=float)
    x[0] = float(x0_center + rng.normal(scale=x0_jitter))
    for t in range(1, n_steps):
        h = float(h_before if t < forcing_step else h_after)
        drift = x[t - 1] - x[t - 1] ** 3 + h
        x[t] = float(np.clip(x[t - 1] + dt * drift, -1.8, 1.8))

    event_step = _first_sustained_crossing(x, threshold=0.15, start_step=forcing_step + 1, min_run=10)
    if event_step is None:
        raise RuntimeError("tilted_bistable did not produce a sustained transition.")

    dx = np.gradient(x, edge_order=1)
    values = np.stack([x, dx, x * x], axis=1)
    return TransferSyntheticSample(
        values=values,
        event_step=int(event_step),
        forcing_step=int(forcing_step),
        metadata={
            "system_name": "tilted_bistable",
            "h_before": float(h_before),
            "h_after": float(h_after),
        },
    )


def generate_tilted_bistable_dataset(
    *,
    n_series: int,
    n_steps: int,
    forcing_range: tuple[int, int],
    seed: int,
    dt: float = 0.08,
    h_before: float = -0.22,
    h_after: float = 0.45,
    max_attempts_per_series: int = 12,
) -> TimeSeriesBatch:
    rng = np.random.default_rng(seed)
    low, high = forcing_range
    samples: list[TransferSyntheticSample] = []
    for _ in range(int(n_series)):
        built: TransferSyntheticSample | None = None
        for _attempt in range(int(max_attempts_per_series)):
            forcing_step = int(rng.integers(low, high))
            try:
                built = _generate_tilted_bistable_sample(
                    n_steps=n_steps,
                    forcing_step=forcing_step,
                    dt=dt,
                    rng=rng,
                    h_before=h_before,
                    h_after=h_after,
                )
                break
            except RuntimeError:
                continue
        if built is None:
            raise RuntimeError("Failed to generate tilted_bistable sample with a clear event.")
        samples.append(built)
    return _build_time_series_batch(samples, dt=dt, dataset_name="tilted_bistable")


def _generate_bistable_2d_nongrad_light_sample(
    *,
    n_steps: int,
    forcing_step: int,
    dt: float,
    rng: np.random.Generator,
    h_before: float,
    h_after: float,
    rotation_strength: float = 0.35,
    y_decay: float = 1.2,
) -> TransferSyntheticSample:
    state = np.zeros((n_steps, 2), dtype=float)
    state[0, 0] = float(-0.95 + rng.normal(scale=0.06))
    state[0, 1] = float(-0.20 + rng.normal(scale=0.06))
    for t in range(1, n_steps):
        x_prev = float(state[t - 1, 0])
        y_prev = float(state[t - 1, 1])
        h = float(h_before if t < forcing_step else h_after)
        dx = x_prev - x_prev**3 - rotation_strength * y_prev + h
        dy = -y_decay * y_prev + rotation_strength * x_prev
        state[t, 0] = float(np.clip(x_prev + dt * dx, -1.8, 1.8))
        state[t, 1] = float(np.clip(y_prev + dt * dy, -1.8, 1.8))

    event_step = _first_sustained_crossing(
        state[:, 0],
        threshold=0.12,
        start_step=forcing_step + 1,
        min_run=10,
    )
    if event_step is None:
        raise RuntimeError("bistable_2d_nongrad_light did not produce a sustained transition.")

    radius_sq = np.sum(state * state, axis=1)
    values = np.column_stack([state[:, 0], state[:, 1], radius_sq])
    return TransferSyntheticSample(
        values=values,
        event_step=int(event_step),
        forcing_step=int(forcing_step),
        metadata={
            "system_name": "bistable_2d_nongrad_light",
            "h_before": float(h_before),
            "h_after": float(h_after),
            "rotation_strength": float(rotation_strength),
            "y_decay": float(y_decay),
        },
    )


def generate_bistable_2d_nongrad_light_dataset(
    *,
    n_series: int,
    n_steps: int,
    forcing_range: tuple[int, int],
    seed: int,
    dt: float = 0.08,
    h_before: float = -0.18,
    h_after: float = 0.35,
    max_attempts_per_series: int = 12,
) -> TimeSeriesBatch:
    rng = np.random.default_rng(seed)
    low, high = forcing_range
    samples: list[TransferSyntheticSample] = []
    for _ in range(int(n_series)):
        built: TransferSyntheticSample | None = None
        for _attempt in range(int(max_attempts_per_series)):
            forcing_step = int(rng.integers(low, high))
            try:
                built = _generate_bistable_2d_nongrad_light_sample(
                    n_steps=n_steps,
                    forcing_step=forcing_step,
                    dt=dt,
                    rng=rng,
                    h_before=h_before,
                    h_after=h_after,
                )
                break
            except RuntimeError:
                continue
        if built is None:
            raise RuntimeError("Failed to generate bistable_2d_nongrad_light sample with a clear event.")
        samples.append(built)
    return _build_time_series_batch(samples, dt=dt, dataset_name="bistable_2d_nongrad_light")
