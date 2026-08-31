from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class TippingAnnotation:
    forcing_steps: tuple[int, ...] = ()
    response_steps: tuple[int, ...] = ()
    binary_labels: np.ndarray | None = None
    response_labels: np.ndarray | None = None


@dataclass(frozen=True)
class TimeSeriesSample:
    values: np.ndarray
    time: np.ndarray
    dt: float
    annotations: TippingAnnotation = field(default_factory=TippingAnnotation)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        values = np.asarray(self.values, dtype=float)
        time = np.asarray(self.time, dtype=float)

        if values.ndim != 2:
            raise ValueError("values must have shape (T, C).")
        if time.ndim != 1:
            raise ValueError("time must have shape (T,).")
        if values.shape[0] != time.shape[0]:
            raise ValueError("values and time must have the same length.")

        if self.annotations.binary_labels is not None:
            labels = np.asarray(self.annotations.binary_labels)
            if labels.shape != (values.shape[0],):
                raise ValueError("binary_labels must have shape (T,).")

        if self.annotations.response_labels is not None:
            labels = np.asarray(self.annotations.response_labels)
            if labels.shape != (values.shape[0],):
                raise ValueError("response_labels must have shape (T,).")

        object.__setattr__(self, "values", values)
        object.__setattr__(self, "time", time)

    @property
    def n_steps(self) -> int:
        return int(self.values.shape[0])

    @property
    def n_channels(self) -> int:
        return int(self.values.shape[1])


@dataclass(frozen=True)
class TimeSeriesBatch:
    samples: tuple[TimeSeriesSample, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.samples) == 0:
            raise ValueError("samples cannot be empty.")

    @property
    def n_samples(self) -> int:
        return len(self.samples)

    @property
    def lengths(self) -> tuple[int, ...]:
        return tuple(sample.n_steps for sample in self.samples)

    @property
    def n_channels(self) -> int:
        return self.samples[0].n_channels


def stack_equal_length(batch: TimeSeriesBatch) -> np.ndarray:
    lengths = batch.lengths
    if len(set(lengths)) != 1:
        raise ValueError("All samples must have the same length to stack.")
    return np.stack([sample.values for sample in batch.samples], axis=0)


def flatten_spatial_channels(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.ndim < 2:
        raise ValueError("values must have at least 2 dimensions.")
    time_dim = values.shape[0]
    return values.reshape(time_dim, -1)
