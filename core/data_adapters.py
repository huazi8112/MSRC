from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data_schema import TimeSeriesBatch, TimeSeriesSample, TippingAnnotation, flatten_spatial_channels
from .synthetic import PiecewiseLogisticSample


@dataclass(frozen=True)
class LorenzStyleGeneratedData:
    values: np.ndarray
    dt: float
    forcing_steps: tuple[int, ...] = ()
    response_steps: tuple[int, ...] = ()
    binary_labels: np.ndarray | None = None
    response_labels: np.ndarray | None = None
    metadata: dict | None = None


def batch_from_lorenz_style(
    values: np.ndarray,
    dt: float,
    forcing_steps: list[int] | tuple[int, ...] = (),
    response_steps: list[int] | tuple[int, ...] = (),
    binary_labels: np.ndarray | None = None,
    response_labels: np.ndarray | None = None,
    metadata: dict | None = None,
) -> TimeSeriesBatch:
    values = np.asarray(values, dtype=float)

    if values.ndim == 2:
        samples_array = values[None, ...]
    elif values.ndim == 3:
        samples_array = values
    elif values.ndim == 4:
        flattened = [flatten_spatial_channels(sample) for sample in values]
        samples_array = np.stack(flattened, axis=0)
    else:
        raise ValueError("values must have shape (T, C), (N, T, C), or (N, T, ..., ...).")

    n_samples, n_steps, _ = samples_array.shape
    time = np.arange(n_steps, dtype=float) * float(dt)
    samples = []
    for i in range(n_samples):
        annotations = TippingAnnotation(
            forcing_steps=tuple(int(x) for x in forcing_steps),
            response_steps=tuple(int(x) for x in response_steps),
            binary_labels=None if binary_labels is None else np.asarray(binary_labels, dtype=int).copy(),
            response_labels=None if response_labels is None else np.asarray(response_labels, dtype=int).copy(),
        )
        samples.append(
            TimeSeriesSample(
                values=samples_array[i],
                time=time,
                dt=float(dt),
                annotations=annotations,
                metadata={} if metadata is None else dict(metadata),
            )
        )

    return TimeSeriesBatch(samples=tuple(samples), metadata={} if metadata is None else dict(metadata))


def batch_from_piecewise_samples(
    samples: list[PiecewiseLogisticSample],
    dt: float = 1.0,
    event_source: str = "response_steps",
) -> TimeSeriesBatch:
    schema_samples = []
    for sample in samples:
        time = np.arange(sample.series.shape[0], dtype=float) * float(dt)
        if event_source == "response_steps":
            annotations = TippingAnnotation(response_steps=(int(sample.tipping_step),))
        elif event_source == "forcing_steps":
            annotations = TippingAnnotation(forcing_steps=(int(sample.tipping_step),))
        else:
            raise ValueError(f"Unknown event source: {event_source}")

        schema_samples.append(
            TimeSeriesSample(
                values=np.asarray(sample.series, dtype=float),
                time=time,
                dt=float(dt),
                annotations=annotations,
                metadata={
                    "r_before": sample.r_before,
                    "r_after": sample.r_after,
                    "intensity": sample.intensity,
                },
            )
        )

    return TimeSeriesBatch(samples=tuple(schema_samples), metadata={"source": "piecewise_logistic"})


def batch_from_multichannel_piecewise_samples(
    samples: list[PiecewiseLogisticSample],
    transforms: list | tuple,
    dt: float = 1.0,
    event_source: str = "response_steps",
) -> TimeSeriesBatch:
    schema_samples = []
    for sample in samples:
        base = np.asarray(sample.series, dtype=float)
        channels = [np.asarray(fn(base), dtype=float) for fn in transforms]
        values = np.concatenate(channels, axis=1)
        time = np.arange(values.shape[0], dtype=float) * float(dt)

        if event_source == "response_steps":
            annotations = TippingAnnotation(response_steps=(int(sample.tipping_step),))
        elif event_source == "forcing_steps":
            annotations = TippingAnnotation(forcing_steps=(int(sample.tipping_step),))
        else:
            raise ValueError(f"Unknown event source: {event_source}")

        schema_samples.append(
            TimeSeriesSample(
                values=values,
                time=time,
                dt=float(dt),
                annotations=annotations,
                metadata={
                    "r_before": sample.r_before,
                    "r_after": sample.r_after,
                    "intensity": sample.intensity,
                    "n_channels": values.shape[1],
                },
            )
        )

    return TimeSeriesBatch(samples=tuple(schema_samples), metadata={"source": "multichannel_piecewise"})
