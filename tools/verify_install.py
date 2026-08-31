from __future__ import annotations

import importlib

import numpy as np

from core.data_schema import TimeSeriesBatch, TimeSeriesSample, TippingAnnotation
from core.features import RCTPDFeatureExtractor, ReadoutHyperparameters, ReservoirHyperparameters
from core.multiscale import ema_lowpass, transform_batch_to_slow


def main() -> None:
    for package in ("numpy", "pandas", "scipy", "sklearn", "reservoirpy", "torch"):
        importlib.import_module(package)

    values = np.linspace(0.0, 1.0, 64, dtype=float)[:, None]
    slow = ema_lowpass(values, alpha=0.1)
    fast = values - slow
    if slow.shape != values.shape or fast.shape != values.shape:
        raise RuntimeError("EMA decomposition returned an unexpected shape.")
    if not np.allclose(slow + fast, values):
        raise RuntimeError("EMA slow/fast components do not reconstruct the input.")

    sample = TimeSeriesSample(
        values=values,
        time=np.arange(values.shape[0], dtype=float),
        dt=1.0,
        annotations=TippingAnnotation(response_steps=(48,)),
        metadata={"sample_id": "smoke"},
    )
    transformed = transform_batch_to_slow(TimeSeriesBatch(samples=(sample,)), alpha=0.1)
    if transformed.samples[0].values.shape != values.shape:
        raise RuntimeError("Batch scale transformation failed.")

    extractor = RCTPDFeatureExtractor(
        reservoir=ReservoirHyperparameters(units=8, seed=7),
        readout=ReadoutHyperparameters(ridge=1e-5, warmup=2),
        window_size=16,
        stride=8,
    )
    features = extractor.transform(values, window_mode="real")
    if features.delta_features.ndim != 2 or features.delta_features.shape[0] == 0:
        raise RuntimeError("Reservoir feature extraction failed.")

    print("MSRC installation check passed.")


if __name__ == "__main__":
    main()
