from __future__ import annotations

from dataclasses import replace

import numpy as np

from .data_schema import TimeSeriesBatch, TimeSeriesSample


def add_white_noise(values: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return values + sigma * rng.normal(size=values.shape)


def add_colored_noise(values: np.ndarray, sigma: float, tau: float, rng: np.random.Generator) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    t, c = values.shape
    if t == 0:
        return values.copy()

    a = float(np.exp(-1.0 / max(tau, 1e-6)))
    b = float(sigma * np.sqrt(max(1.0 - a * a, 0.0)))

    eta = np.zeros((t, c), dtype=float)
    eta[0] = sigma * rng.normal(size=(c,))
    for i in range(1, t):
        eta[i] = a * eta[i - 1] + b * rng.normal(size=(c,))
    return values + eta


def add_noise_to_batch(
    batch: TimeSeriesBatch,
    noise_type: str,
    sigma: float,
    seed: int,
    tau: float = 12.0,
) -> TimeSeriesBatch:
    noise_type = str(noise_type).strip().lower()
    rng = np.random.default_rng(seed)

    new_samples = []
    for idx, sample in enumerate(batch.samples):
        local_rng = np.random.default_rng(rng.integers(0, 2**32 - 1) + idx)
        if noise_type == "white":
            noisy_values = add_white_noise(sample.values, sigma=sigma, rng=local_rng)
        elif noise_type == "colored":
            noisy_values = add_colored_noise(sample.values, sigma=sigma, tau=tau, rng=local_rng)
        else:
            raise ValueError(f"Unknown noise_type: {noise_type}")

        metadata = dict(sample.metadata)
        metadata["noise_type"] = noise_type
        metadata["noise_sigma"] = float(sigma)
        metadata["noise_tau"] = float(tau)

        new_samples.append(
            replace(
                sample,
                values=noisy_values,
                metadata=metadata,
            )
        )

    batch_meta = dict(batch.metadata)
    batch_meta["noise_type"] = noise_type
    batch_meta["noise_sigma"] = float(sigma)
    batch_meta["noise_tau"] = float(tau)
    return TimeSeriesBatch(samples=tuple(new_samples), metadata=batch_meta)
