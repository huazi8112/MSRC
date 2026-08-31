from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PiecewiseLogisticSample:
    series: np.ndarray
    tipping_step: int
    r_before: float
    r_after: float
    x0: float

    @property
    def intensity(self) -> float:
        return float(abs(self.r_after - self.r_before))


def generate_piecewise_logistic(
    n_steps: int,
    tipping_step: int,
    r_before: float,
    r_after: float,
    x0: float,
    noise_std: float = 0.0,
    rng: np.random.Generator | None = None,
) -> PiecewiseLogisticSample:
    if not 0 < x0 < 1:
        raise ValueError("x0 must be in (0, 1).")
    if not 1 <= tipping_step < n_steps:
        raise ValueError("tipping_step must be in [1, n_steps).")

    if rng is None:
        rng = np.random.default_rng()

    x = np.zeros((n_steps, 1), dtype=float)
    x[0, 0] = x0

    for t in range(1, n_steps):
        r = r_before if t < tipping_step else r_after
        prev = x[t - 1, 0]
        nxt = r * prev * (1.0 - prev)
        if noise_std > 0:
            nxt += rng.normal(scale=noise_std)
        x[t, 0] = np.clip(nxt, 1e-6, 1.0 - 1e-6)

    return PiecewiseLogisticSample(
        series=x,
        tipping_step=tipping_step,
        r_before=r_before,
        r_after=r_after,
        x0=x0,
    )


def generate_piecewise_logistic_dataset(
    n_series: int,
    n_steps: int,
    tipping_range: tuple[int, int],
    r_before: float,
    r_after: float,
    noise_std: float,
    seed: int,
) -> list[PiecewiseLogisticSample]:
    rng = np.random.default_rng(seed)
    low, high = tipping_range
    if low >= high:
        raise ValueError("tipping_range must be increasing.")

    samples: list[PiecewiseLogisticSample] = []
    for _ in range(n_series):
        tipping_step = int(rng.integers(low, high))
        x0 = float(rng.uniform(0.2, 0.8))
        samples.append(
            generate_piecewise_logistic(
                n_steps=n_steps,
                tipping_step=tipping_step,
                r_before=r_before,
                r_after=r_after,
                x0=x0,
                noise_std=noise_std,
                rng=rng,
            )
        )
    return samples
