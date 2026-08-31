from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WindowSpec:
    start: int
    stop: int

    @property
    def end_index(self) -> int:
        return self.stop - 1


def make_windows(n_samples: int, window_size: int, stride: int) -> list[WindowSpec]:
    if window_size <= 0:
        raise ValueError("window_size must be positive.")
    if stride <= 0:
        raise ValueError("stride must be positive.")
    if n_samples < window_size:
        raise ValueError(f"Need at least {window_size} samples, got {n_samples}.")

    windows: list[WindowSpec] = []
    for start in range(0, n_samples - window_size + 1, stride):
        windows.append(WindowSpec(start=start, stop=start + window_size))
    return windows


def vectorize_matrix(matrix: np.ndarray) -> np.ndarray:
    return np.asarray(matrix, dtype=float).reshape(-1)

