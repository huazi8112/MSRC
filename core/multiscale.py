from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data_schema import TimeSeriesBatch, TimeSeriesSample, TippingAnnotation


@dataclass(frozen=True)
class AlphaSearchConfig:
    alpha_min: float = 0.03
    alpha_max: float = 0.45
    n_alpha: int = 15
    low_band_fraction: float = 0.15
    max_lag: int = 20
    min_variance_ratio: float = 0.08


@dataclass(frozen=True)
class AlphaCandidate:
    alpha: float
    score: float
    slow_low: float
    slow_high: float
    resid_low: float
    corr: float
    lag: float
    variance_ratio: float


@dataclass(frozen=True)
class AlphaSearchResult:
    best_alpha: float
    candidates: tuple[AlphaCandidate, ...]


def ema_lowpass(values: np.ndarray, alpha: float) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    if x.ndim != 2:
        raise ValueError(f"values must have shape (T, C), got {x.shape}")

    a = float(alpha)
    if not 0.0 < a <= 1.0:
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")

    slow = np.empty_like(x, dtype=float)
    slow[0] = x[0]
    for t in range(1, x.shape[0]):
        slow[t] = (1.0 - a) * slow[t - 1] + a * x[t]
    return slow


def alpha_grid(config: AlphaSearchConfig) -> np.ndarray:
    lo = max(float(config.alpha_min), 1e-4)
    hi = max(float(config.alpha_max), lo * 1.001)
    n = max(int(config.n_alpha), 2)
    return np.exp(np.linspace(np.log(lo), np.log(hi), n))


def _power_band_fractions(values: np.ndarray, low_frac: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(values, dtype=float)
    x = x - np.mean(x, axis=0, keepdims=True)
    spec = np.fft.rfft(x, axis=0)
    power = np.abs(spec) ** 2
    split = max(2, int(round(float(low_frac) * power.shape[0])))
    low = np.sum(power[:split], axis=0)
    high = np.sum(power[split:], axis=0)
    total = low + high + 1e-12
    return low / total, high / total


def _corr_mean_abs(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - np.mean(a, axis=0, keepdims=True)
    b0 = b - np.mean(b, axis=0, keepdims=True)
    num = np.mean(a0 * b0, axis=0)
    den = np.std(a0, axis=0) * np.std(b0, axis=0) + 1e-12
    corr = num / den
    return float(np.mean(np.abs(corr)))


def _lag_proxy(raw: np.ndarray, slow: np.ndarray, max_lag: int) -> float:
    if raw.shape[0] < 4:
        return 0.0

    dr = np.diff(raw, axis=0)
    ds = np.diff(slow, axis=0)
    lags = []
    for dim in range(dr.shape[1]):
        a = dr[:, dim] - np.mean(dr[:, dim])
        b = ds[:, dim] - np.mean(ds[:, dim])
        best_lag = 0
        best_score = -np.inf
        for lag in range(-max_lag, max_lag + 1):
            if lag < 0:
                aa = a[-lag:]
                bb = b[: b.shape[0] + lag]
            elif lag > 0:
                aa = a[: a.shape[0] - lag]
                bb = b[lag:]
            else:
                aa = a
                bb = b
            if aa.shape[0] < 3:
                continue
            score = float(np.mean(aa * bb))
            if score > best_score:
                best_score = score
                best_lag = lag
        lags.append(abs(best_lag))
    return float(np.median(lags)) if lags else 0.0


def _robust_z(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    scale = 1.4826 * mad + 1e-12
    return (x - med) / scale


def search_ema_alpha_from_array(values: np.ndarray, config: AlphaSearchConfig) -> AlphaSearchResult:
    x = np.asarray(values, dtype=float)
    if x.ndim != 2:
        raise ValueError(f"values must have shape (T, C), got {x.shape}")

    rows: list[AlphaCandidate] = []
    for alpha in alpha_grid(config):
        slow = ema_lowpass(x, alpha=float(alpha))
        resid = x - slow
        slow_low, slow_high = _power_band_fractions(slow, config.low_band_fraction)
        resid_low, _ = _power_band_fractions(resid, config.low_band_fraction)
        variance_ratio = float(np.var(slow) / (np.var(x) + 1e-12))
        rows.append(
            AlphaCandidate(
                alpha=float(alpha),
                score=0.0,
                slow_low=float(np.median(slow_low)),
                slow_high=float(np.median(slow_high)),
                resid_low=float(np.median(resid_low)),
                corr=_corr_mean_abs(slow, resid),
                lag=_lag_proxy(x, slow, config.max_lag),
                variance_ratio=variance_ratio,
            )
        )

    slow_high = np.asarray([r.slow_high for r in rows], dtype=float)
    resid_low = np.asarray([r.resid_low for r in rows], dtype=float)
    corr = np.asarray([r.corr for r in rows], dtype=float)
    lag = np.asarray([r.lag for r in rows], dtype=float)
    var_ratio = np.asarray([r.variance_ratio for r in rows], dtype=float)
    slow_low = np.asarray([r.slow_low for r in rows], dtype=float)

    score = (
        1.2 * _robust_z(slow_low)
        - 1.1 * _robust_z(slow_high)
        - 0.9 * _robust_z(resid_low)
        - 0.7 * _robust_z(corr)
        - 0.6 * _robust_z(lag)
    )
    score -= 1.5 * np.maximum(float(config.min_variance_ratio) - var_ratio, 0.0)

    scored_rows = tuple(
        AlphaCandidate(
            alpha=row.alpha,
            score=float(score[idx]),
            slow_low=row.slow_low,
            slow_high=row.slow_high,
            resid_low=row.resid_low,
            corr=row.corr,
            lag=row.lag,
            variance_ratio=row.variance_ratio,
        )
        for idx, row in enumerate(rows)
    )
    best_idx = int(np.argmax(score))
    return AlphaSearchResult(best_alpha=float(scored_rows[best_idx].alpha), candidates=scored_rows)


def search_ema_alpha(batch: TimeSeriesBatch, config: AlphaSearchConfig) -> AlphaSearchResult:
    stitched = np.concatenate([sample.values for sample in batch.samples], axis=0)
    return search_ema_alpha_from_array(stitched, config)


def transform_sample_to_slow(sample: TimeSeriesSample, alpha: float) -> TimeSeriesSample:
    slow = ema_lowpass(sample.values, alpha=alpha)
    metadata = dict(sample.metadata)
    metadata.update(
        {
            "multiscale_input": "slow_only",
            "multiscale_alpha": float(alpha),
        }
    )
    return TimeSeriesSample(
        values=slow,
        time=sample.time.copy(),
        dt=sample.dt,
        annotations=TippingAnnotation(
            forcing_steps=tuple(sample.annotations.forcing_steps),
            response_steps=tuple(sample.annotations.response_steps),
            binary_labels=None if sample.annotations.binary_labels is None else np.asarray(sample.annotations.binary_labels).copy(),
            response_labels=None if sample.annotations.response_labels is None else np.asarray(sample.annotations.response_labels).copy(),
        ),
        metadata=metadata,
    )


def transform_batch_to_slow(batch: TimeSeriesBatch, alpha: float) -> TimeSeriesBatch:
    samples = tuple(transform_sample_to_slow(sample, alpha=alpha) for sample in batch.samples)
    metadata = dict(batch.metadata)
    metadata.update(
        {
            "multiscale_input": "slow_only",
            "multiscale_alpha": float(alpha),
        }
    )
    return TimeSeriesBatch(samples=samples, metadata=metadata)
