"""Slow-only-pre: prediction-augmented RC-TPD on the EMA slow component."""

from __future__ import annotations

from dataclasses import dataclass

from core.data_schema import TimeSeriesBatch
from core.multiscale import AlphaSearchConfig, search_ema_alpha, transform_batch_to_slow
from core.pipeline import PipelineConfig

from .raw_pre import RawPreBundle, fit as fit_raw_pre, score as score_raw_pre


@dataclass
class SlowOnlyPreBundle:
    alpha: float
    model: RawPreBundle


def fit(
    train_batch: TimeSeriesBatch,
    pipeline: PipelineConfig,
    *,
    prediction_fraction: float = 0.20,
    alpha_config: AlphaSearchConfig | None = None,
) -> SlowOnlyPreBundle:
    search = search_ema_alpha(train_batch, alpha_config or AlphaSearchConfig())
    slow_train = transform_batch_to_slow(train_batch, alpha=search.best_alpha)
    model = fit_raw_pre(
        slow_train,
        pipeline,
        prediction_fraction=prediction_fraction,
    )
    return SlowOnlyPreBundle(alpha=float(search.best_alpha), model=model)


def score(bundle: SlowOnlyPreBundle, batch: TimeSeriesBatch):
    return score_raw_pre(
        bundle.model,
        transform_batch_to_slow(batch, alpha=bundle.alpha),
    )
