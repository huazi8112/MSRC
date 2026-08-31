"""Slow-only: RC-TPD on the causal EMA slow component."""

from __future__ import annotations

from dataclasses import dataclass

from baselines.rc_tpd import RCTPDBundle, fit as fit_rc_tpd, score as score_rc_tpd
from core.data_schema import TimeSeriesBatch
from core.multiscale import AlphaSearchConfig, search_ema_alpha, transform_batch_to_slow
from core.pipeline import PipelineConfig


@dataclass
class SlowOnlyBundle:
    alpha: float
    model: RCTPDBundle


def fit(
    train_batch: TimeSeriesBatch,
    pipeline: PipelineConfig,
    *,
    alpha_config: AlphaSearchConfig | None = None,
) -> SlowOnlyBundle:
    search = search_ema_alpha(train_batch, alpha_config or AlphaSearchConfig())
    slow_train = transform_batch_to_slow(train_batch, alpha=search.best_alpha)
    model = fit_rc_tpd(slow_train, pipeline, feature_family="delta_wout")
    return SlowOnlyBundle(alpha=float(search.best_alpha), model=model)


def score(bundle: SlowOnlyBundle, batch: TimeSeriesBatch):
    return score_rc_tpd(
        bundle.model,
        transform_batch_to_slow(batch, alpha=bundle.alpha),
    )
