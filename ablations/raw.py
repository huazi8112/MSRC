"""Raw: RC-TPD on the original sequence without prediction or decomposition."""

from __future__ import annotations

from baselines.rc_tpd import RCTPDBundle, fit as fit_rc_tpd, score
from core.data_schema import TimeSeriesBatch
from core.pipeline import PipelineConfig


def fit(train_batch: TimeSeriesBatch, pipeline: PipelineConfig) -> RCTPDBundle:
    return fit_rc_tpd(train_batch, pipeline, feature_family="delta_wout")


__all__ = ["fit", "score", "RCTPDBundle"]
