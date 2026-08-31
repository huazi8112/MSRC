"""Raw-pre: prediction-augmented RC-TPD on the original sequence."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.batch_experiment import BatchRCTPDConfig
from core.data_schema import TimeSeriesBatch
from core.pipeline import PipelineConfig
from core.prediction_augmented_rctpd import (
    PredictionAugmentedRCTPDConfig,
    _fit_prediction_augmented_branch,
    _score_prediction_augmented_sample,
)


@dataclass
class RawPreBundle:
    config: PredictionAugmentedRCTPDConfig
    predictor: object
    extractor: object
    classifier: object


def fit(
    train_batch: TimeSeriesBatch,
    pipeline: PipelineConfig,
    *,
    prediction_fraction: float = 0.20,
) -> RawPreBundle:
    config = PredictionAugmentedRCTPDConfig(
        batch=BatchRCTPDConfig(
            pipeline=pipeline,
            event_source="response_steps",
            test_stride=1,
        ),
        prediction_fraction=prediction_fraction,
    )
    predictor, extractor, classifier, *_ = _fit_prediction_augmented_branch(
        train_batch,
        config,
    )
    return RawPreBundle(config, predictor, extractor, classifier)


def score(bundle: RawPreBundle, batch: TimeSeriesBatch) -> list[dict[str, np.ndarray]]:
    rows: list[dict[str, np.ndarray]] = []
    for series_id, sample in enumerate(batch.samples):
        sequence, labels, probabilities = _score_prediction_augmented_sample(
            sample,
            bundle.predictor,
            bundle.extractor,
            bundle.classifier,
            bundle.config,
        )
        rows.append(
            {
                "series_id": np.asarray(series_id),
                "indices": sequence.indices.astype(np.int64),
                "labels": labels.astype(np.int64),
                "scores": probabilities.astype(np.float64),
                "event_steps": np.asarray(
                    sample.annotations.response_steps,
                    dtype=np.int64,
                ),
            }
        )
    return rows
