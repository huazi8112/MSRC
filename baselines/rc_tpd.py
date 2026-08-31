"""Standalone RC-TPD baseline used by the paper comparisons."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from core.batch_experiment import BatchRCTPDConfig, _classification_labels, _event_steps
from core.data_schema import TimeSeriesBatch
from core.pipeline import PipelineConfig, build_classifier, extract_sequence_features


@dataclass
class RCTPDBundle:
    config: BatchRCTPDConfig
    classifier: RandomForestClassifier
    feature_family: str = "delta_wout"


def fit(
    train_batch: TimeSeriesBatch,
    pipeline: PipelineConfig,
    *,
    feature_family: str = "delta_wout",
    event_source: str = "response_steps",
) -> RCTPDBundle:
    """Fit the original adjacent-readout-weight RC-TPD classifier."""
    config = BatchRCTPDConfig(
        pipeline=pipeline,
        event_source=event_source,
        test_stride=1,
    )
    feature_parts: list[np.ndarray] = []
    label_parts: list[np.ndarray] = []
    for sample in train_batch.samples:
        sequence = extract_sequence_features(sample, pipeline, feature_family)
        labels = _classification_labels(sample, sequence.indices, config)
        valid = labels >= 0
        feature_parts.append(sequence.features[valid])
        label_parts.append(labels[valid])
    classifier = build_classifier(pipeline)
    classifier.fit(np.vstack(feature_parts), np.concatenate(label_parts))
    return RCTPDBundle(config=config, classifier=classifier, feature_family=feature_family)


def score(bundle: RCTPDBundle, batch: TimeSeriesBatch) -> list[dict[str, np.ndarray]]:
    """Return window indices, labels, probabilities, and event locations."""
    rows: list[dict[str, np.ndarray]] = []
    for series_id, sample in enumerate(batch.samples):
        sequence = extract_sequence_features(
            sample,
            bundle.config.pipeline,
            bundle.feature_family,
        )
        labels = _classification_labels(sample, sequence.indices, bundle.config)
        probabilities = bundle.classifier.predict_proba(sequence.features)[:, 1]
        rows.append(
            {
                "series_id": np.asarray(series_id),
                "indices": sequence.indices.astype(np.int64),
                "labels": labels.astype(np.int64),
                "scores": probabilities.astype(np.float64),
                "event_steps": np.asarray(
                    _event_steps(sample, bundle.config.event_source),
                    dtype=np.int64,
                ),
            }
        )
    return rows
