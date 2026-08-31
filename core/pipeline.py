from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.base import RegressorMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge as SklearnRidge

from .features import (
    ExtractionResult,
    RCTPDFeatureExtractor,
    ReadoutHyperparameters,
    ReservoirHyperparameters,
)
from .data_schema import TimeSeriesSample
from .synthetic import PiecewiseLogisticSample


FeatureFamily = Literal[
    "delta_wout",
    "delta_wout_half_pred",
    "delta_plus_state_mean",
    "state_mean",
    "state_last",
    "raw_window",
]


@dataclass(frozen=True)
class SequenceFeatures:
    indices: np.ndarray
    features: np.ndarray


@dataclass(frozen=True)
class PipelineConfig:
    reservoir_units: int
    spectral_radius: float
    leak_rate: float
    ridge: float
    warmup: int
    seed: int
    window_size: int
    stride: int
    forecast_horizon: int
    n_estimators: int
    random_state: int


def build_extractor(config: PipelineConfig) -> RCTPDFeatureExtractor:
    return RCTPDFeatureExtractor(
        reservoir=ReservoirHyperparameters(
            units=config.reservoir_units,
            sr=config.spectral_radius,
            lr=config.leak_rate,
            seed=config.seed,
        ),
        readout=ReadoutHyperparameters(
            ridge=config.ridge,
            warmup=config.warmup,
        ),
        window_size=config.window_size,
        stride=config.stride,
        forecast_horizon=config.forecast_horizon,
        include_bias=True,
    )


def select_feature_family(result: ExtractionResult, family: FeatureFamily) -> SequenceFeatures:
    if family == "delta_wout":
        return SequenceFeatures(indices=result.delta_end_indices, features=result.delta_features)
    if family == "delta_plus_state_mean":
        features = np.concatenate([result.delta_features, result.state_mean_features], axis=1)
        return SequenceFeatures(indices=result.delta_end_indices, features=features)
    if family == "state_mean":
        return SequenceFeatures(indices=result.delta_end_indices, features=result.state_mean_features)
    if family == "state_last":
        return SequenceFeatures(indices=result.delta_end_indices, features=result.state_last_features)
    if family == "raw_window":
        return SequenceFeatures(indices=result.delta_end_indices, features=result.raw_window_features)
    raise ValueError(f"Unknown feature family: {family}")


def extract_sequence_features(
    sample: PiecewiseLogisticSample | TimeSeriesSample,
    config: PipelineConfig,
    family: FeatureFamily,
) -> SequenceFeatures:
    extractor = build_extractor(config)
    if family == "delta_wout_half_pred":
        result = extractor.transform(_values_from_sample(sample), window_mode="half_pred")
        return select_feature_family(result, "delta_wout")
    result = extractor.transform(_values_from_sample(sample), window_mode="real")
    return select_feature_family(result, family)


def _values_from_sample(sample: PiecewiseLogisticSample | TimeSeriesSample) -> np.ndarray:
    if isinstance(sample, TimeSeriesSample):
        return sample.values
    return sample.series


def build_classifier(config: PipelineConfig) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=config.n_estimators,
        random_state=config.random_state,
    )


def build_regressor(config: PipelineConfig) -> RegressorMixin:
    return SklearnRidge(alpha=config.ridge)
