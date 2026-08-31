from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


PREDICTION_WARNING_METHODS = frozenset({"raw-pre", "slow-only-pre", "slow-fast"})
NON_PREDICTION_WARNING_METHODS = frozenset({"raw", "slow-only", "slow-fast-no-pre", "rnn", "lstm", "ewsnet", "pelt"})


@dataclass(frozen=True)
class WindowTiming:
    window_start: float
    observed_end: float
    predicted_start: float
    predicted_end: float
    window_end: float
    available_t: float


@dataclass(frozen=True)
class WarningOutcome:
    lead_steps: float
    detection_delay_steps: float
    valid_warning: float
    false_alarm: float
    late_alarm: float
    no_alarm: float


def observed_length(window_size: int, prediction_fraction: float) -> int:
    observed_len = max(2, int(round(float(window_size) * (1.0 - float(prediction_fraction)))))
    return min(observed_len, int(window_size) - 1)


def timing_from_score_index(
    score_index: float,
    *,
    window_size: int,
    forecast_horizon: int,
    prediction_fraction: float,
    prediction_based: bool,
) -> WindowTiming:
    obs_len = observed_length(window_size, prediction_fraction)
    if prediction_based:
        center_offset = float(window_size // 2 + forecast_horizon)
        start = float(score_index) - center_offset
        observed_end = start + float(obs_len - 1)
        available_t = observed_end
    else:
        window_end = float(score_index)
        start = window_end - float(window_size + forecast_horizon - 1)
        observed_end = start + float(window_size - 1)
        available_t = window_end
    predicted_start = observed_end + 1.0
    predicted_end = start + float(window_size + forecast_horizon - 1)
    window_end = predicted_end if prediction_based else float(score_index)
    return WindowTiming(
        window_start=start,
        observed_end=observed_end,
        predicted_start=predicted_start,
        predicted_end=predicted_end,
        window_end=window_end,
        available_t=available_t,
    )


def classify_warning(
    true_event_t: float,
    warning_available_t: float,
    *,
    useful_horizon: float,
) -> WarningOutcome:
    if not np.isfinite(true_event_t) or not np.isfinite(warning_available_t):
        return WarningOutcome(
            lead_steps=math.nan,
            detection_delay_steps=math.nan,
            valid_warning=0.0,
            false_alarm=0.0,
            late_alarm=0.0,
            no_alarm=1.0,
        )

    lead = float(true_event_t) - float(warning_available_t)
    delay = max(0.0, -lead)
    return WarningOutcome(
        lead_steps=lead,
        detection_delay_steps=delay,
        valid_warning=float(0.0 < lead <= float(useful_horizon)),
        false_alarm=float(lead > float(useful_horizon)),
        late_alarm=float(lead <= 0.0),
        no_alarm=0.0,
    )


def is_prediction_warning_method(method: str) -> bool:
    key = str(method).strip().lower()
    if key in PREDICTION_WARNING_METHODS:
        return True
    if key in NON_PREDICTION_WARNING_METHODS:
        return False
    raise ValueError(f"Unknown warning method timing: {method}")
