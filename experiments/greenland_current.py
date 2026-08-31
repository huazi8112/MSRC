"""Shared, paper-facing utilities for the current high-resolution Greenland path."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
GREENLAND_DATA = ROOT / "data" / "raw" / "real" / "greenland_highres"
DETECTION_DIR = ROOT / "results" / "reported" / "greenland_detection"
DT_YEARS = 5
WINDOW_SAMPLES = 180
EVENT_PRE_YEARS = 1800
EVENT_POST_YEARS = 1180
POSITIVE_RADIUS_YEARS = 320
REAL_EVENT_EXCLUSION_YEARS = 900
NULL_SEED = 20260822
ANALYSIS_EVENTS = (
    "DO-15",
    "DO-13",
    "DO-12",
    "DO-11",
    "DO-10",
    "DO-8",
    "DO-7",
    "DO-2",
    "DO-1",
)
EVENT_ROLES = {
    "DO-15": "train",
    "DO-13": "train",
    "DO-12": "train",
    "DO-11": "train",
    "DO-10": "train",
    "DO-8": "validation",
    "DO-7": "validation",
    "DO-2": "test",
    "DO-1": "test",
}


def load_chronology(path: Path | None = None) -> pd.DataFrame:
    chronology = pd.read_csv(path or DETECTION_DIR / "greenland_event_chronology.csv")
    chronology = chronology.set_index("event").loc[list(ANALYSIS_EVENTS)].reset_index()
    if chronology["event"].tolist() != list(ANALYSIS_EVENTS):
        raise ValueError("Greenland event chronology does not match the frozen nine-event protocol")
    return chronology


def load_risk(path: Path | None = None) -> pd.DataFrame:
    risk = pd.read_csv(path or DETECTION_DIR / "greenland_continuous_risk_scores.csv")
    required = {"score_index", "available_age_b2k", "risk_score"}
    if not required.issubset(risk.columns):
        raise ValueError(f"Risk stream is missing columns: {sorted(required - set(risk.columns))}")
    return risk


def event_indices(chronology: pd.DataFrame) -> np.ndarray:
    return chronology.set_index("event").loc[list(ANALYSIS_EVENTS), "event_index"].to_numpy(dtype=int)


def metrics_for_events(risk: pd.DataFrame, indices: np.ndarray) -> tuple[float, float, float]:
    score_indices = risk["score_index"].to_numpy(dtype=int)
    scores = risk["risk_score"].to_numpy(dtype=float)
    pre = EVENT_PRE_YEARS // DT_YEARS
    post = EVENT_POST_YEARS // DT_YEARS
    positive_radius = POSITIVE_RADIUS_YEARS // DT_YEARS
    y_parts: list[np.ndarray] = []
    score_parts: list[np.ndarray] = []
    errors: list[float] = []
    for event_idx in np.asarray(indices, dtype=int):
        in_segment = (score_indices >= event_idx - pre) & (score_indices <= event_idx + post)
        local_indices = score_indices[in_segment]
        local_scores = scores[in_segment]
        distances = np.abs(local_indices - event_idx)
        labels = np.full(local_indices.size, -1, dtype=int)
        labels[distances <= positive_radius] = 1
        labels[distances > WINDOW_SAMPLES] = 0
        valid = labels >= 0
        y_parts.append(labels[valid])
        score_parts.append(local_scores[valid])
        peak = int(local_indices[int(np.argmax(local_scores))])
        errors.append(abs(peak - event_idx) * DT_YEARS)
    y_true = np.concatenate(y_parts)
    y_score = np.concatenate(score_parts)
    return (
        float(roc_auc_score(y_true, y_score)),
        float(average_precision_score(y_true, y_score)),
        float(np.mean(errors)),
    )


def constrained_pseudo_event_sets(
    chronology: pd.DataFrame,
    n_steps: int,
    *,
    n_null: int = 1000,
    seed: int = NULL_SEED,
) -> np.ndarray:
    actual = event_indices(chronology)
    all_reference = pd.read_csv(GREENLAND_DATA / "published_DO_reference_final.csv")
    all_real = all_reference["event_index"].to_numpy(dtype=int)
    pre = EVENT_PRE_YEARS // DT_YEARS
    post = EVENT_POST_YEARS // DT_YEARS
    lower = max(pre, int(actual.min()))
    upper = min(n_steps - post - 1, int(actual.max()))
    candidates = np.arange(lower, upper + 1, dtype=int)
    exclusion = REAL_EVENT_EXCLUSION_YEARS // DT_YEARS
    candidates = candidates[np.min(np.abs(candidates[:, None] - all_real[None, :]), axis=1) > exclusion]
    rng = np.random.default_rng(seed)
    sets: list[np.ndarray] = []
    seen: set[tuple[int, ...]] = set()
    attempts = 0
    while len(sets) < n_null and attempts < 100_000:
        attempts += 1
        proposed: list[int] = []
        for candidate in rng.permutation(candidates):
            if all(abs(int(candidate) - chosen) > pre for chosen in proposed):
                proposed.append(int(candidate))
                if len(proposed) == len(actual):
                    break
        if len(proposed) == len(actual):
            key = tuple(sorted(proposed))
            if key not in seen:
                seen.add(key)
                sets.append(np.asarray(key, dtype=int))
    if len(sets) != n_null:
        raise RuntimeError(f"Generated only {len(sets)} of {n_null} constrained pseudo-event sets")
    return np.vstack(sets)


def assert_close(actual: float, expected: float, label: str, atol: float = 1e-12) -> None:
    if not math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=atol):
        raise RuntimeError(f"{label} mismatch: {actual!r} != {expected!r}")
