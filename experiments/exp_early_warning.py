from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import random
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
for item in [str(ROOT), str(ROOT)]:
    if item not in sys.path:
        sys.path.insert(0, item)

from core.batch_experiment import BatchRCTPDConfig, _classification_labels  # type: ignore[attr-defined]  # noqa: E402
from core.batch_experiment import _event_steps, _first_crossing_index, _top_k_peak_indices  # noqa: E402
from core.data_schema import TimeSeriesBatch, TimeSeriesSample, TippingAnnotation  # noqa: E402
from core.multiscale import search_ema_alpha, transform_batch_to_slow  # noqa: E402
from core.pipeline import build_classifier, extract_sequence_features  # noqa: E402
from core.prediction_augmented_rctpd import (  # noqa: E402
    PredictionAugmentedRCTPDConfig,
    _build_fast_residual_batch,
    _fit_prediction_augmented_branch,
    _match_event_error,
    _match_first_alarm_error,
    _score_prediction_augmented_sample,
)
from core.prediction_detection import ReservoirOneStepPredictor, _window_fast_gate_signal  # noqa: E402
from baselines.neural import set_torch_seed  # noqa: E402

BASE_SUITE_PATH = ROOT / "experiments" / "synthetic_suite.py"
spec = importlib.util.spec_from_file_location("synthetic_suite_base", BASE_SUITE_PATH)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Unable to load base suite from {BASE_SUITE_PATH}")
base = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = base
spec.loader.exec_module(base)


@dataclass(frozen=True)
class WarningSweepConfig:
    noise_sigmas: tuple[float, ...] = (
        0.00, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06,
        0.07, 0.08, 0.09, 0.10, 0.12, 0.14, 0.16,
    )
    warning_useful_horizon: int = 120


MODELS = (
    "raw_rc",
    "raw_rc_predict",
    "slow_sep_predict_rc",
    "rnn",
    "lstm",
    "pelt",
    "ewsnet",
    "split_warning_rc",
)

def parse_args() -> tuple[WarningSweepConfig, tuple[str, ...], tuple[str, ...], str | None, tuple[float, ...] | None, Path | None]:
    parser = argparse.ArgumentParser(description="Synthetic warning sweep.")
    parser.add_argument("--datasets", default="main_colored_single_event,tilted_bistable,bistable_2d_nongrad_light")
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--noise-sigmas", default="")
    parser.add_argument("--run-name", default="")
    parser.add_argument("--data-root", default="", help="Optional existing data root containing dataset/sigma_xx/*_series.npz.")
    args = parser.parse_args()
    datasets = tuple(x.strip() for x in args.datasets.split(",") if x.strip())
    models = tuple(x.strip() for x in args.models.split(",") if x.strip())
    invalid = sorted(set(models) - set(MODELS))
    if invalid:
        raise ValueError(f"Unsupported model(s): {', '.join(invalid)}")
    noise_sigmas = tuple(float(x.strip()) for x in args.noise_sigmas.split(",") if x.strip()) or None
    data_root = Path(args.data_root).resolve() if args.data_root.strip() else None
    return WarningSweepConfig(), datasets, models, (args.run_name.strip() or None), noise_sigmas, data_root


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_series_npz(path: Path, *, dataset_name: str, sigma: float, split_name: str) -> TimeSeriesBatch:
    if not path.exists():
        raise FileNotFoundError(f"Missing split file: {path}")
    data = np.load(path, allow_pickle=True)
    values = np.asarray(data["values"], dtype=float)
    event_steps = np.asarray(data["event_steps"], dtype=int)
    dts = np.asarray(data["dts"], dtype=float)
    samples = []
    for sample_idx in range(values.shape[0]):
        dt = float(dts[sample_idx])
        n_steps = int(values.shape[1])
        samples.append(
            TimeSeriesSample(
                values=values[sample_idx],
                time=np.arange(n_steps, dtype=float) * dt,
                dt=dt,
                annotations=TippingAnnotation(response_steps=(int(event_steps[sample_idx]),)),
                metadata={
                    "dataset_name": dataset_name,
                    "noise_sigma": float(sigma),
                    "split": split_name,
                    "series_id": int(sample_idx),
                    "source_npz": str(path),
                },
            )
        )
    return TimeSeriesBatch(
        samples=tuple(samples),
        metadata={
            "dataset_name": dataset_name,
            "noise_sigma": float(sigma),
            "split": split_name,
            "source_npz": str(path),
        },
    )


def load_existing_batches(data_root: Path, dataset_name: str, sigma: float) -> tuple[TimeSeriesBatch, TimeSeriesBatch, TimeSeriesBatch]:
    sigma_dir = data_root / dataset_name / f"sigma_{sigma:.2f}"
    return (
        load_series_npz(sigma_dir / "train_series.npz", dataset_name=dataset_name, sigma=sigma, split_name="train"),
        load_series_npz(sigma_dir / "val_series.npz", dataset_name=dataset_name, sigma=sigma, split_name="val"),
        load_series_npz(sigma_dir / "test_series.npz", dataset_name=dataset_name, sigma=sigma, split_name="test"),
    )


def best_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    return base.best_threshold(y_true, probs)


def compute_sequence_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, float]:
    return base.compute_sequence_metrics(y_true, probs, threshold)


def localization_metrics(window_data: dict[str, np.ndarray], probs: np.ndarray, threshold: float) -> tuple[dict[str, float], list[dict[str, float]]]:
    return base.localization_metrics(window_data, probs, threshold)


def save_window_probabilities(window_data: dict[str, np.ndarray], probs: np.ndarray, threshold: float, output_path: Path) -> None:
    arr = np.column_stack(
        [
            window_data["series_ids"],
            window_data["window_starts"],
            window_data["window_ends"],
            window_data["centers"],
            window_data["event_steps"],
            window_data["y"],
            probs,
            (probs >= threshold).astype(int),
        ]
    )
    np.savetxt(
        output_path,
        arr,
        delimiter=",",
        header="series_id,window_start,window_end,center_idx,true_event_step,true_label,probability,pred_label",
        comments="",
    )


def save_rows(rows: list[dict[str, float]], path: Path) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def warning_metrics_from_windows(
    window_data: dict[str, np.ndarray],
    probs: np.ndarray,
    *,
    threshold: float,
    useful_horizon: int,
) -> tuple[dict[str, float], list[dict[str, float]]]:
    rows: list[dict[str, float]] = []
    warning_leads = []
    warning_hits = []
    warning_false = []
    for series_id in np.unique(window_data["series_ids"]):
        mask = window_data["series_ids"] == series_id
        centers = window_data["centers"][mask]
        starts_all = window_data.get("window_starts")
        ends_all = window_data.get("window_ends")
        starts = starts_all[mask] if starts_all is not None else centers - 22
        ends = ends_all[mask] if ends_all is not None else centers + 22
        local_probs = probs[mask]
        event_step = int(window_data["event_steps"][mask][0])
        pred_event_step = float(centers[int(np.argmax(local_probs))]) if local_probs.size else float("nan")
        crossings = np.flatnonzero(local_probs >= threshold)
        if crossings.size > 0:
            idx = int(crossings[0])
            first_center = float(centers[idx])
            first_start = float(starts[idx])
            first_end = float(ends[idx])
            lead = float(event_step - first_center)
            hit = float(first_center <= event_step and first_center >= event_step - useful_horizon)
            false_alarm = float(first_center < event_step - useful_horizon)
            warning_leads.append(lead)
            warning_hits.append(hit)
            warning_false.append(false_alarm)
        else:
            first_center = float("nan")
            first_start = float("nan")
            first_end = float("nan")
            lead = float("nan")
            hit = 0.0
            false_alarm = 0.0
        rows.append(
            {
                "series_id": int(series_id),
                "true_event_step": float(event_step),
                "predicted_event_step": pred_event_step,
                "first_warning_center": first_center,
                "first_warning_window_start": first_start,
                "first_warning_window_end": first_end,
                "warning_lead_steps": lead,
                "warning_hit": hit,
                "warning_false_alarm": false_alarm,
            }
        )
    return (
        {
            "warning_mean_lead_steps": float(np.mean(warning_leads)) if warning_leads else float("nan"),
            "warning_hit_rate": float(np.mean(warning_hits)) if warning_hits else 0.0,
            "warning_false_alarm_rate": float(np.mean(warning_false)) if warning_false else 0.0,
        },
        rows,
    )


def postprocess_window_model_outputs(
    dataset_dir: Path,
    model_dir: Path,
    *,
    threshold: float,
    useful_horizon: int,
) -> dict[str, float]:
    test = dict(np.load(dataset_dir / "test_windows.npz", allow_pickle=True))
    probs_df = pd.read_csv(model_dir / "window_probabilities.csv")
    probs = probs_df["probability"].to_numpy(dtype=float)
    det = compute_sequence_metrics(test["y"], probs, threshold)
    loc, loc_rows = localization_metrics(test, probs, threshold)
    warn, warn_rows = warning_metrics_from_windows(test, probs, threshold=threshold, useful_horizon=useful_horizon)
    save_rows(loc_rows, model_dir / "localization.csv")
    save_rows(warn_rows, model_dir / "warning_positions.csv")
    return {**det, **loc, **warn}


def _safe_float(value: float | int | np.floating | np.integer | None) -> float:
    if value is None:
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return 1.0 / (1.0 + np.exp(-x))


def _mad(values: np.ndarray) -> float:
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        return 0.0
    med = float(np.median(x))
    return float(np.median(np.abs(x - med)))


def collect_raw_rc_sequences(batch, model, exp_cfg: BatchRCTPDConfig, family: str) -> list[dict[str, np.ndarray]]:
    rows = []
    for sample_idx, sample in enumerate(batch.samples):
        sequence = extract_sequence_features(sample, exp_cfg.pipeline, family)
        labels = _classification_labels(sample, sequence.indices, exp_cfg)
        scores = model.predict_proba(sequence.features)[:, 1]
        valid = labels >= 0
        rows.append(
            {
                "series_id": sample_idx,
                "indices": sequence.indices.astype(np.int64),
                "labels": labels.astype(np.int64),
                "scores": scores.astype(np.float64),
                "valid_labels": labels[valid].astype(np.int64),
                "valid_scores": scores[valid].astype(np.float64),
                "truth": np.asarray(_event_steps(sample, exp_cfg.event_source), dtype=np.int64),
            }
        )
    return rows


def summarize_rc_sequences(sequences: list[dict[str, np.ndarray]], output_dir: Path, threshold: float, useful_horizon: int) -> dict[str, float]:
    ensure_dir(output_dir)
    y_true_all = []
    y_score_all = []
    loc_rows = []
    warn_rows = []
    event_mae = []
    event_rmse = []
    first_alarm_mae = []
    first_alarm_signed = []
    warning_leads = []
    warning_hits = []
    warning_false = []
    prob_rows = []
    for row in sequences:
        y_true_all.append(row["valid_labels"])
        y_score_all.append(row["valid_scores"])
        pred = _top_k_peak_indices(row["scores"], row["indices"], max(1, row["truth"].shape[0]))
        mae, rmse, _ = _match_event_error(pred, row["truth"])
        if np.isfinite(mae):
            event_mae.append(float(mae))
            event_rmse.append(float(rmse))
        pred_event = float(pred[0]) if pred.size else float("nan")
        first_alarm = _first_crossing_index(row["scores"], row["indices"], threshold=threshold)
        fa_mae, fa_signed = _match_first_alarm_error(first_alarm, row["truth"])
        if np.isfinite(fa_mae):
            first_alarm_mae.append(float(fa_mae))
            first_alarm_signed.append(float(fa_signed))
        lead = float(np.min(row["truth"]) - first_alarm) if np.isfinite(first_alarm) else float("nan")
        hit = float(np.isfinite(first_alarm) and first_alarm <= np.min(row["truth"]) and first_alarm >= np.min(row["truth"]) - useful_horizon)
        false_alarm = float(np.isfinite(first_alarm) and first_alarm < np.min(row["truth"]) - useful_horizon)
        if np.isfinite(lead):
            warning_leads.append(lead)
            warning_hits.append(hit)
            warning_false.append(false_alarm)
        loc_rows.append(
            {
                "series_id": row["series_id"],
                "predicted_event_step": pred_event,
                "true_event_step": float(np.min(row["truth"])),
                "localization_mae": float(mae) if np.isfinite(mae) else float("nan"),
                "first_alarm_step": float(first_alarm) if np.isfinite(first_alarm) else float("nan"),
                "first_alarm_signed_error": float(fa_signed) if np.isfinite(fa_signed) else float("nan"),
            }
        )
        warn_rows.append(
            {
                "series_id": row["series_id"],
                "true_event_step": float(np.min(row["truth"])),
                "predicted_event_step": pred_event,
                "first_warning_center": float(first_alarm) if np.isfinite(first_alarm) else float("nan"),
                "first_warning_window_start": float(first_alarm - 22) if np.isfinite(first_alarm) else float("nan"),
                "first_warning_window_end": float(first_alarm + 22) if np.isfinite(first_alarm) else float("nan"),
                "warning_lead_steps": lead,
                "warning_hit": hit,
                "warning_false_alarm": false_alarm,
            }
        )
        for idx, label, score in zip(row["indices"], row["labels"], row["scores"]):
            prob_rows.append(
                {
                    "series_id": row["series_id"],
                    "window_start": int(idx - 22),
                    "window_end": int(idx + 22),
                    "center_idx": int(idx),
                    "true_label": int(label),
                    "probability": float(score),
                    "pred_label": int(score >= threshold),
                }
            )
    y_true = np.concatenate(y_true_all) if y_true_all else np.empty((0,), dtype=int)
    y_score = np.concatenate(y_score_all) if y_score_all else np.empty((0,), dtype=float)
    det = compute_sequence_metrics(y_true, y_score, threshold)
    metrics = {
        **det,
        "event_mae": float(np.mean(event_mae)) if event_mae else float("nan"),
        "event_rmse": float(np.mean(event_rmse)) if event_rmse else float("nan"),
        "first_alarm_mae": float(np.mean(first_alarm_mae)) if first_alarm_mae else float("nan"),
        "first_alarm_signed_error": float(np.mean(first_alarm_signed)) if first_alarm_signed else float("nan"),
        "warning_mean_lead_steps": float(np.mean(warning_leads)) if warning_leads else float("nan"),
        "warning_hit_rate": float(np.mean(warning_hits)) if warning_hits else 0.0,
        "warning_false_alarm_rate": float(np.mean(warning_false)) if warning_false else 0.0,
        "threshold": float(threshold),
    }
    pd.DataFrame(prob_rows).to_csv(output_dir / "window_probabilities.csv", index=False)
    save_rows(loc_rows, output_dir / "localization.csv")
    save_rows(warn_rows, output_dir / "warning_positions.csv")
    return metrics


def run_raw_rc_model(train_batch, val_batch, test_batch, output_dir: Path, useful_horizon: int) -> dict[str, float]:
    exp_cfg = BatchRCTPDConfig(pipeline=base.make_pipeline(base.SuiteConfig()), event_source="response_steps", test_stride=1, output_dir=str(output_dir))
    X_train = []
    y_train = []
    for sample in train_batch.samples:
        seq = extract_sequence_features(sample, exp_cfg.pipeline, "delta_wout")
        labels = _classification_labels(sample, seq.indices, exp_cfg)
        valid = labels >= 0
        X_train.append(seq.features[valid])
        y_train.append(labels[valid])
    model = build_classifier(exp_cfg.pipeline)
    model.fit(np.vstack(X_train), np.concatenate(y_train))
    val_sequences = collect_raw_rc_sequences(val_batch, model, exp_cfg, "delta_wout")
    val_y = np.concatenate([row["valid_labels"] for row in val_sequences])
    val_probs = np.concatenate([row["valid_scores"] for row in val_sequences])
    threshold = best_threshold(val_y, val_probs)
    test_sequences = collect_raw_rc_sequences(test_batch, model, exp_cfg, "delta_wout")
    return summarize_rc_sequences(test_sequences, output_dir, threshold, useful_horizon)


def collect_pred_sequences(batch, predictor, extractor, model, fit_cfg: PredictionAugmentedRCTPDConfig) -> list[dict[str, np.ndarray]]:
    rows = []
    for sample_idx, sample in enumerate(batch.samples):
        seq, labels, scores = _score_prediction_augmented_sample(sample, predictor, extractor, model, fit_cfg)
        valid = labels >= 0
        rows.append(
            {
                "series_id": sample_idx,
                "indices": seq.indices.astype(np.int64),
                "labels": labels.astype(np.int64),
                "scores": scores.astype(np.float64),
                "valid_labels": labels[valid].astype(np.int64),
                "valid_scores": scores[valid].astype(np.float64),
                "truth": np.asarray(_event_steps(sample, fit_cfg.batch.event_source), dtype=np.int64),
            }
        )
    return rows


def run_pred_aug_model(train_batch, val_batch, test_batch, output_dir: Path, useful_horizon: int, prediction_fraction: float) -> dict[str, float]:
    fit_cfg = PredictionAugmentedRCTPDConfig(
        batch=BatchRCTPDConfig(pipeline=base.make_pipeline(base.SuiteConfig()), event_source="response_steps", test_stride=1, output_dir=str(output_dir)),
        prediction_fraction=prediction_fraction,
    )
    predictor, extractor, model, *_ = _fit_prediction_augmented_branch(train_batch, fit_cfg)
    val_sequences = collect_pred_sequences(val_batch, predictor, extractor, model, fit_cfg)
    threshold = best_threshold(
        np.concatenate([row["valid_labels"] for row in val_sequences]),
        np.concatenate([row["valid_scores"] for row in val_sequences]),
    )
    test_sequences = collect_pred_sequences(test_batch, predictor, extractor, model, fit_cfg)
    return summarize_rc_sequences(test_sequences, output_dir, threshold, useful_horizon)


@dataclass(frozen=True)
class ScoringBundle:
    slow_predictor: ReservoirOneStepPredictor
    slow_extractor: object
    slow_model: object
    fast_predictor: ReservoirOneStepPredictor
    fit_cfg: PredictionAugmentedRCTPDConfig


def fit_split_bundle(raw_train, slow_train, output_dir: Path) -> ScoringBundle:
    fit_cfg = PredictionAugmentedRCTPDConfig(
        batch=BatchRCTPDConfig(pipeline=base.make_pipeline(base.SuiteConfig()), event_source="response_steps", test_stride=1, output_dir=str(output_dir)),
        prediction_fraction=base.SuiteConfig().rc_prediction_fraction_slow,
        fast_gate_smooth_kernel=3,
    )
    slow_predictor, slow_extractor, slow_model, *_ = _fit_prediction_augmented_branch(slow_train, fit_cfg)
    fast_train = _build_fast_residual_batch(raw_train, slow_train)
    fast_predictor = ReservoirOneStepPredictor(fit_cfg.batch.pipeline)
    fast_predictor.fit(fast_train)
    return ScoringBundle(slow_predictor, slow_extractor, slow_model, fast_predictor, fit_cfg)


def base_split_scores(bundle: ScoringBundle, slow_sample, fast_sample) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    seq, labels, slow_scores = _score_prediction_augmented_sample(
        slow_sample,
        bundle.slow_predictor,
        bundle.slow_extractor,
        bundle.slow_model,
        bundle.fit_cfg,
    )
    fast_indices, _window_mae, z_fast = _window_fast_gate_signal(bundle.fast_predictor, fast_sample.values, bundle.fit_cfg)
    fast_map = {int(idx): float(val) for idx, val in zip(fast_indices, z_fast)}
    z_aligned = np.asarray([fast_map[int(idx)] for idx in seq.indices], dtype=float)
    return seq.indices, labels, slow_scores, z_aligned


def local_rerank_score_fn(top_k: int, beta: float):
    def _fn(_indices: np.ndarray, slow_scores: np.ndarray, z_fast: np.ndarray) -> np.ndarray:
        scores = np.asarray(slow_scores, dtype=float).copy()
        boost = _sigmoid(z_fast)
        k = min(int(top_k), scores.shape[0])
        top = np.argsort(-scores)[:k]
        scores[top] = np.clip(scores[top] + float(beta) * boost[top] * (1.0 - scores[top]), 0.0, 1.0)
        return scores

    return _fn


def run_split_warning_rc(raw_train, raw_val, raw_test, output_dir: Path, useful_horizon: int) -> dict[str, float]:
    ensure_dir(output_dir)
    alpha_result = search_ema_alpha(raw_train, base.alpha_search_config(base.SuiteConfig()))
    best_alpha = float(alpha_result.best_alpha)
    slow_train = transform_batch_to_slow(raw_train, alpha=best_alpha)
    slow_val = transform_batch_to_slow(raw_val, alpha=best_alpha)
    slow_test = transform_batch_to_slow(raw_test, alpha=best_alpha)
    fast_val = _build_fast_residual_batch(raw_val, slow_val)
    fast_test = _build_fast_residual_batch(raw_test, slow_test)
    bundle = fit_split_bundle(raw_train, slow_train, output_dir)

    best_params = {"top_k": 5, "beta": 0.4}
    best_key = (-1.0, -1.0, -1.0, -1e9)
    for top_k in [3, 5, 7]:
        for beta in [0.2, 0.4, 0.6]:
            event_fn = local_rerank_score_fn(top_k, beta)
            det_y_all = []
            det_s_all = []
            evt_y_all = []
            evt_s_all = []
            event_mae = []
            for slow_sample, fast_sample in zip(slow_val.samples, fast_val.samples):
                indices, labels, slow_scores, z_fast = base_split_scores(bundle, slow_sample, fast_sample)
                evt_scores = event_fn(indices, slow_scores, z_fast)
                valid = labels >= 0
                if np.any(valid):
                    det_y_all.append(labels[valid])
                    det_s_all.append(slow_scores[valid])
                    evt_y_all.append(labels[valid])
                    evt_s_all.append(evt_scores[valid])
                truth = np.asarray(_event_steps(slow_sample, bundle.fit_cfg.batch.event_source), dtype=int)
                pred = _top_k_peak_indices(evt_scores, indices, max(1, truth.shape[0]))
                mae, _rmse, _signed = _match_event_error(pred, truth)
                if np.isfinite(mae):
                    event_mae.append(float(mae))
            det_y = np.concatenate(det_y_all)
            det_s = np.concatenate(det_s_all)
            evt_y = np.concatenate(evt_y_all)
            evt_s = np.concatenate(evt_s_all)
            key = (
                _safe_float(base.average_precision_score(det_y, det_s) if np.unique(det_y).size > 1 else float("nan")),
                _safe_float(base.roc_auc_score(det_y, det_s) if np.unique(det_y).size > 1 else float("nan")),
                _safe_float(base.f1_score(evt_y, (evt_s >= best_threshold(evt_y, evt_s)).astype(int), zero_division=0)),
                -float(np.mean(event_mae)) if event_mae else -1e9,
            )
            if key > best_key:
                best_key = key
                best_params = {"top_k": top_k, "beta": beta}

    event_fn = local_rerank_score_fn(**best_params)
    warning_params = {"history": 10, "k": 3.0, "consecutive": 3, "useful_horizon": useful_horizon}
    prob_rows = []
    loc_rows = []
    warn_rows = []
    det_y_all = []
    det_s_all = []
    event_mae = []
    event_rmse = []
    first_alarm_mae = []
    first_alarm_signed = []
    warning_leads = []
    warning_hits = []
    warning_false = []
    evt_y_all = []
    evt_s_all = []
    for series_id, (slow_sample, fast_sample) in enumerate(zip(slow_test.samples, fast_test.samples)):
        indices, labels, slow_scores, z_fast = base_split_scores(bundle, slow_sample, fast_sample)
        event_scores = event_fn(indices, slow_scores, z_fast)
        valid = labels >= 0
        det_y_all.append(labels[valid])
        det_s_all.append(slow_scores[valid])
        evt_y_all.append(labels[valid])
        evt_s_all.append(event_scores[valid])
        truth = np.asarray(_event_steps(slow_sample, bundle.fit_cfg.batch.event_source), dtype=int)
        pred = _top_k_peak_indices(event_scores, indices, max(1, truth.shape[0]))
        mae, rmse, _signed = _match_event_error(pred, truth)
        if np.isfinite(mae):
            event_mae.append(float(mae))
            event_rmse.append(float(rmse))
        evt_threshold = best_threshold(np.concatenate(evt_y_all), np.concatenate(evt_s_all))
        first_alarm = _first_crossing_index(event_scores, indices, threshold=evt_threshold)
        fa_mae, fa_signed = _match_first_alarm_error(first_alarm, truth)
        if np.isfinite(fa_mae):
            first_alarm_mae.append(float(fa_mae))
            first_alarm_signed.append(float(fa_signed))
        run = 0
        first_warning = float("nan")
        for i in range(event_scores.shape[0]):
            if i < warning_params["history"]:
                run = 0
                continue
            hist = event_scores[max(0, i - warning_params["history"]) : i]
            dyn_thr = float(np.median(hist) + warning_params["k"] * max(_mad(hist), 1e-6))
            if event_scores[i] >= dyn_thr:
                run += 1
                if run >= warning_params["consecutive"]:
                    first_warning = float(indices[i])
                    break
            else:
                run = 0
        lead = float(np.min(truth) - first_warning) if np.isfinite(first_warning) else float("nan")
        hit = float(np.isfinite(first_warning) and first_warning <= np.min(truth) and first_warning >= np.min(truth) - useful_horizon)
        false_alarm = float(np.isfinite(first_warning) and first_warning < np.min(truth) - useful_horizon)
        if np.isfinite(lead):
            warning_leads.append(lead)
            warning_hits.append(hit)
            warning_false.append(false_alarm)
        loc_rows.append({"series_id": series_id, "predicted_event_step": float(pred[0]) if pred.size else float("nan"), "true_event_step": float(np.min(truth)), "localization_mae": float(mae) if np.isfinite(mae) else float("nan"), "first_alarm_step": float(first_alarm) if np.isfinite(first_alarm) else float("nan"), "first_alarm_signed_error": float(fa_signed) if np.isfinite(fa_signed) else float("nan")})
        warn_rows.append({"series_id": series_id, "true_event_step": float(np.min(truth)), "predicted_event_step": float(pred[0]) if pred.size else float("nan"), "first_warning_center": float(first_warning) if np.isfinite(first_warning) else float("nan"), "first_warning_window_start": float(first_warning - 22) if np.isfinite(first_warning) else float("nan"), "first_warning_window_end": float(first_warning + 22) if np.isfinite(first_warning) else float("nan"), "warning_lead_steps": lead, "warning_hit": hit, "warning_false_alarm": false_alarm})
        for idx, label, det_score, evt_score in zip(indices, labels, slow_scores, event_scores):
            prob_rows.append({"series_id": series_id, "window_start": int(idx - 22), "window_end": int(idx + 22), "center_idx": int(idx), "true_label": int(label), "detection_score": float(det_score), "event_score": float(evt_score)})
    det_y = np.concatenate(det_y_all)
    det_s = np.concatenate(det_s_all)
    det_pred = (det_s >= 0.5).astype(int)
    metrics = {
        "auroc": float(base.roc_auc_score(det_y, det_s)) if np.unique(det_y).size > 1 else float("nan"),
        "auprc": float(base.average_precision_score(det_y, det_s)) if np.unique(det_y).size > 1 else float("nan"),
        "precision": float(base.precision_score(det_y, det_pred, zero_division=0)),
        "recall": float(base.recall_score(det_y, det_pred, zero_division=0)),
        "f1": float(base.f1_score(det_y, det_pred, zero_division=0)),
        "accuracy": float(base.accuracy_score(det_y, det_pred)),
        "event_mae": float(np.mean(event_mae)) if event_mae else float("nan"),
        "event_rmse": float(np.mean(event_rmse)) if event_rmse else float("nan"),
        "first_alarm_mae": float(np.mean(first_alarm_mae)) if first_alarm_mae else float("nan"),
        "first_alarm_signed_error": float(np.mean(first_alarm_signed)) if first_alarm_signed else float("nan"),
        "warning_mean_lead_steps": float(np.mean(warning_leads)) if warning_leads else float("nan"),
        "warning_hit_rate": float(np.mean(warning_hits)) if warning_hits else 0.0,
        "warning_false_alarm_rate": float(np.mean(warning_false)) if warning_false else 0.0,
        "threshold": 0.5,
        "best_alpha": best_alpha,
        "rerank_top_k": best_params["top_k"],
        "rerank_beta": best_params["beta"],
    }
    pd.DataFrame(prob_rows).to_csv(output_dir / "window_probabilities.csv", index=False)
    save_rows(loc_rows, output_dir / "localization.csv")
    save_rows(warn_rows, output_dir / "warning_positions.csv")
    return metrics


def main() -> None:
    extra_config, dataset_filter, selected_models, run_name, noise_override, existing_data_root = parse_args()
    suite_config = base.SuiteConfig(noise_sigmas=noise_override or extra_config.noise_sigmas)
    seed_everything(suite_config.seed)
    set_torch_seed(suite_config.seed)
    device = torch.device("cpu")
    run_root = ensure_dir(ROOT / "results" / (run_name or f"warning_sweep_{timestamp()}"))
    data_root = ensure_dir(run_root / "data")
    results_root = ensure_dir(run_root / "results")

    dataset_builders = {
        "main_colored_single_event": base.build_main_batches,
        "tilted_bistable": lambda cfg: base.build_transfer_batches(cfg, "tilted_bistable"),
        "bistable_2d_nongrad_light": lambda cfg: base.build_transfer_batches(cfg, "bistable_2d_nongrad_light"),
    }
    dataset_builders = {k: v for k, v in dataset_builders.items() if k in set(dataset_filter)}
    summary_rows: list[dict[str, object]] = []

    for dataset_idx, (dataset_name, builder) in enumerate(dataset_builders.items()):
        for sigma_idx, sigma in enumerate(suite_config.noise_sigmas):
            dataset_dir = ensure_dir(data_root / dataset_name / f"sigma_{sigma:.2f}")
            if existing_data_root is not None:
                train_batch, val_batch, test_batch = load_existing_batches(existing_data_root, dataset_name, float(sigma))
            else:
                base_train, base_val, base_test = builder(suite_config)
                train_batch = base.add_noise_to_batch(base_train, noise_type="colored", sigma=float(sigma), seed=suite_config.seed + 1000 + dataset_idx * 100 + sigma_idx)
                val_batch = base.add_noise_to_batch(base_val, noise_type="colored", sigma=float(sigma), seed=suite_config.seed + 1100 + dataset_idx * 100 + sigma_idx)
                test_batch = base.add_noise_to_batch(base_test, noise_type="colored", sigma=float(sigma), seed=suite_config.seed + 1200 + dataset_idx * 100 + sigma_idx)

            base.save_raw_split(train_batch, "train", dataset_dir)
            base.save_raw_split(val_batch, "val", dataset_dir)
            base.save_raw_split(test_batch, "test", dataset_dir)
            train_values, train_events, train_dts = base.batch_to_arrays(train_batch)
            val_values, val_events, val_dts = base.batch_to_arrays(val_batch)
            test_values, test_events, test_dts = base.batch_to_arrays(test_batch)
            train_values, [val_values, test_values] = base.normalize_splits(train_values, [val_values, test_values])
            base.save_window_split(base.make_window_dataset(train_values, train_events, train_dts, suite_config, balance=True), "train", dataset_dir)
            base.save_window_split(base.make_window_dataset(val_values, val_events, val_dts, suite_config, balance=True), "val", dataset_dir)
            base.save_window_split(base.make_window_dataset(test_values, test_events, test_dts, suite_config, balance=False), "test", dataset_dir)

            model_root = ensure_dir(results_root / dataset_name / f"sigma_{sigma:.2f}")
            if "raw_rc" in selected_models:
                metrics = run_raw_rc_model(train_batch, val_batch, test_batch, model_root / "raw_rc", extra_config.warning_useful_horizon)
                summary_rows.append({"dataset_name": dataset_name, "noise_sigma": float(sigma), "model": "raw_rc", **metrics})
            if "raw_rc_predict" in selected_models:
                metrics = run_pred_aug_model(train_batch, val_batch, test_batch, model_root / "raw_rc_predict", extra_config.warning_useful_horizon, suite_config.rc_prediction_fraction_raw)
                summary_rows.append({"dataset_name": dataset_name, "noise_sigma": float(sigma), "model": "raw_rc_predict", **metrics})
            if "slow_sep_predict_rc" in selected_models:
                alpha_result = search_ema_alpha(train_batch, base.alpha_search_config(suite_config))
                best_alpha = float(alpha_result.best_alpha)
                slow_train = transform_batch_to_slow(train_batch, alpha=best_alpha)
                slow_val = transform_batch_to_slow(val_batch, alpha=best_alpha)
                slow_test = transform_batch_to_slow(test_batch, alpha=best_alpha)
                metrics = run_pred_aug_model(slow_train, slow_val, slow_test, model_root / "slow_sep_predict_rc", extra_config.warning_useful_horizon, suite_config.rc_prediction_fraction_slow)
                metrics["best_alpha"] = best_alpha
                summary_rows.append({"dataset_name": dataset_name, "noise_sigma": float(sigma), "model": "slow_sep_predict_rc", **metrics})
            for model_name in [m for m in ("rnn", "lstm") if m in selected_models]:
                metrics = base.run_torch_model(model_name, dataset_dir, suite_config, device)
                model_dir = dataset_dir / model_name
                post = postprocess_window_model_outputs(dataset_dir, model_dir, threshold=float(metrics["threshold"]), useful_horizon=extra_config.warning_useful_horizon)
                summary_rows.append({"dataset_name": dataset_name, "noise_sigma": float(sigma), "model": model_name, **post, "threshold": float(metrics["threshold"])})
            if "pelt" in selected_models:
                metrics = base.run_pelt_model(dataset_dir, suite_config, model_root / "pelt")
                post = postprocess_window_model_outputs(dataset_dir, model_root / "pelt", threshold=float(metrics["threshold"]), useful_horizon=extra_config.warning_useful_horizon)
                summary_rows.append({"dataset_name": dataset_name, "noise_sigma": float(sigma), "model": "pelt", **post, "threshold": float(metrics["threshold"]), "best_pen": metrics["best_pen"]})
            if "ewsnet" in selected_models:
                metrics = base.run_ewsnet_model(dataset_dir, suite_config, model_root / "ewsnet")
                post = postprocess_window_model_outputs(dataset_dir, model_root / "ewsnet", threshold=float(metrics["threshold"]), useful_horizon=extra_config.warning_useful_horizon)
                summary_rows.append({"dataset_name": dataset_name, "noise_sigma": float(sigma), "model": "ewsnet", **post, "threshold": float(metrics["threshold"])})
            if "split_warning_rc" in selected_models:
                metrics = run_split_warning_rc(train_batch, val_batch, test_batch, model_root / "split_warning_rc", extra_config.warning_useful_horizon)
                summary_rows.append({"dataset_name": dataset_name, "noise_sigma": float(sigma), "model": "split_warning_rc", **metrics})

    summary_df = pd.DataFrame(summary_rows).sort_values(["dataset_name", "noise_sigma", "model"]).reset_index(drop=True)
    summary_df.to_csv(run_root / "summary.csv", index=False)
    summary_df.groupby(["dataset_name", "model"], as_index=False)[
        ["auroc", "auprc", "precision", "recall", "f1", "accuracy", "event_mae", "first_alarm_mae", "warning_mean_lead_steps", "warning_hit_rate", "warning_false_alarm_rate"]
    ].mean().to_csv(run_root / "model_means.csv", index=False)
    (run_root / "README.txt").write_text(
        "warning_position=first warning window center/start/end\n"
        + "datasets=" + ",".join(dataset_filter) + "\n"
        + "noise_sigmas=" + ",".join(f"{v:.2f}" for v in suite_config.noise_sigmas) + "\n"
        + "models=" + ",".join(selected_models) + "\n",
        encoding="utf-8",
    )
    if existing_data_root is not None:
        with (run_root / "README.txt").open("a", encoding="utf-8") as f:
            f.write(f"existing_data_root={existing_data_root}\n")
    print(json.dumps({"run_dir": str(run_root), "summary_csv": str(run_root / 'summary.csv')}, indent=2))


if __name__ == "__main__":
    main()
