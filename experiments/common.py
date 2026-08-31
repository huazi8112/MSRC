from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
for item in [str(ROOT), str(ROOT)]:
    if item not in sys.path:
        sys.path.insert(0, item)

from core.batch_experiment import (  # noqa: E402
    BatchRCTPDConfig,
    _classification_labels,
    _event_steps,
    _first_crossing_index,
    _top_k_peak_indices,
    run_batch_classification_experiment,
)
from core.data_schema import TimeSeriesBatch, TimeSeriesSample, TippingAnnotation  # noqa: E402
from core.multiscale import AlphaSearchConfig, search_ema_alpha, transform_batch_to_slow  # noqa: E402
from core.noise import add_noise_to_batch  # noqa: E402
from core.pipeline import PipelineConfig  # noqa: E402
from core.prediction_augmented_rctpd import (  # noqa: E402
    PredictionAugmentedRCTPDConfig,
    _build_fast_residual_batch,
    _fit_prediction_augmented_branch,
    _score_prediction_augmented_sample,
    run_prediction_augmented_rctpd_experiment,
)
from core.prediction_detection import ReservoirOneStepPredictor, _window_fast_gate_signal  # noqa: E402
from baselines.neural import set_torch_seed  # noqa: E402

SYNTHETIC_SUITE = ROOT / "experiments" / "synthetic_suite.py"
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("synthetic_suite_base", SYNTHETIC_SUITE)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Cannot load {SYNTHETIC_SUITE}")
base = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = base
spec.loader.exec_module(base)


@dataclass(frozen=True)
class MiniConfig:
    seed: int = 20260411
    segment_len: int = 320
    n_total: int = 12
    window_size: int = 45
    stride: int = 8
    positive_radius: int = 16
    negative_buffer: int = 50
    batch_size: int = 16
    max_epochs: int = 5
    patience: int = 2
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    rnn_hidden_size: int = 16
    lstm_hidden_size: int = 16
    rc_reservoir_units: int = 60
    rc_spectral_radius: float = 0.8
    rc_leak_rate: float = 0.12
    rc_ridge: float = 1e-5
    rc_warmup: int = 5
    rc_n_estimators: int = 80
    rc_prediction_fraction_slow: float = 0.20
    ewsnet_reduce_mode: str = "mean"
    ewsnet_max_epochs: int = 5
    ewsnet_patience: int = 2


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    set_torch_seed(seed)


def make_pipeline(cfg: MiniConfig) -> PipelineConfig:
    return PipelineConfig(
        reservoir_units=cfg.rc_reservoir_units,
        spectral_radius=cfg.rc_spectral_radius,
        leak_rate=cfg.rc_leak_rate,
        ridge=cfg.rc_ridge,
        warmup=cfg.rc_warmup,
        seed=cfg.seed,
        window_size=cfg.window_size,
        stride=cfg.stride,
        forecast_horizon=1,
        n_estimators=cfg.rc_n_estimators,
        random_state=cfg.seed,
    )


def mini_suite_config(cfg: MiniConfig):
    return base.SuiteConfig(
        seed=cfg.seed,
        window_size=cfg.window_size,
        stride=cfg.stride,
        positive_radius=cfg.positive_radius,
        negative_buffer=cfg.negative_buffer,
        batch_size=cfg.batch_size,
        max_epochs=cfg.max_epochs,
        patience=cfg.patience,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        grad_clip=cfg.grad_clip,
        rnn_hidden_size=cfg.rnn_hidden_size,
        lstm_hidden_size=cfg.lstm_hidden_size,
        rc_window_size=cfg.window_size,
        rc_stride=cfg.stride,
        rc_reservoir_units=cfg.rc_reservoir_units,
        rc_n_estimators=cfg.rc_n_estimators,
        ewsnet_reduce_mode=cfg.ewsnet_reduce_mode,
        ewsnet_learning_rate=cfg.learning_rate,
        ewsnet_batch_size=cfg.batch_size,
        ewsnet_max_epochs=cfg.ewsnet_max_epochs,
        ewsnet_patience=cfg.ewsnet_patience,
    )


def robust_channels(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    x = x[:, : min(4, x.shape[1])]
    med = np.nanmedian(x, axis=0, keepdims=True)
    mad = np.nanmedian(np.abs(x - med), axis=0, keepdims=True)
    x = (x - med) / np.where(mad < 1e-8, 1.0, 1.4826 * mad)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if x.shape[1] == 1:
        d = np.gradient(x[:, 0])[:, None]
        s = pd.Series(x[:, 0]).rolling(7, center=True, min_periods=1).mean().to_numpy()[:, None]
        x = np.column_stack([x[:, 0], d[:, 0], s[:, 0]])
    return x.astype(np.float32)


def strongest_change_event(values: np.ndarray, margin: int) -> int:
    x = np.asarray(values, dtype=float)
    if x.ndim == 2:
        z = np.linalg.norm(np.gradient(x, axis=0), axis=1)
    else:
        z = np.abs(np.gradient(x))
    lo = min(max(margin, 1), max(1, z.shape[0] // 3))
    hi = max(lo + 1, z.shape[0] - lo)
    return int(lo + np.argmax(z[lo:hi]))


def make_sample(values: np.ndarray, event_step: int, dt: float, source: str, label_source: str) -> TimeSeriesSample:
    values = robust_channels(values)
    n = values.shape[0]
    event_step = int(np.clip(event_step, 1, n - 2))
    return TimeSeriesSample(
        values=values,
        time=np.arange(n, dtype=float) * float(dt),
        dt=float(dt),
        annotations=TippingAnnotation(response_steps=(event_step,)),
        metadata={"source": source, "label_source": label_source},
    )


def split_batch(samples: list[TimeSeriesSample], source: str) -> tuple[TimeSeriesBatch, TimeSeriesBatch, TimeSeriesBatch]:
    if len(samples) < 6:
        raise ValueError(f"{source}: need at least 6 samples, got {len(samples)}")
    n = len(samples)
    n_train = max(3, int(round(0.5 * n)))
    n_val = max(1, int(round(0.25 * n)))
    if n_train + n_val >= n:
        n_val = max(1, n - n_train - 1)
    train = samples[:n_train]
    val = samples[n_train : n_train + n_val]
    test = samples[n_train + n_val :]
    meta = {"source": source}
    return TimeSeriesBatch(tuple(train), meta), TimeSeriesBatch(tuple(val), meta), TimeSeriesBatch(tuple(test), meta)


def samples_from_long_series(
    name: str,
    values: np.ndarray,
    cfg: MiniConfig,
    *,
    dt: float = 1.0,
    label_source: str = "pseudo_strongest_local_change",
) -> list[TimeSeriesSample]:
    x = robust_channels(values)
    seg_len = cfg.segment_len
    step = max(1, seg_len // 4)
    samples: list[TimeSeriesSample] = []
    for start in range(0, x.shape[0] - seg_len + 1, step):
        seg = x[start : start + seg_len]
        event = strongest_change_event(seg, margin=max(cfg.window_size + 5, 60))
        samples.append(make_sample(seg, event, dt, name, label_source))
        if len(samples) >= cfg.n_total:
            break
    return samples


def _read_no_header_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, header=None)


def samples_from_event_series(
    name: str,
    traj_path: Path,
    tipping_path: Path,
    cfg: MiniConfig,
    *,
    label_source: str,
) -> list[TimeSeriesSample]:
    traj = _read_no_header_csv(traj_path).to_numpy(dtype=float)
    if traj.shape[1] < 2:
        return []
    time = traj[:, 0]
    values = robust_channels(traj[:, 1:])
    tips = pd.read_csv(tipping_path, header=None).iloc[:, 0].dropna().to_numpy(dtype=int)
    samples: list[TimeSeriesSample] = []
    used_starts: set[int] = set()
    for idx, event in enumerate(tips):
        event = int(event)
        if event < 0 or event >= values.shape[0]:
            continue
        jitter = ((idx % 5) - 2) * max(1, cfg.segment_len // 12)
        start = int(np.clip(event - cfg.segment_len // 2 + jitter, 0, values.shape[0] - cfg.segment_len))
        if start in used_starts:
            continue
        used_starts.add(start)
        local_event = event - start
        if local_event <= cfg.window_size or local_event >= cfg.segment_len - cfg.window_size:
            continue
        dt = float(np.median(np.diff(time))) if time.shape[0] > 1 else 1.0
        # Report localization in sample steps across all datasets.
        samples.append(make_sample(values[start : start + cfg.segment_len], local_event, 1.0 if np.isfinite(dt) else 1.0, name, label_source))
        if len(samples) >= cfg.n_total:
            break
    return samples


def load_hsp90_zip(dataset_root: Path, cfg: MiniConfig) -> list[TimeSeriesSample]:
    zip_path = dataset_root / "hps90" / "yHsp90_AMP-PNP_trace files.zip"
    samples: list[TimeSeriesSample] = []
    with zipfile.ZipFile(zip_path) as z:
        for name in sorted(x.filename for x in z.infolist() if x.filename.endswith(".dat")):
            raw = z.read(name).decode("utf-8", errors="ignore").strip()
            lines = raw.split("\r")
            rows = [[float(v) for v in line.split("\t")] for line in lines[1:] if line.strip()]
            data = np.asarray(rows, dtype=float)
            if data.ndim != 2 or data.shape[0] < cfg.segment_len or data.shape[1] < 2:
                continue
            donor = data[:, 0] - np.min(data[:, 0]) + 1e-3
            acceptor = data[:, 1] - np.min(data[:, 1]) + 1e-3
            fret = acceptor / np.maximum(donor + acceptor, 1e-6)
            total = donor + acceptor
            features = robust_channels(np.column_stack([fret, total, donor, acceptor]))
            state = (features[:, 0] >= 0.0).astype(int)
            changes = np.flatnonzero(np.diff(state) != 0) + 1
            changes = changes[(changes >= 80) & (changes < features.shape[0] - 80)]
            if changes.size == 0:
                continue
            event = int(changes[0])
            half = cfg.segment_len // 2
            start = int(np.clip(event - half, 0, features.shape[0] - cfg.segment_len))
            local_event = event - start
            samples.append(make_sample(features[start : start + cfg.segment_len], local_event, 1.0, "hsp90_zip", "state_transition_from_fret"))
            if len(samples) >= cfg.n_total:
                break
    return samples


def load_real_datasets(dataset_root: Path, cfg: MiniConfig) -> dict[str, list[TimeSeriesSample]]:
    datasets: dict[str, list[TimeSeriesSample]] = {}
    datasets["csco_run_labelled"] = samples_from_event_series(
        "csco_run_labelled",
        dataset_root / "csco_run" / "CSCO_D" / "trajectory.csv",
        dataset_root / "csco_run" / "CSCO_D" / "tipping_points.csv",
        cfg,
        label_source="converted_tipping_points_auto_vol_z",
    )
    datasets["do_run_labelled"] = samples_from_event_series(
        "do_run_labelled",
        dataset_root / "do_run" / "GICC05_NGRIP_20y" / "trajectory.csv",
        dataset_root / "do_run" / "GICC05_NGRIP_20y" / "tipping_points.csv",
        cfg,
        label_source="converted_tipping_points_isotope_shifts",
    )
    csco = pd.read_csv(dataset_root / "CSCO" / "csco_us_d.csv")
    datasets["csco_stock"] = samples_from_long_series(
        "csco_stock",
        np.column_stack([np.log(csco["Close"].to_numpy(float) + 1e-6), np.log1p(csco["Volume"].to_numpy(float))]),
        cfg,
        dt=1.0,
    )
    meas = pd.read_csv(dataset_root / "measles" / "meas_raw.csv")
    meas_col = "London" if "London" in meas.columns else meas.select_dtypes(include=[np.number]).columns[-1]
    datasets["measles_london"] = samples_from_long_series("measles_london", np.log1p(meas[meas_col].to_numpy(float)), cfg, dt=1.0)
    do = pd.read_csv(dataset_root / "DO" / "gicc05-60ka-20yr.csv")
    datasets["do_ice_core"] = samples_from_long_series("do_ice_core", do["d18O_permille"].to_numpy(float), cfg, dt=1.0)
    protein = pd.read_csv(dataset_root / "protein" / "protein_true_datafordistribution.csv")
    datasets["protein_trace"] = samples_from_long_series("protein_trace", protein["u_true"].to_numpy(float), cfg, dt=1.0)
    datasets["hsp90_zip"] = load_hsp90_zip(dataset_root, cfg)
    try:
        gbm = pd.read_excel(dataset_root / "GBM_normalized_using_Bredel_et_al_dataset.xls", sheet_name="GBM")
        gbm_cols = [c for c in gbm.columns if str(c).startswith("GBM")]
        ordered = gbm.sort_values(["CH", "POS.start"], kind="mergesort")
        datasets["gbm_ordered"] = samples_from_long_series(
            "gbm_ordered",
            ordered[gbm_cols[: min(6, len(gbm_cols))]].to_numpy(dtype=float),
            cfg,
            dt=1.0,
            label_source="pseudo_strongest_ordered_genomic_change",
        )
    except Exception:
        pass
    return {name: samples for name, samples in datasets.items() if len(samples) >= 6}


def normalize_batch_triplet(train: TimeSeriesBatch, val: TimeSeriesBatch, test: TimeSeriesBatch) -> tuple[TimeSeriesBatch, TimeSeriesBatch, TimeSeriesBatch]:
    stacked = np.concatenate([s.values for s in train.samples], axis=0)
    mean = np.mean(stacked, axis=0, keepdims=True)
    std = np.std(stacked, axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)

    def norm(batch: TimeSeriesBatch) -> TimeSeriesBatch:
        samples = []
        for s in batch.samples:
            samples.append(
                TimeSeriesSample(
                    values=((s.values - mean) / std).astype(np.float32),
                    time=s.time.copy(),
                    dt=s.dt,
                    annotations=s.annotations,
                    metadata=dict(s.metadata),
                )
            )
        return TimeSeriesBatch(tuple(samples), dict(batch.metadata))

    return norm(train), norm(val), norm(test)


def add_standard_scale_colored_noise(
    train: TimeSeriesBatch,
    val: TimeSeriesBatch,
    test: TimeSeriesBatch,
    *,
    sigma: float,
    tau: float,
    seed: int,
) -> tuple[TimeSeriesBatch, TimeSeriesBatch, TimeSeriesBatch]:
    train_n, val_n, test_n = normalize_batch_triplet(train, val, test)
    if float(sigma) <= 0.0:
        return train_n, val_n, test_n
    return (
        add_noise_to_batch(train_n, noise_type="colored", sigma=float(sigma), tau=float(tau), seed=seed + 1000),
        add_noise_to_batch(val_n, noise_type="colored", sigma=float(sigma), tau=float(tau), seed=seed + 2000),
        add_noise_to_batch(test_n, noise_type="colored", sigma=float(sigma), tau=float(tau), seed=seed + 3000),
    )


def save_windows(train: TimeSeriesBatch, val: TimeSeriesBatch, test: TimeSeriesBatch, dataset_dir: Path, cfg: MiniConfig) -> None:
    suite_cfg = mini_suite_config(cfg)
    for split, batch, balance in [("train", train, True), ("val", val, True), ("test", test, False)]:
        base.save_raw_split(batch, split, dataset_dir)
        values, events, dts = base.batch_to_arrays(batch)
        base.save_window_split(base.make_window_dataset(values, events, dts, suite_cfg, balance=balance), split, dataset_dir)


def flatten_metrics(metrics: dict[str, float]) -> dict[str, float]:
    return {
        "auroc": float(metrics.get("test_auroc", metrics.get("auroc", math.nan))),
        "auprc": float(metrics.get("test_auprc", metrics.get("auprc", math.nan))),
        "precision": float(metrics.get("test_precision_at_0_5", metrics.get("precision", math.nan))),
        "recall": float(metrics.get("test_recall_at_0_5", metrics.get("recall", math.nan))),
        "f1": float(metrics.get("test_f1_at_0_5", metrics.get("f1", math.nan))),
        "event_mae": float(metrics.get("test_event_mae", metrics.get("event_mae", metrics.get("localization_error_steps", math.nan)))),
        "first_alarm_mae": float(metrics.get("test_first_alarm_mae_at_0_5", metrics.get("first_alarm_mae", math.nan))),
    }


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return 1.0 / (1.0 + np.exp(-x))


def rerank_scores(slow_scores: np.ndarray, z_fast: np.ndarray, *, top_k: int, beta: float) -> np.ndarray:
    scores = np.asarray(slow_scores, dtype=float).copy()
    if scores.size == 0:
        return scores
    k = min(int(top_k), scores.shape[0])
    top = np.argsort(-scores)[:k]
    boost = sigmoid(np.asarray(z_fast, dtype=float))
    scores[top] = np.clip(scores[top] + float(beta) * boost[top] * (1.0 - scores[top]), 0.0, 1.0)
    return scores


def _event_error(predicted: np.ndarray, truth: np.ndarray) -> float:
    if predicted.size == 0 or truth.size == 0:
        return float("nan")
    size = min(predicted.size, truth.size)
    return float(np.mean(np.abs(np.sort(predicted)[:size] - np.sort(truth)[:size])))


def _match_fast_to_slow_indices(slow_indices: np.ndarray, fast_indices: np.ndarray, z_fast: np.ndarray) -> np.ndarray:
    fast_map = {int(idx): float(z) for idx, z in zip(fast_indices, z_fast)}
    aligned = []
    for idx in slow_indices:
        key = int(idx)
        if key in fast_map:
            aligned.append(fast_map[key])
        elif key - 1 in fast_map:
            aligned.append(fast_map[key - 1])
        elif key + 1 in fast_map:
            aligned.append(fast_map[key + 1])
        else:
            raise ValueError(f"Cannot align fast score for slow index {key}.")
    return np.asarray(aligned, dtype=float)


def _collect_two_stage_sequences(batch: TimeSeriesBatch, fast_batch: TimeSeriesBatch, predictor, extractor, model, fast_predictor, cfg):
    rows = []
    for series_id, (sample, fast_sample) in enumerate(zip(batch.samples, fast_batch.samples)):
        seq, labels, slow_scores = _score_prediction_augmented_sample(sample, predictor, extractor, model, cfg)
        fast_indices, _fast_mae, z_fast = _window_fast_gate_signal(fast_predictor, fast_sample.values, cfg)
        z_aligned = _match_fast_to_slow_indices(seq.indices, fast_indices, z_fast)
        valid = labels >= 0
        rows.append(
            {
                "series_id": series_id,
                "indices": seq.indices.astype(np.int64),
                "labels": labels.astype(np.int64),
                "slow_scores": slow_scores.astype(np.float64),
                "z_fast": z_aligned.astype(np.float64),
                "valid_labels": labels[valid].astype(np.int64),
                "valid_slow_scores": slow_scores[valid].astype(np.float64),
                "truth": np.asarray(_event_steps(sample, cfg.batch.event_source), dtype=np.int64),
            }
        )
    return rows


def _select_rerank_params(val_rows: list[dict[str, np.ndarray]]) -> dict[str, float]:
    best = {"top_k": 5, "beta": 0.4}
    best_key = (float("inf"),)
    for top_k in (3, 5, 7, 10, 15):
        for beta in (0.2, 0.4, 0.6, 0.8):
            errs = []
            for row in val_rows:
                event_scores = rerank_scores(row["slow_scores"], row["z_fast"], top_k=top_k, beta=beta)
                pred = _top_k_peak_indices(event_scores, row["indices"], max(1, row["truth"].shape[0]))
                err = _event_error(pred, row["truth"])
                if np.isfinite(err):
                    errs.append(err)
            mean_err = float(np.mean(errs)) if errs else float("inf")
            key = (mean_err,)
            if key < best_key:
                best_key = key
                best = {"top_k": float(top_k), "beta": float(beta)}
    return best


def run_two_stage_rerank_only_model(train: TimeSeriesBatch, val: TimeSeriesBatch, test: TimeSeriesBatch, output_dir: Path, cfg: MiniConfig) -> dict[str, float]:
    ensure_dir(output_dir)
    pipeline = make_pipeline(cfg)
    batch_cfg = BatchRCTPDConfig(pipeline=pipeline, event_source="response_steps", test_stride=1, peak_tolerance=cfg.positive_radius, output_dir=str(output_dir))
    alpha = float(search_ema_alpha(train, AlphaSearchConfig(alpha_min=0.01, alpha_max=0.30, n_alpha=8)).best_alpha)
    slow_train = transform_batch_to_slow(train, alpha=alpha)
    slow_val = transform_batch_to_slow(val, alpha=alpha)
    slow_test = transform_batch_to_slow(test, alpha=alpha)
    fit_cfg = PredictionAugmentedRCTPDConfig(
        batch=batch_cfg,
        prediction_fraction=cfg.rc_prediction_fraction_slow,
        use_fast_gate_fusion=False,
    )
    predictor, extractor, model, *_ = _fit_prediction_augmented_branch(slow_train, fit_cfg)
    fast_train = _build_fast_residual_batch(train, slow_train)
    fast_val = _build_fast_residual_batch(val, slow_val)
    fast_test = _build_fast_residual_batch(test, slow_test)
    fast_predictor = ReservoirOneStepPredictor(batch_cfg.pipeline)
    fast_predictor.fit(fast_train)

    val_rows = _collect_two_stage_sequences(slow_val, fast_val, predictor, extractor, model, fast_predictor, fit_cfg)
    val_y = np.concatenate([row["valid_labels"] for row in val_rows])
    val_scores = np.concatenate([row["valid_slow_scores"] for row in val_rows])
    threshold = float(base.best_threshold(val_y, val_scores))
    rerank = _select_rerank_params(val_rows)

    test_rows = _collect_two_stage_sequences(slow_test, fast_test, predictor, extractor, model, fast_predictor, fit_cfg)
    y_true = np.concatenate([row["valid_labels"] for row in test_rows])
    y_score = np.concatenate([row["valid_slow_scores"] for row in test_rows])
    metrics = base.compute_sequence_metrics(y_true, y_score, threshold)

    loc_rows = []
    prob_rows = []
    event_errs = []
    first_alarm_errs = []
    for row in test_rows:
        event_scores = rerank_scores(row["slow_scores"], row["z_fast"], top_k=int(rerank["top_k"]), beta=float(rerank["beta"]))
        pred = _top_k_peak_indices(event_scores, row["indices"], max(1, row["truth"].shape[0]))
        err = _event_error(pred, row["truth"])
        if np.isfinite(err):
            event_errs.append(err)
        first_alarm = _first_crossing_index(row["slow_scores"], row["indices"], threshold=threshold)
        first_err = abs(float(first_alarm) - float(np.min(row["truth"]))) if np.isfinite(first_alarm) else float("nan")
        if np.isfinite(first_err):
            first_alarm_errs.append(first_err)
        loc_rows.append(
            {
                "series_id": int(row["series_id"]),
                "predicted_event_step": float(pred[0]) if pred.size else float("nan"),
                "true_event_step": float(np.min(row["truth"])),
                "localization_mae": float(err) if np.isfinite(err) else float("nan"),
                "first_alarm_step": float(first_alarm) if np.isfinite(first_alarm) else float("nan"),
                "first_alarm_signed_error": float(first_alarm - float(np.min(row["truth"]))) if np.isfinite(first_alarm) else float("nan"),
            }
        )
        for idx, label, slow_score, z, event_score in zip(row["indices"], row["labels"], row["slow_scores"], row["z_fast"], event_scores):
            prob_rows.append(
                {
                    "series_id": int(row["series_id"]),
                    "center_idx": int(idx),
                    "true_label": int(label),
                    "slow_probability": float(slow_score),
                    "fast_z": float(z),
                    "event_score_after_rerank": float(event_score),
                    "pred_label": int(float(slow_score) >= threshold),
                }
            )
    pd.DataFrame(prob_rows).to_csv(output_dir / "window_probabilities.csv", index=False)
    pd.DataFrame(loc_rows).to_csv(output_dir / "localization.csv", index=False)
    return {
        **metrics,
        "event_mae": float(np.mean(event_errs)) if event_errs else float("nan"),
        "first_alarm_mae": float(np.mean(first_alarm_errs)) if first_alarm_errs else float("nan"),
        "threshold": threshold,
        "best_alpha": alpha,
        "rerank_top_k": float(rerank["top_k"]),
        "rerank_beta": float(rerank["beta"]),
        "fast_affects_detection_scores": 0.0,
    }


def run_one_dataset(
    name: str,
    samples: list[TimeSeriesSample],
    run_root: Path,
    cfg: MiniConfig,
    models: set[str],
    *,
    noise_sigma: float = 0.0,
    noise_tau: float = 12.0,
    condition_name: str | None = None,
    seed_offset: int = 0,
) -> list[dict[str, object]]:
    train_raw, val_raw, test_raw = split_batch(samples, name)
    train, val, test = add_standard_scale_colored_noise(
        train_raw,
        val_raw,
        test_raw,
        sigma=float(noise_sigma),
        tau=float(noise_tau),
        seed=cfg.seed + int(seed_offset),
    )
    condition = condition_name or f"colored_{float(noise_sigma):.3f}"
    dataset_dir = ensure_dir(run_root / "data" / name / condition)
    result_dir = ensure_dir(run_root / "results" / name / condition)
    save_windows(train, val, test, dataset_dir, cfg)
    rows: list[dict[str, object]] = []
    pipeline = make_pipeline(cfg)
    batch_cfg = BatchRCTPDConfig(
        pipeline=pipeline,
        event_source="response_steps",
        test_stride=1,
        peak_tolerance=cfg.positive_radius,
    )
    if "rc-raw" in models:
        raw_cfg = BatchRCTPDConfig(**{**batch_cfg.__dict__, "output_dir": str(result_dir / "rc-raw")})
        metrics = run_batch_classification_experiment(train, test, raw_cfg, family="delta_wout")
        rows.append({"dataset": name, "noise_sigma": float(noise_sigma), "noise_tau": float(noise_tau), "model": "rc-raw", **flatten_metrics(metrics)})
    if "two-stage" in models:
        metrics = run_two_stage_rerank_only_model(train, val, test, result_dir / "two-stage", cfg)
        row = {
            "dataset": name,
            "model": "two-stage",
            "noise_sigma": float(noise_sigma),
            "noise_tau": float(noise_tau),
            **flatten_metrics(metrics),
            "threshold": float(metrics["threshold"]),
            "best_alpha": float(metrics["best_alpha"]),
            "rerank_top_k": float(metrics["rerank_top_k"]),
            "rerank_beta": float(metrics["rerank_beta"]),
            "fast_affects_detection_scores": float(metrics["fast_affects_detection_scores"]),
        }
        rows.append(row)
    if "two-stage-gated" in models:
        alpha = float(search_ema_alpha(train, AlphaSearchConfig(alpha_min=0.01, alpha_max=0.30, n_alpha=8)).best_alpha)
        slow_train = transform_batch_to_slow(train, alpha=alpha)
        slow_test = transform_batch_to_slow(test, alpha=alpha)
        gated_cfg = PredictionAugmentedRCTPDConfig(
            batch=BatchRCTPDConfig(**{**batch_cfg.__dict__, "output_dir": str(result_dir / "two-stage-gated")}),
            prediction_fraction=cfg.rc_prediction_fraction_slow,
            use_fast_gate_fusion=True,
            gate_a=1.0,
            gate_b=0.0,
            gate_min=0.15,
            gate_max=0.85,
            raw_train_batch=train,
            raw_test_batch=test,
        )
        metrics = run_prediction_augmented_rctpd_experiment(slow_train, slow_test, gated_cfg)
        row = {"dataset": name, "model": "two-stage-gated", **flatten_metrics(metrics), "best_alpha": alpha, "fast_affects_detection_scores": 1.0}
        row["noise_sigma"] = float(noise_sigma)
        row["noise_tau"] = float(noise_tau)
        rows.append(row)
    if "rnn" in models:
        device = torch.device("cpu")
        metrics = base.run_torch_model("rnn", dataset_dir, mini_suite_config(cfg), device)
        rows.append({"dataset": name, "noise_sigma": float(noise_sigma), "noise_tau": float(noise_tau), "model": "rnn", **flatten_metrics(metrics), "threshold": float(metrics["threshold"])})
    if "lstm" in models:
        device = torch.device("cpu")
        metrics = base.run_torch_model("lstm", dataset_dir, mini_suite_config(cfg), device)
        rows.append({"dataset": name, "noise_sigma": float(noise_sigma), "noise_tau": float(noise_tau), "model": "lstm", **flatten_metrics(metrics), "threshold": float(metrics["threshold"])})
    if "pelt" in models:
        metrics = base.run_pelt_model(dataset_dir, mini_suite_config(cfg), result_dir / "pelt")
        rows.append(
            {
                "dataset": name,
                "noise_sigma": float(noise_sigma),
                "noise_tau": float(noise_tau),
                "model": "pelt",
                **flatten_metrics(metrics),
                "threshold": float(metrics["threshold"]),
                "best_pen": float(metrics["best_pen"]),
            }
        )
    if "ewsnet" in models:
        metrics = base.run_ewsnet_model(dataset_dir, mini_suite_config(cfg), result_dir / "ewsnet")
        rows.append({"dataset": name, "noise_sigma": float(noise_sigma), "noise_tau": float(noise_tau), "model": "ewsnet", **flatten_metrics(metrics), "threshold": float(metrics["threshold"])})
    return rows


def save_metric_line_plots(summary: pd.DataFrame, output_dir: Path) -> None:
    if "noise_sigma" not in summary.columns or summary["noise_sigma"].nunique() < 2:
        return
    for dataset, sub in summary.groupby("dataset"):
        for metric in ["auroc", "auprc", "f1", "event_mae", "precision", "recall"]:
            if metric not in sub.columns:
                continue
            fig, ax = plt.subplots(figsize=(8, 4.5))
            for model, model_df in sub.groupby("model"):
                ordered = model_df.sort_values("noise_sigma")
                ax.plot(ordered["noise_sigma"], ordered[metric], marker="o", label=str(model))
            ax.set_title(f"{dataset} {metric} vs colored noise")
            ax.set_xlabel("colored noise sigma")
            ax.set_ylabel(metric)
            ax.grid(True, alpha=0.25)
            ax.legend(loc="best", fontsize=8)
            fig.tight_layout()
            plot_dir = ensure_dir(output_dir / "plots" / dataset)
            fig.savefig(plot_dir / f"{metric}_vs_noise.png", dpi=160)
            plt.close(fig)


def write_rows(rows: list[dict[str, object]], path: Path) -> None:
    if not rows:
        return
    keys: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in keys:
                keys.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Non-EEG real-data screening. two-stage means slow detection plus fast rerank-only localization.")
    parser.add_argument("--dataset-root", default=str(ROOT / "data" / "real"))
    parser.add_argument("--run-name", default="")
    parser.add_argument("--models", default="rc-raw,two-stage,rnn,lstm,pelt,ewsnet")
    parser.add_argument("--datasets", default="", help="Comma-separated dataset names to run after discovery.")
    parser.add_argument("--n-total", type=int, default=12)
    parser.add_argument("--max-epochs", type=int, default=5)
    parser.add_argument("--segment-len", type=int, default=320)
    parser.add_argument("--noise-sigmas", default="0.0", help="Comma-separated colored noise sigma levels in normalized data scale.")
    parser.add_argument("--noise-tau", type=float, default=12.0)
    args = parser.parse_args()

    cfg = MiniConfig(
        n_total=int(args.n_total),
        max_epochs=int(args.max_epochs),
        ewsnet_max_epochs=int(args.max_epochs),
        segment_len=int(args.segment_len),
    )
    seed_everything(cfg.seed)
    dataset_root = Path(args.dataset_root)
    run_root = ensure_dir(ROOT / "results" / "real_non_eeg_minimal" / (args.run_name or timestamp()))
    datasets = load_real_datasets(dataset_root, cfg)
    if args.datasets.strip():
        requested = [x.strip() for x in args.datasets.split(",") if x.strip()]
        missing = [name for name in requested if name not in datasets]
        if missing:
            raise ValueError(f"Requested dataset(s) not available: {', '.join(missing)}")
        datasets = {name: datasets[name] for name in requested}
    selected_models = {x.strip() for x in args.models.split(",") if x.strip()}
    noise_sigmas = [float(x.strip()) for x in args.noise_sigmas.split(",") if x.strip()]
    rows: list[dict[str, object]] = []
    manifest = []
    for name, samples in datasets.items():
        manifest.append(
            {
                "dataset": name,
                "n_samples": len(samples),
                "label_source": samples[0].metadata.get("label_source", ""),
                "channels": int(samples[0].values.shape[1]),
                "length": int(samples[0].values.shape[0]),
            }
        )
        for sigma_idx, sigma in enumerate(noise_sigmas):
            condition = f"colored_{float(sigma):.3f}"
            try:
                rows.extend(
                    run_one_dataset(
                        name,
                        samples,
                        run_root,
                        cfg,
                        selected_models,
                        noise_sigma=float(sigma),
                        noise_tau=float(args.noise_tau),
                        condition_name=condition,
                        seed_offset=100 * sigma_idx,
                    )
                )
            except Exception as exc:
                rows.append({"dataset": name, "noise_sigma": float(sigma), "noise_tau": float(args.noise_tau), "model": "ERROR", "error": repr(exc)})
    write_rows(rows, run_root / "summary.csv")
    pd.DataFrame(manifest).to_csv(run_root / "dataset_manifest.csv", index=False)
    if rows:
        ok = pd.DataFrame([r for r in rows if r.get("model") != "ERROR"])
        if not ok.empty:
            ok.to_csv(run_root / "summary_sorted.csv", index=False)
            ok.groupby("model", as_index=False)[["auroc", "auprc", "event_mae", "f1"]].mean(numeric_only=True).sort_values(
                "auprc", ascending=False
            ).to_csv(run_root / "model_means.csv", index=False)
            ok.sort_values(["dataset", "noise_sigma", "auroc"], ascending=[True, True, False]).groupby(["dataset", "noise_sigma"], as_index=False).head(1).to_csv(
                run_root / "best_by_dataset.csv", index=False
            )
            save_metric_line_plots(ok, run_root)
    (run_root / "README.txt").write_text(
        "Minimal non-EEG real-data screening.\n"
        "BCI/eeg folders are intentionally skipped.\n"
        "csco_run_labelled and do_run_labelled use converted tipping_points.csv from the source dataset tree.\n"
        "hsp90_zip labels are FRET-state transitions derived from the local converter logic.\n"
        "csco_stock, measles_london, do_ice_core, protein_trace, and gbm_ordered use pseudo labels at the strongest local structural change; treat them as screening signals, not ground-truth performance.\n"
        "Localization metrics are reported in sample steps for comparability across datasets.\n"
        f"models={','.join(sorted(selected_models))}\n"
        f"n_total={cfg.n_total}, max_epochs={cfg.max_epochs}, segment_len={cfg.segment_len}\n"
        f"noise_sigmas={','.join(str(x) for x in noise_sigmas)}, noise_tau={float(args.noise_tau)}\n",
        encoding="utf-8",
    )
    print(json.dumps({"run_dir": str(run_root), "summary_csv": str(run_root / "summary.csv"), "datasets": list(datasets)}, indent=2))


if __name__ == "__main__":
    main()
