from __future__ import annotations

import csv
import json
import math
import random
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
for item in [
    str(ROOT),
    str(ROOT),
]:
    if item not in sys.path:
        sys.path.insert(0, item)

from core.batch_experiment import BatchRCTPDConfig, run_batch_classification_experiment  # noqa: E402
from core.data_adapters import batch_from_multichannel_piecewise_samples  # noqa: E402
from core.multiscale import AlphaSearchConfig, search_ema_alpha, transform_batch_to_slow  # noqa: E402
from core.noise import add_noise_to_batch  # noqa: E402
from core.pipeline import PipelineConfig  # noqa: E402
from core.prediction_augmented_rctpd import PredictionAugmentedRCTPDConfig, run_prediction_augmented_rctpd_experiment  # noqa: E402
from core.synthetic import generate_piecewise_logistic_dataset  # noqa: E402
from core.transfer_synthetic import generate_bistable_2d_nongrad_light_dataset, generate_tilted_bistable_dataset  # noqa: E402
from baselines.neural import build_model, set_torch_seed  # noqa: E402
from baselines.ewsnet import (  # noqa: E402
    EWSNetTrainConfig,
    plot_ewsnet_probabilities,
    predict_binary_ewsnet,
    train_binary_ewsnet,
)
from baselines.pelt import run_pelt, select_best_pelt_pen  # noqa: E402


@dataclass(frozen=True)
class SuiteConfig:
    noise_sigmas: tuple[float, ...] = (0.02, 0.03, 0.04, 0.05, 0.06, 0.10)
    seed: int = 17
    train_series: int = 30
    val_series: int = 8
    test_series: int = 8
    n_steps: int = 1000
    window_size: int = 45
    stride: int = 8
    positive_radius: int = 20
    negative_buffer: int = 60
    batch_size: int = 32
    max_epochs: int = 18
    patience: int = 5
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    rnn_hidden_size: int = 32
    lstm_hidden_size: int = 32
    rc_prediction_fraction_raw: float = 0.25
    rc_prediction_fraction_slow: float = 0.20
    rc_alpha_min: float = 0.008
    rc_alpha_max: float = 0.25
    rc_n_alpha: int = 17
    rc_reservoir_units: int = 120
    rc_spectral_radius: float = 0.8
    rc_leak_rate: float = 0.12
    rc_ridge: float = 1e-5
    rc_warmup: int = 5
    rc_window_size: int = 45
    rc_stride: int = 8
    rc_n_estimators: int = 200
    rc_random_state: int = 0
    pelt_model: str = "rbf"
    pelt_min_size: int = 10
    pelt_jump: int = 1
    pelt_pen_grid: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 24.0, 32.0)
    ewsnet_reduce_mode: str = "mean"
    ewsnet_learning_rate: float = 1e-3
    ewsnet_batch_size: int = 32
    ewsnet_max_epochs: int = 18
    ewsnet_patience: int = 5
    ewsnet_freeze_feature_extractor: bool = False


DEFAULT_MODELS = ("raw_rc", "raw_rc_predict", "slow_sep_predict_rc", "rnn", "lstm")
ALL_MODELS = DEFAULT_MODELS + ("pelt", "ewsnet")


def parse_args() -> tuple[
    SuiteConfig,
    list[str] | None,
    tuple[float, ...] | None,
    str | None,
    tuple[str, ...],
    dict[str, set[float]] | None,
]:
    parser = argparse.ArgumentParser(description="Unified synthetic baseline suite.")
    parser.add_argument("--datasets", default="", help="Comma-separated dataset names to run.")
    parser.add_argument("--noise-sigmas", default="", help="Comma-separated colored-noise sigmas to override.")
    parser.add_argument("--run-name", default="", help="Optional custom run folder name.")
    parser.add_argument(
        "--dataset-sigma-pairs",
        default="",
        help="Semicolon-separated dataset:s1|s2 pairs, e.g. main_colored_single_event:0.04|0.05;tilted_bistable:0.10",
    )
    parser.add_argument(
        "--models",
        default=",".join(DEFAULT_MODELS),
        help="Comma-separated models to run. Choices: " + ", ".join(ALL_MODELS),
    )
    args = parser.parse_args()
    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()] or None
    noise_sigmas = tuple(float(x.strip()) for x in args.noise_sigmas.split(",") if x.strip()) or None
    run_name = args.run_name.strip() or None
    models = tuple(x.strip() for x in args.models.split(",") if x.strip())
    dataset_sigma_pairs: dict[str, set[float]] | None = None
    if args.dataset_sigma_pairs.strip():
        dataset_sigma_pairs = {}
        for chunk in args.dataset_sigma_pairs.split(";"):
            chunk = chunk.strip()
            if not chunk:
                continue
            if ":" not in chunk:
                raise ValueError(f"Invalid dataset-sigma pair chunk '{chunk}'. Expected dataset:s1|s2 format.")
            dataset_name, sigma_str = chunk.split(":", 1)
            dataset_name = dataset_name.strip()
            sigmas = {float(x.strip()) for x in sigma_str.split("|") if x.strip()}
            if not sigmas:
                raise ValueError(f"No sigma values found in chunk '{chunk}'.")
            dataset_sigma_pairs[dataset_name] = sigmas
    invalid_models = sorted(set(models) - set(ALL_MODELS))
    if invalid_models:
        raise ValueError(f"Unsupported model(s): {', '.join(invalid_models)}. Supported: {', '.join(ALL_MODELS)}")
    return SuiteConfig(), datasets, noise_sigmas, run_name, models, dataset_sigma_pairs


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_pipeline(config: SuiteConfig) -> PipelineConfig:
    return PipelineConfig(
        reservoir_units=config.rc_reservoir_units,
        spectral_radius=config.rc_spectral_radius,
        leak_rate=config.rc_leak_rate,
        ridge=config.rc_ridge,
        warmup=config.rc_warmup,
        seed=config.seed,
        window_size=config.rc_window_size,
        stride=config.rc_stride,
        forecast_horizon=1,
        n_estimators=config.rc_n_estimators,
        random_state=config.rc_random_state,
    )


def alpha_search_config(config: SuiteConfig) -> AlphaSearchConfig:
    return AlphaSearchConfig(
        alpha_min=config.rc_alpha_min,
        alpha_max=config.rc_alpha_max,
        n_alpha=config.rc_n_alpha,
        low_band_fraction=0.10,
        max_lag=20,
        min_variance_ratio=0.10,
    )


def three_channel_transforms() -> list[Callable]:
    return [
        lambda x: x,
        lambda x: np.gradient(x[:, 0], edge_order=1)[:, None],
        lambda x: np.square(x),
    ]


def build_main_batches(config: SuiteConfig) -> tuple[object, object, object]:
    transforms = three_channel_transforms()
    train_samples = generate_piecewise_logistic_dataset(
        n_series=config.train_series,
        n_steps=config.n_steps,
        tipping_range=(300, 700),
        r_before=3.2,
        r_after=3.8,
        noise_std=0.002,
        seed=config.seed,
    )
    val_samples = generate_piecewise_logistic_dataset(
        n_series=config.val_series,
        n_steps=config.n_steps,
        tipping_range=(300, 700),
        r_before=3.2,
        r_after=3.8,
        noise_std=0.002,
        seed=config.seed + 1,
    )
    test_samples = generate_piecewise_logistic_dataset(
        n_series=config.test_series,
        n_steps=config.n_steps,
        tipping_range=(300, 700),
        r_before=3.2,
        r_after=3.8,
        noise_std=0.002,
        seed=config.seed + 2,
    )
    return (
        batch_from_multichannel_piecewise_samples(train_samples, transforms=transforms, dt=1.0),
        batch_from_multichannel_piecewise_samples(val_samples, transforms=transforms, dt=1.0),
        batch_from_multichannel_piecewise_samples(test_samples, transforms=transforms, dt=1.0),
    )


def build_transfer_batches(config: SuiteConfig, dataset_name: str) -> tuple[object, object, object]:
    builder = generate_tilted_bistable_dataset if dataset_name == "tilted_bistable" else generate_bistable_2d_nongrad_light_dataset
    return (
        builder(n_series=config.train_series, n_steps=config.n_steps, forcing_range=(280, 640), seed=config.seed + 10),
        builder(n_series=config.val_series, n_steps=config.n_steps, forcing_range=(280, 640), seed=config.seed + 11),
        builder(n_series=config.test_series, n_steps=config.n_steps, forcing_range=(280, 640), seed=config.seed + 12),
    )


def batch_to_arrays(batch: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.stack([np.asarray(sample.values, dtype=np.float32) for sample in batch.samples], axis=0)
    event_steps = np.asarray([int(sample.annotations.response_steps[0]) for sample in batch.samples], dtype=np.int64)
    dts = np.asarray([float(sample.dt) for sample in batch.samples], dtype=np.float32)
    return values, event_steps, dts


def save_raw_split(batch: object, split_name: str, output_dir: Path) -> None:
    values, event_steps, dts = batch_to_arrays(batch)
    np.savez_compressed(output_dir / f"{split_name}_series.npz", values=values, event_steps=event_steps, dts=dts)


def normalize_splits(train_values: np.ndarray, other_values: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
    mean = np.mean(train_values.reshape(-1, train_values.shape[-1]), axis=0, keepdims=True)
    std = np.std(train_values.reshape(-1, train_values.shape[-1]), axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    mean_3d = mean.reshape(1, 1, -1)
    std_3d = std.reshape(1, 1, -1)
    train_norm = ((train_values - mean_3d) / std_3d).astype(np.float32)
    rest = [((arr - mean_3d) / std_3d).astype(np.float32) for arr in other_values]
    return train_norm, rest


def make_window_dataset(values: np.ndarray, event_steps: np.ndarray, dts: np.ndarray, config: SuiteConfig, *, balance: bool) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(config.seed)
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    centers_all: list[np.ndarray] = []
    series_ids_all: list[np.ndarray] = []
    event_all: list[np.ndarray] = []
    dt_all: list[np.ndarray] = []
    for series_id in range(values.shape[0]):
        series = values[series_id]
        event_step = int(event_steps[series_id])
        dt = float(dts[series_id])
        starts = np.arange(0, series.shape[0] - config.window_size + 1, config.stride, dtype=np.int64)
        windows = np.stack([series[start : start + config.window_size] for start in starts], axis=0).astype(np.float32)
        centers = starts + config.window_size // 2
        labels = ((centers >= event_step - config.positive_radius) & (centers <= event_step + config.positive_radius)).astype(np.int64)
        if balance:
            pos_idx = np.flatnonzero(labels == 1)
            neg_idx = np.flatnonzero((labels == 0) & ((centers < event_step - config.negative_buffer) | (centers > event_step + config.negative_buffer)))
            if pos_idx.size > 0 and neg_idx.size > 0:
                neg_idx = rng.choice(neg_idx, size=min(neg_idx.size, pos_idx.size), replace=False)
                keep = np.sort(np.concatenate([pos_idx, neg_idx]))
                windows = windows[keep]
                centers = centers[keep]
                labels = labels[keep]
        xs.append(windows)
        ys.append(labels)
        centers_all.append(centers.astype(np.int64))
        series_ids_all.append(np.asarray([series_id] * windows.shape[0], dtype=np.int64))
        event_all.append(np.asarray([event_step] * windows.shape[0], dtype=np.int64))
        dt_all.append(np.asarray([dt] * windows.shape[0], dtype=np.float32))
    return {
        "x": np.concatenate(xs, axis=0),
        "y": np.concatenate(ys, axis=0),
        "centers": np.concatenate(centers_all, axis=0),
        "series_ids": np.concatenate(series_ids_all, axis=0),
        "event_steps": np.concatenate(event_all, axis=0),
        "dts": np.concatenate(dt_all, axis=0),
    }


def save_window_split(data: dict[str, np.ndarray], split_name: str, output_dir: Path) -> None:
    np.savez_compressed(output_dir / f"{split_name}_windows.npz", **data)


def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    ds = TensorDataset(torch.from_numpy(x).float(), torch.from_numpy(y).float())
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def predict_proba(model: nn.Module, x: np.ndarray, batch_size: int, device: torch.device) -> np.ndarray:
    loader = DataLoader(TensorDataset(torch.from_numpy(x).float()), batch_size=batch_size, shuffle=False)
    preds: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for (xb,) in loader:
            probs = torch.sigmoid(model(xb.to(device))).cpu().numpy()
            preds.append(probs)
    return np.concatenate(preds, axis=0) if preds else np.empty((0,), dtype=np.float32)


def eval_loss_probs(model: nn.Module, x: np.ndarray, y: np.ndarray, batch_size: int, device: torch.device) -> tuple[float, np.ndarray]:
    loader = make_loader(x, y, batch_size, shuffle=False)
    criterion = nn.BCEWithLogitsLoss()
    losses = []
    preds: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for xb, yb in loader:
            logits = model(xb.to(device))
            loss = criterion(logits, yb.to(device))
            losses.append(float(loss.cpu().item()))
            preds.append(torch.sigmoid(logits).cpu().numpy())
    return float(np.mean(losses)) if losses else float("nan"), (np.concatenate(preds, axis=0) if preds else np.empty((0,), dtype=np.float32))


def best_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    thresholds = np.linspace(0.1, 0.9, 81)
    best_t = 0.5
    best_f1 = -1.0
    for t in thresholds:
        pred = (probs >= t).astype(int)
        score = f1_score(y_true, pred, zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_t = float(t)
    return best_t


def compute_sequence_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (probs >= threshold).astype(int)
    auroc = float(roc_auc_score(y_true, probs)) if np.unique(y_true).size > 1 else float("nan")
    auprc = float(average_precision_score(y_true, probs)) if np.unique(y_true).size > 1 else float("nan")
    return {
        "auroc": auroc,
        "auprc": auprc,
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, pred)),
    }


def localization_metrics(window_data: dict[str, np.ndarray], probs: np.ndarray, threshold: float) -> tuple[dict[str, float], list[dict[str, float]]]:
    rows = []
    abs_errs = []
    sq_errs = []
    first_alarm_abs = []
    first_alarm_signed = []
    for series_id in np.unique(window_data["series_ids"]):
        mask = window_data["series_ids"] == series_id
        centers = window_data["centers"][mask]
        local_probs = probs[mask]
        event_step = int(window_data["event_steps"][mask][0])
        dt = float(window_data["dts"][mask][0])
        pred_step = float(centers[int(np.argmax(local_probs))])
        abs_err = abs(pred_step - event_step) * dt
        sq_err = ((pred_step - event_step) * dt) ** 2
        crossings = np.flatnonzero(local_probs >= threshold)
        if crossings.size > 0:
            first_alarm = float(centers[crossings[0]])
            fa_signed = (first_alarm - event_step) * dt
            first_alarm_abs.append(abs(fa_signed))
            first_alarm_signed.append(fa_signed)
        else:
            first_alarm = float("nan")
            fa_signed = float("nan")
        abs_errs.append(abs_err)
        sq_errs.append(sq_err)
        rows.append(
            {
                "series_id": int(series_id),
                "predicted_event_step": pred_step,
                "true_event_step": float(event_step),
                "localization_mae": float(abs_err),
                "first_alarm_step": first_alarm,
                "first_alarm_signed_error": float(fa_signed),
            }
        )
    metrics = {
        "event_mae": float(np.mean(abs_errs)) if abs_errs else float("nan"),
        "event_rmse": float(np.sqrt(np.mean(sq_errs))) if sq_errs else float("nan"),
        "first_alarm_mae": float(np.mean(first_alarm_abs)) if first_alarm_abs else float("nan"),
        "first_alarm_signed_error": float(np.mean(first_alarm_signed)) if first_alarm_signed else float("nan"),
    }
    return metrics, rows


def save_localization_rows(rows: list[dict[str, float]], path: Path) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_probabilities(window_data: dict[str, np.ndarray], probs: np.ndarray, threshold: float, output_path: Path, title: str) -> None:
    series_ids = np.unique(window_data["series_ids"])
    n_plot = min(3, series_ids.shape[0])
    fig, axes = plt.subplots(n_plot, 1, figsize=(12, 3 * n_plot), sharex=False)
    axes = np.atleast_1d(axes)
    for ax, series_id in zip(axes, series_ids[:n_plot]):
        mask = window_data["series_ids"] == series_id
        centers = window_data["centers"][mask]
        labels = window_data["y"][mask]
        event_step = int(window_data["event_steps"][mask][0])
        ax.plot(centers, probs[mask], color="tab:blue", label="prob")
        ax.plot(centers, labels, color="tab:green", alpha=0.7, label="label")
        ax.axhline(threshold, color="tab:red", linestyle="--", label="threshold")
        ax.axvline(event_step, color="black", linestyle=":")
        ax.set_title(f"{title} series={int(series_id)}")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def run_torch_model(model_name: str, dataset_dir: Path, config: SuiteConfig, device: torch.device) -> dict[str, float]:
    train = dict(np.load(dataset_dir / "train_windows.npz", allow_pickle=True))
    val = dict(np.load(dataset_dir / "val_windows.npz", allow_pickle=True))
    test = dict(np.load(dataset_dir / "test_windows.npz", allow_pickle=True))
    hidden_size = config.rnn_hidden_size if model_name == "rnn" else config.lstm_hidden_size
    model = build_model(model_name, int(train["x"].shape[2]), hidden_size=hidden_size, seed=config.seed).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    criterion = nn.BCEWithLogitsLoss()
    train_loader = make_loader(train["x"], train["y"], config.batch_size, shuffle=True)
    best_state = None
    best_val = float("inf")
    best_t = 0.5
    wait = 0
    train_log_rows = []
    for epoch in range(1, config.max_epochs + 1):
        model.train()
        batch_losses = []
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb.to(device))
            loss = criterion(logits, yb.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
            batch_losses.append(float(loss.detach().cpu().item()))
        train_loss = float(np.mean(batch_losses)) if batch_losses else float("nan")
        val_loss, val_probs = eval_loss_probs(model, val["x"], val["y"], config.batch_size, device)
        threshold = best_threshold(val["y"], val_probs)
        train_log_rows.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "threshold": threshold})
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_t = float(threshold)
            wait = 0
        else:
            wait += 1
            if wait >= config.patience:
                break
    model.load_state_dict(best_state)
    probs = predict_proba(model, test["x"], config.batch_size, device)
    det = compute_sequence_metrics(test["y"], probs, best_t)
    loc, loc_rows = localization_metrics(test, probs, best_t)
    model_dir = ensure_dir(dataset_dir / model_name)
    torch.save({"state_dict": best_state, "threshold": best_t}, model_dir / "best_model.pt")
    pd.DataFrame(train_log_rows).to_csv(model_dir / "train_log.csv", index=False)
    np.savetxt(
        model_dir / "window_probabilities.csv",
        np.column_stack([test["series_ids"], test["centers"], test["y"], probs, (probs >= best_t).astype(int)]),
        delimiter=",",
        header="series_id,center_idx,true_label,probability,pred_label",
        comments="",
    )
    save_localization_rows(loc_rows, model_dir / "localization.csv")
    plot_probabilities(test, probs, best_t, model_dir / "prediction_plot.png", title=model_name.upper())
    return {
        **det,
        **loc,
        "threshold": float(best_t),
        "n_test_windows": int(test["x"].shape[0]),
        "n_test_positive": int(np.sum(test["y"])),
    }


def run_pelt_model(dataset_dir: Path, config: SuiteConfig, output_dir: Path) -> dict[str, float]:
    train = dict(np.load(dataset_dir / "train_windows.npz", allow_pickle=True))
    val = dict(np.load(dataset_dir / "val_windows.npz", allow_pickle=True))
    test = dict(np.load(dataset_dir / "test_windows.npz", allow_pickle=True))
    val_raw = dict(np.load(dataset_dir / "val_series.npz", allow_pickle=True))
    test_raw = dict(np.load(dataset_dir / "test_series.npz", allow_pickle=True))

    search = select_best_pelt_pen(
        val_signals=[val_raw["values"][i] for i in range(val_raw["values"].shape[0])],
        val_true_bkps=[[int(v)] for v in val_raw["event_steps"]],
        pen_grid=config.pelt_pen_grid,
        model=config.pelt_model,
        min_size=config.pelt_min_size,
        jump=config.pelt_jump,
        metric="f1",
        event_radius=config.positive_radius,
    )
    best_pen = float(search.best_pen)

    probs_all: list[np.ndarray] = []
    change_rows: list[dict[str, object]] = []
    for series_id in range(test_raw["values"].shape[0]):
        series = np.asarray(test_raw["values"][series_id], dtype=np.float32)
        result = run_pelt(
            signal=series,
            model=config.pelt_model,
            min_size=config.pelt_min_size,
            jump=config.pelt_jump,
            pen=best_pen,
            event_radius=config.positive_radius,
        )
        mask = test["series_ids"] == series_id
        centers = test["centers"][mask].astype(int)
        event_probs = np.asarray(result["pred_event_labels"], dtype=np.float32)[centers]
        probs_all.append(event_probs)
        change_rows.append(
            {
                "series_id": int(series_id),
                "true_event_step": int(test_raw["event_steps"][series_id]),
                "predicted_change_points": json.dumps([int(v) for v in result["change_points"]]),
                "best_pen": best_pen,
                "pelt_model": config.pelt_model,
            }
        )
    probs = np.concatenate(probs_all, axis=0) if probs_all else np.empty((0,), dtype=np.float32)
    threshold = 0.5
    det = compute_sequence_metrics(test["y"], probs, threshold)
    loc, loc_rows = localization_metrics(test, probs, threshold)

    ensure_dir(output_dir)
    pd.DataFrame(search.search_rows).to_csv(output_dir / "pen_search.csv", index=False)
    pd.DataFrame(change_rows).to_csv(output_dir / "detected_change_points.csv", index=False)
    np.savetxt(
        output_dir / "window_probabilities.csv",
        np.column_stack([test["series_ids"], test["centers"], test["y"], probs, (probs >= threshold).astype(int)]),
        delimiter=",",
        header="series_id,center_idx,true_label,probability,pred_label",
        comments="",
    )
    save_localization_rows(loc_rows, output_dir / "localization.csv")
    plot_probabilities(test, probs, threshold, output_dir / "prediction_plot.png", title="PELT")
    return {
        **det,
        **loc,
        "threshold": threshold,
        "best_pen": best_pen,
        "n_test_windows": int(test["x"].shape[0]),
        "n_test_positive": int(np.sum(test["y"])),
    }


def run_ewsnet_model(dataset_dir: Path, config: SuiteConfig, output_dir: Path) -> dict[str, float]:
    train = dict(np.load(dataset_dir / "train_windows.npz", allow_pickle=True))
    val = dict(np.load(dataset_dir / "val_windows.npz", allow_pickle=True))
    test = dict(np.load(dataset_dir / "test_windows.npz", allow_pickle=True))

    model, artifacts = train_binary_ewsnet(
        train_windows=train["x"],
        train_labels=train["y"],
        val_windows=val["x"],
        val_labels=val["y"],
        output_dir=output_dir,
        config=EWSNetTrainConfig(
            reduce_mode=config.ewsnet_reduce_mode,
            learning_rate=config.ewsnet_learning_rate,
            batch_size=config.ewsnet_batch_size,
            max_epochs=config.ewsnet_max_epochs,
            patience=config.ewsnet_patience,
            freeze_feature_extractor=config.ewsnet_freeze_feature_extractor,
            seed=config.seed,
        ),
    )
    val_probs = predict_binary_ewsnet(model, val["x"], reduce_mode=config.ewsnet_reduce_mode, batch_size=config.ewsnet_batch_size)
    threshold = best_threshold(val["y"], val_probs)
    probs = predict_binary_ewsnet(model, test["x"], reduce_mode=config.ewsnet_reduce_mode, batch_size=config.ewsnet_batch_size)
    det = compute_sequence_metrics(test["y"], probs, threshold)
    loc, loc_rows = localization_metrics(test, probs, threshold)

    ensure_dir(output_dir)
    pd.DataFrame(artifacts.history_rows).to_csv(output_dir / "train_log.csv", index=False)
    (output_dir / "config.json").write_text(json.dumps(asdict(artifacts), default=str, indent=2), encoding="utf-8")
    np.savetxt(
        output_dir / "window_probabilities.csv",
        np.column_stack([test["series_ids"], test["centers"], test["y"], probs, (probs >= threshold).astype(int)]),
        delimiter=",",
        header="series_id,center_idx,true_label,probability,pred_label",
        comments="",
    )
    save_localization_rows(loc_rows, output_dir / "localization.csv")

    unique_series = np.unique(test["series_ids"])
    if unique_series.size > 0:
        first_series = int(unique_series[0])
        mask = test["series_ids"] == first_series
        plot_ewsnet_probabilities(
            centers=test["centers"][mask],
            labels=test["y"][mask],
            probs=probs[mask],
            threshold=threshold,
            event_step=int(test["event_steps"][mask][0]),
            output_path=output_dir / "prediction_plot.png",
            title="EWSNet",
        )
    return {
        **det,
        **loc,
        "threshold": float(threshold),
        "n_test_windows": int(test["x"].shape[0]),
        "n_test_positive": int(np.sum(test["y"])),
    }


def summarize_model_plot(summary_df: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for model_name in sorted(summary_df["model"].unique()):
        sub = summary_df[summary_df["model"] == model_name]
        axes[0].plot(range(sub.shape[0]), sub["auroc"], marker="o", label=model_name)
        axes[1].plot(range(sub.shape[0]), sub["auprc"], marker="o", label=model_name)
        axes[2].plot(range(sub.shape[0]), sub["event_mae"], marker="o", label=model_name)
    axes[0].set_title("AUROC")
    axes[1].set_title("AUPRC")
    axes[2].set_title("Event MAE")
    for ax in axes:
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main() -> None:
    config, dataset_filter, noise_override, run_name, selected_models, dataset_sigma_pairs = parse_args()
    seed_everything(config.seed)
    set_torch_seed(config.seed)
    device = torch.device("cpu")
    run_root = ensure_dir(ROOT / "results" / (run_name or timestamp()))
    data_root = ensure_dir(run_root / "data")
    results_root = ensure_dir(run_root / "results")
    pipeline = make_pipeline(config)

    dataset_builders: dict[str, Callable[[SuiteConfig], tuple[object, object, object]]] = {
        "main_colored_single_event": build_main_batches,
        "tilted_bistable": lambda cfg: build_transfer_batches(cfg, "tilted_bistable"),
        "bistable_2d_nongrad_light": lambda cfg: build_transfer_batches(cfg, "bistable_2d_nongrad_light"),
    }
    if dataset_filter is not None:
        dataset_builders = {k: v for k, v in dataset_builders.items() if k in set(dataset_filter)}
    if dataset_sigma_pairs is not None:
        dataset_builders = {k: v for k, v in dataset_builders.items() if k in dataset_sigma_pairs}
    selected_sigmas = noise_override if noise_override is not None else config.noise_sigmas

    summary_rows: list[dict[str, object]] = []

    for dataset_idx, (dataset_name, builder) in enumerate(dataset_builders.items()):
        base_train, base_val, base_test = builder(config)
        active_sigmas = selected_sigmas
        if dataset_sigma_pairs is not None:
            active_sigmas = tuple(s for s in selected_sigmas if float(s) in dataset_sigma_pairs.get(dataset_name, set()))
        for sigma_idx, sigma in enumerate(active_sigmas):
            dataset_dir = ensure_dir(data_root / dataset_name / f"sigma_{sigma:.2f}")
            train_batch = add_noise_to_batch(base_train, noise_type="colored", sigma=float(sigma), seed=config.seed + 1000 + dataset_idx * 100 + sigma_idx)
            val_batch = add_noise_to_batch(base_val, noise_type="colored", sigma=float(sigma), seed=config.seed + 1100 + dataset_idx * 100 + sigma_idx)
            test_batch = add_noise_to_batch(base_test, noise_type="colored", sigma=float(sigma), seed=config.seed + 1200 + dataset_idx * 100 + sigma_idx)

            save_raw_split(train_batch, "train", dataset_dir)
            save_raw_split(val_batch, "val", dataset_dir)
            save_raw_split(test_batch, "test", dataset_dir)

            train_values, train_events, train_dts = batch_to_arrays(train_batch)
            val_values, val_events, val_dts = batch_to_arrays(val_batch)
            test_values, test_events, test_dts = batch_to_arrays(test_batch)
            train_values, [val_values, test_values] = normalize_splits(train_values, [val_values, test_values])
            save_window_split(make_window_dataset(train_values, train_events, train_dts, config, balance=True), "train", dataset_dir)
            save_window_split(make_window_dataset(val_values, val_events, val_dts, config, balance=True), "val", dataset_dir)
            save_window_split(make_window_dataset(test_values, test_events, test_dts, config, balance=False), "test", dataset_dir)

            rc_dir = ensure_dir(results_root / dataset_name / f"sigma_{sigma:.2f}")
            if "raw_rc" in selected_models:
                raw_rc_metrics = run_batch_classification_experiment(
                    train_batch=train_batch,
                    test_batch=test_batch,
                    config=BatchRCTPDConfig(pipeline=pipeline, event_source="response_steps", test_stride=1, output_dir=str(rc_dir / "raw_rc")),
                    family="delta_wout",
                )
                summary_rows.append(
                    {
                        "dataset_name": dataset_name,
                        "noise_sigma": float(sigma),
                        "model": "raw_rc",
                        "auroc": raw_rc_metrics.get("test_auroc"),
                        "auprc": raw_rc_metrics.get("test_auprc"),
                        "precision": raw_rc_metrics.get("test_precision_at_0_5"),
                        "recall": raw_rc_metrics.get("test_recall_at_0_5"),
                        "f1": raw_rc_metrics.get("test_f1_at_0_5"),
                        "accuracy": np.nan,
                        "event_mae": raw_rc_metrics.get("test_event_mae"),
                        "event_rmse": raw_rc_metrics.get("test_event_rmse"),
                        "first_alarm_mae": raw_rc_metrics.get("test_first_alarm_mae_at_0_5"),
                        "first_alarm_signed_error": raw_rc_metrics.get("test_first_alarm_signed_error_at_0_5"),
                    }
                )

            if "raw_rc_predict" in selected_models:
                raw_pred_metrics = run_prediction_augmented_rctpd_experiment(
                    train_batch=train_batch,
                    test_batch=test_batch,
                    config=PredictionAugmentedRCTPDConfig(
                        batch=BatchRCTPDConfig(pipeline=pipeline, event_source="response_steps", test_stride=1, output_dir=str(rc_dir / "raw_rc_predict")),
                        prediction_fraction=config.rc_prediction_fraction_raw,
                    ),
                )
                summary_rows.append(
                    {
                        "dataset_name": dataset_name,
                        "noise_sigma": float(sigma),
                        "model": "raw_rc_predict",
                        "auroc": raw_pred_metrics.get("test_auroc"),
                        "auprc": raw_pred_metrics.get("test_auprc"),
                        "precision": raw_pred_metrics.get("test_precision_at_0_5"),
                        "recall": raw_pred_metrics.get("test_recall_at_0_5"),
                        "f1": raw_pred_metrics.get("test_f1_at_0_5"),
                        "accuracy": np.nan,
                        "event_mae": raw_pred_metrics.get("test_event_mae"),
                        "event_rmse": raw_pred_metrics.get("test_event_rmse"),
                        "first_alarm_mae": raw_pred_metrics.get("test_first_alarm_mae_at_0_5"),
                        "first_alarm_signed_error": raw_pred_metrics.get("test_first_alarm_signed_error_at_0_5"),
                    }
                )

            if "slow_sep_predict_rc" in selected_models:
                alpha_result = search_ema_alpha(train_batch, alpha_search_config(config))
                best_alpha = float(alpha_result.best_alpha)
                slow_train = transform_batch_to_slow(train_batch, alpha=best_alpha)
                slow_test = transform_batch_to_slow(test_batch, alpha=best_alpha)
                slow_pred_metrics = run_prediction_augmented_rctpd_experiment(
                    train_batch=slow_train,
                    test_batch=slow_test,
                    config=PredictionAugmentedRCTPDConfig(
                        batch=BatchRCTPDConfig(pipeline=pipeline, event_source="response_steps", test_stride=1, output_dir=str(rc_dir / "slow_sep_predict_rc")),
                        prediction_fraction=config.rc_prediction_fraction_slow,
                    ),
                )
                summary_rows.append(
                    {
                        "dataset_name": dataset_name,
                        "noise_sigma": float(sigma),
                        "model": "slow_sep_predict_rc",
                        "auroc": slow_pred_metrics.get("test_auroc"),
                        "auprc": slow_pred_metrics.get("test_auprc"),
                        "precision": slow_pred_metrics.get("test_precision_at_0_5"),
                        "recall": slow_pred_metrics.get("test_recall_at_0_5"),
                        "f1": slow_pred_metrics.get("test_f1_at_0_5"),
                        "accuracy": np.nan,
                        "event_mae": slow_pred_metrics.get("test_event_mae"),
                        "event_rmse": slow_pred_metrics.get("test_event_rmse"),
                        "first_alarm_mae": slow_pred_metrics.get("test_first_alarm_mae_at_0_5"),
                        "first_alarm_signed_error": slow_pred_metrics.get("test_first_alarm_signed_error_at_0_5"),
                    }
                )

            for model_name in [m for m in ["rnn", "lstm"] if m in selected_models]:
                metrics = run_torch_model(model_name, dataset_dir, config, device)
                summary_rows.append(
                    {
                        "dataset_name": dataset_name,
                        "noise_sigma": float(sigma),
                        "model": model_name,
                        "auroc": metrics.get("auroc"),
                        "auprc": metrics.get("auprc"),
                        "precision": metrics.get("precision"),
                        "recall": metrics.get("recall"),
                        "f1": metrics.get("f1"),
                        "accuracy": metrics.get("accuracy"),
                        "event_mae": metrics.get("event_mae"),
                        "event_rmse": metrics.get("event_rmse"),
                        "first_alarm_mae": metrics.get("first_alarm_mae"),
                        "first_alarm_signed_error": metrics.get("first_alarm_signed_error"),
                    }
                )

            if "pelt" in selected_models:
                metrics = run_pelt_model(dataset_dir, config, rc_dir / "pelt")
                summary_rows.append(
                    {
                        "dataset_name": dataset_name,
                        "noise_sigma": float(sigma),
                        "model": "pelt",
                        "auroc": metrics.get("auroc"),
                        "auprc": metrics.get("auprc"),
                        "precision": metrics.get("precision"),
                        "recall": metrics.get("recall"),
                        "f1": metrics.get("f1"),
                        "accuracy": metrics.get("accuracy"),
                        "event_mae": metrics.get("event_mae"),
                        "event_rmse": metrics.get("event_rmse"),
                        "first_alarm_mae": metrics.get("first_alarm_mae"),
                        "first_alarm_signed_error": metrics.get("first_alarm_signed_error"),
                    }
                )

            if "ewsnet" in selected_models:
                metrics = run_ewsnet_model(dataset_dir, config, rc_dir / "ewsnet")
                summary_rows.append(
                    {
                        "dataset_name": dataset_name,
                        "noise_sigma": float(sigma),
                        "model": "ewsnet",
                        "auroc": metrics.get("auroc"),
                        "auprc": metrics.get("auprc"),
                        "precision": metrics.get("precision"),
                        "recall": metrics.get("recall"),
                        "f1": metrics.get("f1"),
                        "accuracy": metrics.get("accuracy"),
                        "event_mae": metrics.get("event_mae"),
                        "event_rmse": metrics.get("event_rmse"),
                        "first_alarm_mae": metrics.get("first_alarm_mae"),
                        "first_alarm_signed_error": metrics.get("first_alarm_signed_error"),
                    }
                )

    summary_df = pd.DataFrame(summary_rows).sort_values(["dataset_name", "noise_sigma", "model"]).reset_index(drop=True)
    summary_csv = run_root / "summary.csv"
    summary_json = run_root / "summary.json"
    summary_df.to_csv(summary_csv, index=False)
    summary_json.write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")

    model_means = summary_df.groupby(["dataset_name", "model"], as_index=False)[["auroc", "auprc", "precision", "recall", "f1", "accuracy", "event_mae", "event_rmse", "first_alarm_mae"]].mean()
    model_means_csv = run_root / "model_means.csv"
    model_means.to_csv(model_means_csv, index=False)

    summarize_model_plot(summary_df, run_root / "overview.png")
    readme_lines = [
        f"run_dir={run_root}",
        "datasets=main_colored_single_event, tilted_bistable, bistable_2d_nongrad_light",
        "noise_sigmas=" + ",".join(str(v) for v in selected_sigmas),
        "dataset_sigma_pairs=" + (json.dumps({k: sorted(v) for k, v in (dataset_sigma_pairs or {}).items()}) if dataset_sigma_pairs else ""),
        "models=" + ", ".join(selected_models),
        f"summary_csv={summary_csv}",
        f"model_means_csv={model_means_csv}",
    ]
    (run_root / "README.txt").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")
    print(json.dumps({"run_dir": str(run_root), "summary_csv": str(summary_csv), "model_means_csv": str(model_means_csv)}, indent=2))


if __name__ == "__main__":
    main()
