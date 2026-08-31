from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def _require_ruptures():
    try:
        import ruptures as rpt  # type: ignore
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "ruptures is required for the PELT baseline. Install it with: pip install ruptures"
        ) from exc
    return rpt


def _to_2d_signal(signal: np.ndarray | Sequence[float] | Sequence[Sequence[float]]) -> np.ndarray:
    x = np.asarray(signal, dtype=float)
    if x.ndim == 1:
        return x[:, None]
    if x.ndim == 2:
        return x
    raise ValueError(f"signal must have shape [T] or [T, D], got {x.shape}")


def _sanitize_change_points(bkps: Sequence[int], length: int) -> list[int]:
    valid = sorted({int(bkp) for bkp in bkps if 0 < int(bkp) < int(length)})
    return valid


def bkps_to_binary(length: int, bkps: Sequence[int], *, include_last_endpoint: bool = False) -> np.ndarray:
    """Convert changepoints to a per-timestep binary sequence.

    Parameters
    ----------
    length:
        Sequence length T.
    bkps:
        Change-point positions. By default, the final endpoint T is ignored.
    include_last_endpoint:
        Whether to mark the final endpoint if present.
    """
    y = np.zeros(int(length), dtype=int)
    for bkp in bkps:
        idx = int(bkp)
        if idx == int(length) and not include_last_endpoint:
            continue
        if 0 <= idx < int(length):
            y[idx] = 1
    return y


def expand_binary_events(binary: np.ndarray, radius: int) -> np.ndarray:
    """Expand point predictions to a neighborhood of ones around each event."""
    x = np.asarray(binary, dtype=int).reshape(-1)
    r = max(int(radius), 0)
    if r == 0:
        return x.copy()
    out = np.zeros_like(x)
    points = np.flatnonzero(x == 1)
    for idx in points:
        lo = max(0, int(idx) - r)
        hi = min(x.shape[0], int(idx) + r + 1)
        out[lo:hi] = 1
    return out


def bkps_to_event_labels(
    length: int,
    bkps: Sequence[int],
    *,
    radius: int = 0,
    include_last_endpoint: bool = False,
) -> np.ndarray:
    """Convert changepoints to per-timestep labels and optionally thicken events."""
    point_labels = bkps_to_binary(length, bkps, include_last_endpoint=include_last_endpoint)
    return expand_binary_events(point_labels, radius=radius)


def run_pelt(
    signal: np.ndarray | Sequence[float] | Sequence[Sequence[float]],
    *,
    model: str = "l2",
    min_size: int = 5,
    jump: int = 1,
    pen: float = 10.0,
    event_radius: int = 0,
) -> dict[str, np.ndarray | list[int] | str | float | int]:
    """Run PELT changepoint detection with ruptures.

    Parameters
    ----------
    signal:
        Input time series with shape [T] or [T, D].
    model:
        Cost model used by ruptures. Supported here: "l2", "rbf", "l1".
    min_size:
        Minimum segment length.
    jump:
        Candidate changepoint step size. Larger values reduce computation.
    pen:
        Penalty term controlling the number of changepoints. Larger values usually produce fewer changepoints.
    event_radius:
        If > 0, also return a label sequence where a neighborhood around each predicted changepoint is set to 1.
    """
    if model not in {"l2", "rbf", "l1"}:
        raise ValueError(f"Unsupported model '{model}'. Expected one of: l2, rbf, l1.")

    rpt = _require_ruptures()
    x = _to_2d_signal(signal)
    algo = rpt.Pelt(model=model, min_size=int(min_size), jump=int(jump)).fit(x)
    bkps = [int(v) for v in algo.predict(pen=float(pen))]
    change_points = _sanitize_change_points(bkps, length=x.shape[0])
    pred_binary = bkps_to_binary(x.shape[0], bkps, include_last_endpoint=False)
    pred_event_labels = bkps_to_event_labels(
        x.shape[0],
        bkps,
        radius=int(event_radius),
        include_last_endpoint=False,
    )
    return {
        "bkps": bkps,
        "change_points": change_points,
        "pred_binary": pred_binary,
        "pred_event_labels": pred_event_labels,
        "model": model,
        "min_size": int(min_size),
        "jump": int(jump),
        "pen": float(pen),
        "event_radius": int(event_radius),
    }


@dataclass(frozen=True)
class PeltValidationResult:
    best_pen: float
    best_score: float
    metric_name: str
    search_rows: tuple[dict[str, float], ...]


def _metric_value(y_true: np.ndarray, y_pred: np.ndarray, metric: str) -> float:
    if metric == "f1":
        return float(f1_score(y_true, y_pred, zero_division=0))
    if metric == "precision":
        return float(precision_score(y_true, y_pred, zero_division=0))
    if metric == "recall":
        return float(recall_score(y_true, y_pred, zero_division=0))
    if metric == "accuracy":
        return float(accuracy_score(y_true, y_pred))
    raise ValueError(f"Unsupported metric '{metric}'.")


def select_best_pelt_pen(
    val_signals: Sequence[np.ndarray | Sequence[float] | Sequence[Sequence[float]]],
    val_true_bkps: Sequence[Sequence[int]],
    pen_grid: Sequence[float],
    *,
    model: str = "l2",
    min_size: int = 5,
    jump: int = 1,
    metric: str = "f1",
    event_radius: int = 0,
) -> PeltValidationResult:
    """Search the best PELT penalty on a validation set.

    The score is computed on per-timestep labels created from true/predicted changepoints.
    """
    if len(val_signals) != len(val_true_bkps):
        raise ValueError("val_signals and val_true_bkps must have the same length.")
    if not pen_grid:
        raise ValueError("pen_grid must not be empty.")

    rows: list[dict[str, float]] = []
    best_pen = float(pen_grid[0])
    best_score = -np.inf
    for pen in pen_grid:
        seq_scores: list[float] = []
        for signal, truth_bkps in zip(val_signals, val_true_bkps):
            x = _to_2d_signal(signal)
            pred = run_pelt(
                x,
                model=model,
                min_size=min_size,
                jump=jump,
                pen=float(pen),
                event_radius=event_radius,
            )
            y_pred = np.asarray(pred["pred_event_labels"], dtype=int)
            y_true = bkps_to_event_labels(
                x.shape[0],
                truth_bkps,
                radius=event_radius,
                include_last_endpoint=False,
            )
            seq_scores.append(_metric_value(y_true, y_pred, metric=metric))
        mean_score = float(np.mean(seq_scores)) if seq_scores else float("nan")
        row = {"pen": float(pen), f"mean_{metric}": mean_score}
        rows.append(row)
        if mean_score > best_score:
            best_score = mean_score
            best_pen = float(pen)
    return PeltValidationResult(
        best_pen=best_pen,
        best_score=float(best_score),
        metric_name=metric,
        search_rows=tuple(rows),
    )


def plot_pelt_result(
    signal: np.ndarray | Sequence[float] | Sequence[Sequence[float]],
    bkps: Sequence[int],
    *,
    output_path: str | Path | None = None,
    title: str = "PELT changepoint detection",
) -> None:
    """Plot a 1D view of the signal and detected changepoints."""
    x = _to_2d_signal(signal)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(np.arange(x.shape[0]), x[:, 0], color="black", lw=1.0, label="signal")
    for idx, bkp in enumerate(_sanitize_change_points(bkps, x.shape[0])):
        ax.axvline(bkp, color="tab:red", linestyle="--", alpha=0.9, label="bkp" if idx == 0 else None)
    ax.set_title(title)
    ax.set_xlabel("time index")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    if output_path is None:
        plt.show()
    else:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=160)
    plt.close(fig)


def _make_demo_signal(length: int = 300, seed: int = 0) -> tuple[np.ndarray, list[int]]:
    rng = np.random.default_rng(seed)
    x = np.zeros(length, dtype=float)
    x[:100] = rng.normal(loc=0.0, scale=0.4, size=100)
    x[100:180] = rng.normal(loc=2.0, scale=0.4, size=80)
    x[180:240] = rng.normal(loc=-1.0, scale=0.3, size=60)
    x[240:] = rng.normal(loc=1.2, scale=0.5, size=length - 240)
    true_bkps = [100, 180, 240]
    return x, true_bkps


def demo() -> None:
    """Minimal runnable example."""
    signal, true_bkps = _make_demo_signal()
    pen_result = select_best_pelt_pen(
        val_signals=[signal],
        val_true_bkps=[true_bkps],
        pen_grid=[2.0, 5.0, 8.0, 10.0, 15.0, 20.0],
        model="l2",
        min_size=5,
        jump=1,
        metric="f1",
        event_radius=3,
    )
    result = run_pelt(
        signal,
        model="l2",
        min_size=5,
        jump=1,
        pen=pen_result.best_pen,
        event_radius=3,
    )
    print("Best pen:", pen_result.best_pen)
    print("Detected breakpoints:", result["bkps"])
    plot_pelt_result(signal, result["bkps"], output_path=Path("baselines") / "pelt_demo.png")


if __name__ == "__main__":
    demo()
