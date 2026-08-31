from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data_schema import TimeSeriesSample


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_event_score_plot(
    sample: TimeSeriesSample,
    score_indices: np.ndarray,
    score_values: np.ndarray,
    predicted_steps: np.ndarray,
    true_steps: tuple[int, ...],
    output_path: str | Path,
    title: str,
) -> str:
    output_path = str(output_path)
    t = sample.time
    y = sample.values[:, 0]

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    axes[0].plot(t, y, lw=1.3, color="black", label="signal[ch0]")
    for i, step in enumerate(true_steps):
        axes[0].axvline(step * sample.dt, color="tab:green", linestyle="--", linewidth=1.1,
                        label="true event" if i == 0 else None)
    for i, step in enumerate(predicted_steps):
        axes[0].axvline(step * sample.dt, color="tab:red", linestyle="-.", linewidth=1.1,
                        label="pred event" if i == 0 else None)
    axes[0].set_ylabel("signal")
    axes[0].set_title(title)
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(loc="best")

    axes[1].plot(score_indices * sample.dt, score_values, lw=1.5, color="tab:blue", label="risk / score curve")
    for i, step in enumerate(true_steps):
        axes[1].axvline(step * sample.dt, color="tab:green", linestyle="--", linewidth=1.1,
                        label="true event" if i == 0 else None)
    for i, step in enumerate(predicted_steps):
        axes[1].axvline(step * sample.dt, color="tab:red", linestyle="-.", linewidth=1.1,
                        label="pred event" if i == 0 else None)
    axes[1].set_xlabel("time")
    axes[1].set_ylabel("score")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(loc="best")

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def save_roc_pr_plots(
    y_true: np.ndarray,
    y_score: np.ndarray,
    roc_curve_xy: tuple[np.ndarray, np.ndarray],
    pr_curve_xy: tuple[np.ndarray, np.ndarray],
    output_dir: str | Path,
) -> dict[str, str]:
    output_dir = ensure_dir(output_dir)
    out: dict[str, str] = {}

    fpr, tpr = roc_curve_xy
    fig = plt.figure(figsize=(5.5, 5.0))
    ax = fig.add_subplot(111)
    ax.plot([0, 1], [0, 1], "--", lw=1.0, alpha=0.8)
    ax.plot(fpr, tpr, lw=1.6)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.grid(True, alpha=0.25)
    roc_path = str(output_dir / "roc_curve.png")
    fig.tight_layout()
    fig.savefig(roc_path, dpi=160)
    plt.close(fig)
    out["roc_curve_png"] = roc_path

    precision, recall = pr_curve_xy
    fig = plt.figure(figsize=(5.5, 5.0))
    ax = fig.add_subplot(111)
    ax.plot(recall, precision, lw=1.6)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    ax.grid(True, alpha=0.25)
    pr_path = str(output_dir / "pr_curve.png")
    fig.tight_layout()
    fig.savefig(pr_path, dpi=160)
    plt.close(fig)
    out["pr_curve_png"] = pr_path

    # Save score histogram for quick class separability inspection.
    fig = plt.figure(figsize=(7.0, 4.5))
    ax = fig.add_subplot(111)
    ax.hist(y_score[y_true == 0], bins=30, alpha=0.65, label="negative")
    ax.hist(y_score[y_true == 1], bins=30, alpha=0.65, label="positive")
    ax.set_xlabel("score")
    ax.set_ylabel("count")
    ax.set_title("Score Distribution")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    hist_path = str(output_dir / "score_histogram.png")
    fig.tight_layout()
    fig.savefig(hist_path, dpi=160)
    plt.close(fig)
    out["score_histogram_png"] = hist_path

    return out


def save_alpha_search_plot(
    alphas: np.ndarray,
    scores: np.ndarray,
    best_alpha: float,
    output_path: str | Path,
    title: str = "Alpha Search",
) -> str:
    output_path = str(output_path)
    fig = plt.figure(figsize=(6.5, 4.5))
    ax = fig.add_subplot(111)
    ax.plot(alphas, scores, marker="o", lw=1.5)
    ax.axvline(best_alpha, color="tab:red", linestyle="--", linewidth=1.1, label=f"best={best_alpha:.4f}")
    ax.set_xscale("log")
    ax.set_xlabel("alpha / leak")
    ax.set_ylabel("score")
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def save_slow_overlay_plot(
    sample: TimeSeriesSample,
    slow_values: np.ndarray,
    output_path: str | Path,
    title: str = "Raw vs Slow",
) -> str:
    output_path = str(output_path)
    slow_values = np.asarray(slow_values, dtype=float)
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    t = sample.time
    axes[0].plot(t, sample.values[:, 0], color="black", lw=1.2, label="raw[ch0]")
    axes[0].plot(t, slow_values[:, 0], color="tab:orange", lw=1.4, label="slow[ch0]")
    for i, step in enumerate(sample.annotations.response_steps):
        axes[0].axvline(step * sample.dt, color="tab:green", linestyle="--", linewidth=1.0,
                        label="true event" if i == 0 else None)
    axes[0].set_ylabel("value")
    axes[0].set_title(title)
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(loc="best")

    resid = sample.values[:, 0] - slow_values[:, 0]
    axes[1].plot(t, resid, color="tab:blue", lw=1.2, label="residual[ch0]")
    for i, step in enumerate(sample.annotations.response_steps):
        axes[1].axvline(step * sample.dt, color="tab:green", linestyle="--", linewidth=1.0,
                        label="true event" if i == 0 else None)
    axes[1].set_xlabel("time")
    axes[1].set_ylabel("raw - slow")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(loc="best")

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def save_metric_comparison_plot(
    rows: list[dict[str, float | str]],
    output_path: str | Path,
    title: str = "Variant Comparison",
) -> str:
    output_path = str(output_path)
    names = [str(row["variant"]) for row in rows]
    mae = [float(row["test_event_mae"]) for row in rows]
    auroc = [float(row["test_auroc"]) for row in rows]
    auprc = [float(row["test_auprc"]) for row in rows]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    axes[0].bar(names, mae, color="tab:blue", alpha=0.8)
    axes[0].set_title("Test Event MAE")
    axes[0].grid(True, axis="y", alpha=0.25)

    axes[1].bar(names, auroc, color="tab:orange", alpha=0.8)
    axes[1].set_title("Test AUROC")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(True, axis="y", alpha=0.25)

    axes[2].bar(names, auprc, color="tab:green", alpha=0.8)
    axes[2].set_title("Test AUPRC")
    axes[2].set_ylim(0.0, 1.0)
    axes[2].grid(True, axis="y", alpha=0.25)

    for ax in axes:
        ax.tick_params(axis="x", rotation=18)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path
