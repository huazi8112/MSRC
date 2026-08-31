"""Legacy 20-year Greenland pseudo-label case (not used by the current paper).

The current high-resolution chronology experiments are exposed through
``exp_greenland_regularization``, ``exp_greenland_detection``,
``exp_greenland_pseudo_event``, ``exp_greenland_warning``, and
``exp_greenland_event_alignment``.  This module remains only to preserve the
original package's historical reproducibility path.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = (
    ROOT
    / "results"
    / "real_non_eeg_minimal"
    / "real_existing_split_rc_peaklinked_warning_do_20260421"
)
CASE_DIR = RUN_DIR / "case_study_exports_do_ice_core_series00_peaklinked"
TIMESERIES_PATH = CASE_DIR / "do_ice_core_no_noise_0.000_slow-fast_timeseries.csv"
META_PATH = CASE_DIR / "do_ice_core_no_noise_0.000_slow-fast_meta.csv"
METHOD_DIR = RUN_DIR / "results" / "do_ice_core" / "real" / "slow-fast"
WINDOW_PATH = METHOD_DIR / "window_probabilities.csv"
LOCALIZATION_PATH = METHOD_DIR / "localization.csv"

OUT_DIR = ROOT / "results" / "fig8_ice_core_case"
OUT_STEM = "fig_DO_early_warning_causal_threshold"
REPORTED_DATA_PATH = (
    ROOT
    / "results"
    / "reported"
    / "figure8_ice_core_case"
    / "figure8_data.csv"
)


def numeric_series(df: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(df[column], errors="coerce") if column in df else pd.Series(dtype=float)


def scalar(row: pd.Series, column: str) -> float:
    if column not in row:
        return math.nan
    return float(pd.to_numeric(pd.Series([row[column]]), errors="coerce").iloc[0])


def causal_mean(values: np.ndarray, window: int = 3) -> np.ndarray:
    """Trailing mean for display only; it never uses future score values."""
    out = np.full(values.shape, np.nan, dtype=float)
    for i in range(values.size):
        start = max(0, i - window + 1)
        hist = values[start : i + 1]
        hist = hist[np.isfinite(hist)]
        if hist.size:
            out[i] = float(np.mean(hist))
    return out


def find_local_peak(rel_time: np.ndarray, score: np.ndarray, near_left: float = -20, near_right: float = 35) -> int | None:
    mask = np.isfinite(rel_time) & np.isfinite(score) & (rel_time >= near_left) & (rel_time <= near_right)
    idx = np.flatnonzero(mask)
    if idx.size < 3:
        return None
    local_scores = score[idx]
    peak_idx = idx[int(np.nanargmax(local_scores))]
    # Mark only if the peak is visibly above the local median; otherwise use
    # a background cue instead of forcing a peak narrative.
    if score[peak_idx] < np.nanmedian(local_scores) + 0.05:
        return None
    return int(peak_idx)


def plot_reported_case(data_path: Path, output_dir: Path) -> None:
    frame = pd.read_csv(data_path)
    required = {"relative_time", "raw", "slow", "fast", "score", "alarm_t", "tp"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{data_path} is missing columns: {missing}")

    for column in required:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    relative_time = frame["relative_time"].to_numpy(dtype=float)
    alarm_t = float(frame["alarm_t"].dropna().iloc[0])
    tipping_t = float(frame["tp"].dropna().iloc[0])
    alarm_relative = alarm_t - tipping_t
    lead = tipping_t - alarm_t

    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(8.2, 5.8),
        sharex=True,
        gridspec_kw={"height_ratios": [1.7, 1.0], "hspace": 0.16},
    )
    colors = {
        "slow": "#BD8297",
        "raw": "#8FA3B8",
        "fast": "#C8D5E0",
        "score": "#40566B",
        "warning": "#B25D47",
        "event": "#333333",
    }

    axes[0].plot(relative_time, frame["fast"], color=colors["fast"], lw=1.0, label="fast")
    axes[0].plot(relative_time, frame["raw"], color=colors["raw"], lw=1.2, label="raw")
    axes[0].plot(relative_time, frame["slow"], color=colors["slow"], lw=1.6, label="slow")
    axes[0].set_ylabel("Signal")
    axes[0].set_title(f"Greenland ice-core warning case (lead = {lead:.0f})", loc="left", fontweight="bold")
    axes[0].legend(frameon=False, ncol=3, loc="upper right")

    score_mask = frame["score"].notna()
    axes[1].plot(
        relative_time[score_mask],
        frame.loc[score_mask, "score"],
        color=colors["score"],
        lw=1.4,
        marker="o",
        ms=2.8,
    )
    axes[1].set_ylabel("MSRC risk score")
    axes[1].set_xlabel("Time relative to labeled tipping point")

    for axis in axes:
        axis.axvline(alarm_relative, color=colors["warning"], lw=1.2, ls=(0, (5, 3)), label="warning time")
        axis.axvline(0.0, color=colors["event"], lw=1.2, label="labeled tipping point")
        axis.grid(axis="y", color="#EAEAEA", lw=0.6)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    axes[1].legend(frameon=False, ncol=2, loc="upper right")

    stem = output_dir / "fig8_ice_core_case_reproduced"
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem.with_suffix('.png')}")
    print(f"Saved {stem.with_suffix('.pdf')}")
    print(f"Saved {stem.with_suffix('.svg')}")


def main_from_raw_run() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    ts = pd.read_csv(TIMESERIES_PATH)
    meta = pd.read_csv(META_PATH).iloc[0]
    loc = pd.read_csv(LOCALIZATION_PATH)
    loc_row = loc.loc[loc["series_id"].astype(int) == 0].iloc[0]
    windows_all = pd.read_csv(WINDOW_PATH)
    windows = windows_all.loc[windows_all["series_id"].astype(int) == 0].copy()

    for column in ["time", "signal_raw", "signal_slow", "signal_fast", "score"]:
        ts[column] = numeric_series(ts, column)
    for column in [
        "available_t",
        "slow_fast_probability",
        "warning_probability",
        "slow_gate_pass",
        "rolling_warning_state",
    ]:
        if column in windows:
            windows[column] = pd.to_numeric(windows[column], errors="coerce")

    tp = scalar(loc_row, "true_event_step")
    alarm_t = scalar(loc_row, "rolling_warning_available_t")
    if not np.isfinite(alarm_t):
        alarm_t = scalar(meta, "earliest_warning_t")
    if not np.isfinite(alarm_t):
        alarm_t = scalar(meta, "raw_warning_t")
    alarm_t_raw = scalar(meta, "raw_warning_t")
    lead = tp - alarm_t if np.isfinite(tp) and np.isfinite(alarm_t) else math.nan
    t_w = scalar(meta, "warning_rule_max_lead")
    if not np.isfinite(t_w):
        t_w = 10.0

    # The saved files contain a gate column and a generic rolling state, but no
    # explicit candidate/confirmed/episode readout fields for this case.
    names = set(windows.columns)
    candidate_cols = [c for c in names if "candidate" in c.lower()]
    confirmed_cols = [c for c in names if "confirmed" in c.lower()]
    episode_cols = [c for c in names if "episode" in c.lower()]
    has_alarm_state_sequences = bool(candidate_cols or confirmed_cols or episode_cols)
    if not has_alarm_state_sequences:
        print("alarm state variables not found; only saved alarm_t will be plotted.")

    gate_found = "slow_gate_pass" in windows.columns
    print(f"startup protection / gate condition found: {gate_found}")
    if gate_found:
        print("gate condition column: slow_gate_pass")

    rel_ts = ts["time"].to_numpy(dtype=float) - tp
    raw = ts["signal_raw"].to_numpy(dtype=float)
    slow = ts["signal_slow"].to_numpy(dtype=float)
    fast = ts["signal_fast"].to_numpy(dtype=float)

    score_time = windows["available_t"].to_numpy(dtype=float)
    score_rel = score_time - tp
    score = windows["slow_fast_probability"].to_numpy(dtype=float)
    if "warning_probability" in windows and np.isfinite(windows["warning_probability"].to_numpy(dtype=float)).any():
        smoothed_score = windows["warning_probability"].to_numpy(dtype=float)
        smooth_label = "Causal-smoothed score"
        smoothed_source = "existing warning_probability"
    else:
        smoothed_score = causal_mean(score, window=3)
        smooth_label = "Causal-smoothed score (visualization only)"
        smoothed_source = "causal rolling mean, visualization only"

    candidate_alarm = np.full(score.shape, np.nan, dtype=float)
    confirmed_alarm = np.full(score.shape, np.nan, dtype=float)
    if candidate_cols:
        candidate_alarm = pd.to_numeric(windows[candidate_cols[0]], errors="coerce").to_numpy(dtype=float)
    if confirmed_cols:
        confirmed_alarm = pd.to_numeric(windows[confirmed_cols[0]], errors="coerce").to_numpy(dtype=float)

    # CSV export: one row per local signal time step; score rows are populated
    # at the causal available time.
    export = pd.DataFrame(
        {
            "relative_time": rel_ts,
            "raw": raw,
            "slow": slow,
            "fast": fast,
            "score": np.nan,
            "smoothed_score": np.nan,
            "candidate_alarm": np.nan,
            "confirmed_alarm": np.nan,
            "alarm_t": alarm_t,
            "alarm_t_raw": alarm_t_raw,
            "tp": tp,
        }
    )
    rel_to_idx = {float(r): i for i, r in enumerate(export["relative_time"].to_numpy(dtype=float))}
    for rt, s, sm, cand, conf in zip(score_rel, score, smoothed_score, candidate_alarm, confirmed_alarm):
        idx = rel_to_idx.get(float(rt))
        if idx is not None:
            export.loc[idx, ["score", "smoothed_score", "candidate_alarm", "confirmed_alarm"]] = [s, sm, cand, conf]
    data_path = OUT_DIR / f"{OUT_STEM}_data.csv"
    export.to_csv(data_path, index=False)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.linewidth": 0.8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "svg.fonttype": "none",
        }
    )

    col_raw = "#8FA3B8"
    col_slow = "#A65F73"
    col_fast = "#B7C7D6"
    col_score_raw = "#AEBBC8"
    col_score = "#40566B"
    col_warn = "#A6533F"
    col_true = "#111111"
    col_window = "#D9D9D9"
    col_elevated = "#E8EDF1"

    local_left, local_right = -40.0, 30.0
    alarm_rel = alarm_t - tp
    alarm_raw_rel = alarm_t_raw - tp if np.isfinite(alarm_t_raw) else math.nan

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(7.2, 7.0),
        sharex=True,
        gridspec_kw={"height_ratios": [1.18, 1.0, 0.72], "hspace": 0.22},
    )

    for ax in axes:
        ax.axvspan(-t_w, 0, color=col_window, alpha=0.28, lw=0, label="Valid warning window")
        ax.axvline(0, color=col_true, lw=1.0, label="True tipping point")
        if np.isfinite(alarm_rel):
            ax.axvline(alarm_rel, color=col_warn, lw=1.0, ls=(0, (5, 3)), label="Saved warning time")
        ax.set_xlim(local_left, local_right)
        ax.grid(axis="y", color="#ECECEC", lw=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Panel A: local signal context.
    ax = axes[0]
    local_mask = (rel_ts >= local_left) & (rel_ts <= local_right)
    ax.plot(rel_ts[local_mask], raw[local_mask], color=col_raw, lw=0.9, alpha=0.75, label="Raw signal")
    ax.plot(rel_ts[local_mask], slow[local_mask], color=col_slow, lw=1.35, alpha=0.96, label="Slow component")
    ax.plot(rel_ts[local_mask], fast[local_mask], color=col_fast, lw=0.75, alpha=0.28, label="Fast component")
    if np.isfinite(lead):
        y0, y1 = ax.get_ylim()
        y_arrow = y0 + 0.12 * (y1 - y0)
        ax.annotate("", xy=(alarm_rel, y_arrow), xytext=(0, y_arrow), arrowprops=dict(arrowstyle="<->", color=col_warn, lw=0.8))
        ax.text(alarm_rel / 2, y_arrow, f"Lead = {lead:.0f} steps", color=col_warn, ha="center", va="bottom", fontsize=8)
    ax.set_title("A  Local signal context", loc="left", fontweight="bold")
    ax.set_ylabel("Signal")
    ax.legend(loc="upper left", ncol=3, frameon=True, framealpha=0.9, edgecolor="none")

    # Panel B: MSRC risk response only.
    ax = axes[1]
    score_mask = (score_rel >= local_left) & (score_rel <= local_right)
    peak_idx = find_local_peak(score_rel, smoothed_score)
    if peak_idx is None:
        ax.axvspan(-8, 24, color=col_elevated, alpha=0.45, lw=0, label="Elevated risk response")
    ax.plot(score_rel[score_mask], score[score_mask], color=col_score_raw, lw=0.85, alpha=0.82, marker="o", ms=3.0, label=r"MSRC risk score $s_i$")
    ax.plot(score_rel[score_mask], smoothed_score[score_mask], color=col_score, lw=1.55, marker="o", ms=3.2, label=smooth_label)
    if peak_idx is not None and local_left <= score_rel[peak_idx] <= local_right:
        ax.scatter([score_rel[peak_idx]], [smoothed_score[peak_idx]], s=54, facecolor="white", edgecolor=col_score, lw=1.2, zorder=5, label="Local response peak")
        ax.annotate("local response peak", xy=(score_rel[peak_idx], smoothed_score[peak_idx]), xytext=(score_rel[peak_idx] - 26, smoothed_score[peak_idx] + 0.065),
                    arrowprops=dict(arrowstyle="->", color=col_score, lw=0.75), color=col_score, fontsize=8)
    ax.set_title("B  MSRC risk response", loc="left", fontweight="bold")
    ax.set_ylabel("Risk score")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.9, edgecolor="none")

    # Panel C: saved causal alarm readout.
    ax = axes[2]
    ax.set_title("C  Causal alarm readout", loc="left", fontweight="bold")
    ax.set_ylim(-0.35, 1.35)
    ax.set_yticks([0.25, 0.85])
    ax.set_yticklabels(["saved alarm", "alarm states"])
    if has_alarm_state_sequences:
        if candidate_cols:
            cand_rel = score_rel[np.isfinite(candidate_alarm) & (candidate_alarm > 0)]
            cand_rel = cand_rel[(cand_rel >= local_left) & (cand_rel <= local_right)]
            ax.vlines(cand_rel, 0.65, 1.05, color=col_score_raw, lw=1.1, label="Candidate alarms")
        if confirmed_cols:
            conf_rel = score_rel[np.isfinite(confirmed_alarm) & (confirmed_alarm > 0)]
            conf_rel = conf_rel[(conf_rel >= local_left) & (conf_rel <= local_right)]
            ax.hlines(np.full(conf_rel.shape, 0.85), conf_rel - 1.8, conf_rel + 1.8, color=col_warn, lw=3.0, label="Confirmed alarm")
    else:
        ax.text(-37, 0.92, "alarm state variables not found", color="#666666", fontsize=8)
        ax.text(-37, 0.70, "saved causal alarm output", color=col_warn, fontsize=9)

    if np.isfinite(alarm_raw_rel) and np.isfinite(alarm_rel) and abs(alarm_raw_rel - alarm_rel) > 1e-6:
        ax.scatter([alarm_raw_rel], [0.25], marker="o", s=42, facecolor="white", edgecolor=col_warn, lw=1.1, label="Raw alarm")
    if np.isfinite(alarm_rel):
        ax.scatter([alarm_rel], [0.25], marker="^", s=72, color=col_warn, edgecolor="white", lw=0.7, zorder=6, label="First saved alarm")
        ax.annotate("first saved alarm", xy=(alarm_rel, 0.25), xytext=(alarm_rel + 4.0, 0.48),
                    arrowprops=dict(arrowstyle="->", color=col_warn, lw=0.75), color=col_warn, fontsize=8)
    ax.legend(loc="upper left", ncol=3, frameon=True, framealpha=0.9, edgecolor="none")
    ax.set_xlabel("Relative time (t - tp)")

    png_path = OUT_DIR / f"{OUT_STEM}.png"
    pdf_path = OUT_DIR / f"{OUT_STEM}.pdf"
    svg_path = OUT_DIR / f"{OUT_STEM}.svg"
    fig.savefig(png_path, dpi=600, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)

    print(f"warning_t / alarm_t: {alarm_t:.0f}")
    print(f"alarm_t_raw: {alarm_t_raw:.0f}" if np.isfinite(alarm_t_raw) else "alarm_t_raw: NA")
    print(f"true tipping point: {tp:.0f}")
    print(f"lead time: {lead:.0f} steps")
    print(f"valid warning window T_w: {t_w:.0f} steps")
    print(f"smoothed score source: {smoothed_source}")
    print(f"saved alarm inside valid warning window: {bool(np.isfinite(lead) and 0 < lead <= t_w)}")
    print("saved figure paths:")
    print(f"  {png_path}")
    print(f"  {pdf_path}")
    print(f"  {svg_path}")
    print(f"  {data_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce the Greenland ice-core warning case from committed data."
    )
    parser.add_argument("--data", type=Path, default=REPORTED_DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument(
        "--from-raw-run",
        action="store_true",
        help="Use the complete raw experiment output layout instead of the committed Figure 8 table.",
    )
    args = parser.parse_args()
    if args.from_raw_run:
        main_from_raw_run()
    else:
        plot_reported_case(args.data, args.output_dir)


if __name__ == "__main__":
    main()
