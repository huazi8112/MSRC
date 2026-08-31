from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm


ROOT = Path(__file__).resolve().parents[1]
for item in [str(ROOT), str(ROOT)]:
    if item not in sys.path:
        sys.path.insert(0, item)

from core.pipeline import PipelineConfig, build_extractor  # noqa: E402


RUN_ROOT = (
    ROOT
    / "results"
    / "synthetic_noise010_020_030_raw_slowfast_predslow_20260414"
)
CASE_EXPORT_DIR = RUN_ROOT / "case_study_bundle" / "case_study_exports"
RESULTS_DIR = RUN_ROOT / "results"
OUT_DIR = ROOT / "results" / "fig5_synthetic_warning_case"
REPORTED_DATA_PATH = (
    ROOT
    / "results"
    / "reported"
    / "figure5_causal_early_warning"
    / "representative_case_data.csv"
)

FEATURE_ORDER = ["deltaW_norm", "fast_mae", "fast_z", "energy", "roughness", "spread"]
FEATURE_LABELS = {
    "deltaW_norm": "Slow \u0394W norm",
    "fast_mae": "Fast MAE",
    "fast_z": "Fast z",
    "energy": "Energy",
    "roughness": "Roughness",
    "spread": "Spread",
}
FEATURE_COLUMNS = {
    "deltaW_norm": "deltaW_norm",
    "fast_mae": "fast_mae",
    "fast_z": "fast_z",
    "energy": "fast_energy",
    "roughness": "fast_roughness",
    "spread": "fast_spread",
}
SOFT_DIVERGING = LinearSegmentedColormap.from_list(
    "soft_feature_evidence",
    ["#6F9FC5", "#FFFFFF", "#C9807B"],
)


@dataclass(frozen=True)
class CaseSpec:
    dataset: str
    system_label: str
    slug: str
    sigma: str
    noise_band: str

    @property
    def title(self) -> str:
        return f"{self.system_label}, noise = {self.sigma}"

    @property
    def file_stem(self) -> str:
        return f"synthetic_{self.slug}_{self.noise_band}_noise_alarm_evidence"


CASES = [
    CaseSpec("bistable_2d_nongrad_light", "2D bistable", "bistable_2d", "0.10", "low"),
    CaseSpec("bistable_2d_nongrad_light", "2D bistable", "bistable_2d", "0.20", "medium"),
    CaseSpec("bistable_2d_nongrad_light", "2D bistable", "bistable_2d", "0.30", "high"),
    CaseSpec("tilted_bistable", "Tilted bistable", "tilted_bistable", "0.10", "low"),
    CaseSpec("tilted_bistable", "Tilted bistable", "tilted_bistable", "0.20", "medium"),
    CaseSpec("tilted_bistable", "Tilted bistable", "tilted_bistable", "0.30", "high"),
]


def finite_float(value: object) -> float:
    out = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return float(out) if pd.notna(out) else math.nan


def fmt_num(value: float) -> str:
    if not np.isfinite(value):
        return "NA"
    if abs(value - round(value)) < 1e-8:
        return f"{int(round(value))}"
    return f"{value:.1f}"


def parse_first_channel(json_text: object) -> np.ndarray:
    arr = np.asarray(json.loads(str(json_text)), dtype=float)
    if arr.ndim == 1:
        return arr.astype(float)
    return arr[:, 0].astype(float)


def add_delta_w_norm(windows: pd.DataFrame, slow: np.ndarray) -> bool:
    if "deltaW_norm" in windows.columns:
        return True
    cfg = PipelineConfig(
        reservoir_units=60,
        spectral_radius=0.8,
        leak_rate=0.12,
        ridge=1e-5,
        warmup=5,
        seed=20260411,
        window_size=45,
        stride=8,
        forecast_horizon=1,
        n_estimators=80,
        random_state=20260411,
    )
    extractor = build_extractor(cfg)
    result = extractor.transform(slow[:, None], window_mode="real")
    norms = np.linalg.norm(result.delta_features, axis=1)
    lookup = {int(idx): float(norm) for idx, norm in zip(result.delta_end_indices, norms)}
    windows["deltaW_norm"] = [
        lookup.get(int(score_index), math.nan)
        for score_index in pd.to_numeric(windows["score_index"], errors="coerce").fillna(-1)
    ]
    return bool(np.isfinite(windows["deltaW_norm"].to_numpy(dtype=float)).any())


def load_case(spec: CaseSpec) -> dict[str, object]:
    prefix = f"{spec.dataset}_sigma_{spec.sigma}_slow-fast"
    ts = pd.read_csv(CASE_EXPORT_DIR / f"{prefix}_timeseries.csv")
    meta = pd.read_csv(CASE_EXPORT_DIR / f"{prefix}_meta.csv").iloc[0]
    pred_windows = pd.read_csv(CASE_EXPORT_DIR / f"{prefix}_prediction_slow_windows.csv")
    windows = pd.read_csv(RESULTS_DIR / spec.dataset / f"sigma_{spec.sigma}" / "slow-fast" / "window_probabilities.csv")
    windows = windows.loc[windows["series_id"].astype(int) == 0].copy()
    loc_path = RESULTS_DIR / spec.dataset / f"sigma_{spec.sigma}" / "slow-fast" / "localization.csv"
    loc = pd.read_csv(loc_path)
    loc0 = loc.loc[loc["series_id"].astype(int) == 0].iloc[0]

    warning_t = finite_float(meta.get("earliest_warning_t", math.nan))
    if not np.isfinite(warning_t):
        warning_t = finite_float(loc0.get("rolling_warning_center", math.nan))
    tp = finite_float(meta.get("true_event_t", math.nan))
    if not np.isfinite(tp):
        tp = finite_float(loc0.get("true_event_step", math.nan))
    return {
        "timeseries": ts,
        "meta": meta,
        "pred_windows": pred_windows,
        "windows": windows,
        "warning_t": warning_t,
        "tp": tp,
    }


def x_window(times: np.ndarray, warning_t: float, tp: float) -> tuple[float, float]:
    finite = times[np.isfinite(times)]
    lo_data = float(np.nanmin(finite))
    hi_data = float(np.nanmax(finite))
    if np.isfinite(warning_t):
        lo = warning_t - 35.0
    elif np.isfinite(tp):
        lo = tp - 60.0
    else:
        lo = lo_data
    hi = (tp + 25.0) if np.isfinite(tp) else hi_data
    return max(lo_data, lo), min(hi_data, hi)


def add_event_lines(ax: plt.Axes, warning_t: float, tp: float) -> None:
    if np.isfinite(warning_t):
        ax.axvline(warning_t, color="#B25D47", lw=1.05, ls=(0, (4, 3)), zorder=4)
    if np.isfinite(tp):
        ax.axvline(tp, color="#111111", lw=1.05, zorder=4)


def nearest_prediction_window(pred_windows: pd.DataFrame, target_t: float) -> pd.Series | None:
    if pred_windows.empty:
        return None
    if not np.isfinite(target_t):
        target_t = finite_float(pred_windows["available_t"].median())
    pos = (pd.to_numeric(pred_windows["available_t"], errors="coerce") - target_t).abs().idxmin()
    return pred_windows.loc[pos]


def add_inset(ax: plt.Axes, ts: pd.DataFrame, pred_windows: pd.DataFrame, warning_t: float, tp: float) -> None:
    target_t = warning_t if np.isfinite(warning_t) else tp
    row = nearest_prediction_window(pred_windows, target_t)
    if row is None:
        return
    w_start = finite_float(row["window_start"])
    observed_end = finite_float(row["observed_end"])
    predicted_start = finite_float(row["predicted_start"])
    predicted_end = finite_float(row["predicted_end"])
    if not all(np.isfinite(v) for v in [w_start, observed_end, predicted_start, predicted_end]):
        return

    ins = ax.inset_axes([0.58, 0.53, 0.39, 0.42])
    time = ts["time"].to_numpy(dtype=float)
    mask = (time >= w_start) & (time <= observed_end)
    ins.plot(time[mask], ts.loc[mask, "signal_raw"], color="#8FA3B8", lw=0.55, alpha=0.95)
    ins.plot(time[mask], ts.loc[mask, "signal_slow"], color="#C08CA1", lw=0.65, alpha=0.95)
    ins.plot(time[mask], ts.loc[mask, "signal_fast"], color="#B7C7D6", lw=0.5, alpha=0.85)
    pred_t = np.arange(int(round(predicted_start)), int(round(predicted_end)) + 1, dtype=float)
    try:
        pred_slow = parse_first_channel(row["predicted_slow_json"])
        true_slow = parse_first_channel(row["true_future_slow_json"])
    except Exception:
        pred_slow = np.asarray([], dtype=float)
        true_slow = np.asarray([], dtype=float)
    n = min(pred_t.size, pred_slow.size, true_slow.size)
    if n:
        ins.plot(pred_t[:n], pred_slow[:n], color="#7A8DA3", lw=0.65, alpha=0.95)
        ins.plot(pred_t[:n], true_slow[:n], color="#2F5D50", lw=0.65, alpha=0.95)
    ins.axvline(observed_end + 0.5, color="#666666", lw=0.4, ls="--")
    ins.set_xlim(w_start, predicted_end)
    ins.tick_params(labelsize=6, length=2, pad=1)
    ins.set_facecolor("white")
    for spine in ins.spines.values():
        spine.set_linewidth(0.6)
        spine.set_color("black")


def build_feature_tables(
    spec: CaseSpec,
    windows: pd.DataFrame,
    warning_t: float,
    tp: float,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    available = [name for name in FEATURE_ORDER if FEATURE_COLUMNS[name] in windows.columns]
    times = pd.to_numeric(windows["score_index"], errors="coerce").to_numpy(dtype=float)
    raw_rows: list[dict[str, object]] = []
    z_rows: list[dict[str, object]] = []
    for name in available:
        values = pd.to_numeric(windows[FEATURE_COLUMNS[name]], errors="coerce").to_numpy(dtype=float)
        if np.isfinite(warning_t):
            baseline = (times >= warning_t - 40.0) & (times <= warning_t - 8.0) & np.isfinite(values)
        else:
            baseline = np.zeros(values.shape, dtype=bool)
        if baseline.any():
            mu = float(np.nanmean(values[baseline]))
            sd = float(np.nanstd(values[baseline]))
            zscores = (values - mu) / (sd + 1e-8)
        else:
            zscores = np.full(values.shape, np.nan, dtype=float)
        for t, value, z in zip(times, values, zscores):
            base = {
                "dataset": spec.dataset,
                "system": spec.system_label,
                "noise_level": float(spec.sigma),
                "noise_band": spec.noise_band,
                "time": float(t),
                "warning_t": warning_t,
                "tp": tp,
                "lead": tp - warning_t if np.isfinite(tp) and np.isfinite(warning_t) else math.nan,
                "feature": name,
                "feature_label": FEATURE_LABELS[name],
            }
            raw_rows.append({**base, "value": float(value)})
            z_rows.append({**base, "zscore": float(z)})
    return pd.DataFrame(raw_rows), pd.DataFrame(z_rows), available


def heatmap_matrix(z_df: pd.DataFrame, xlim: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    times = np.sort(z_df["time"].dropna().unique().astype(float))
    times = times[(times >= xlim[0]) & (times <= xlim[1])]
    mat = np.full((len(FEATURE_ORDER), times.size), np.nan, dtype=float)
    for i, name in enumerate(FEATURE_ORDER):
        sub = z_df.loc[z_df["feature"] == name].set_index("time")
        for j, t in enumerate(times):
            if t in sub.index:
                mat[i, j] = finite_float(sub.loc[t, "zscore"])
    return times, mat


def draw_case_axes(
    axes: tuple[plt.Axes, plt.Axes, plt.Axes],
    spec: CaseSpec,
    data: dict[str, object],
    z_df: pd.DataFrame,
    *,
    compact: bool = False,
) -> None:
    ax_a, ax_b, ax_c = axes
    ts = data["timeseries"]
    pred_windows = data["pred_windows"]
    warning_t = float(data["warning_t"])
    tp = float(data["tp"])
    time = ts["time"].to_numpy(dtype=float)
    xlim = x_window(time, warning_t, tp)

    ax_a.plot(time, ts["signal_raw"], color="#8FA3B8", lw=0.9, alpha=0.92, label="raw")
    ax_a.plot(time, ts["signal_slow"], color="#C08CA1", lw=1.25, alpha=0.96, label="slow")
    ax_a.plot(time, ts["signal_fast"], color="#B7C7D6", lw=0.75, alpha=0.9, label="fast")
    add_event_lines(ax_a, warning_t, tp)
    if not compact:
        add_inset(ax_a, ts, pred_windows, warning_t, tp)
    ax_a.set_xlim(*xlim)
    ax_a.set_ylabel("Signal", fontsize=9)
    if not compact:
        ax_a.set_title("A  Signal decomposition", loc="left", fontsize=10.5, fontweight="bold", pad=4)
        ax_a.legend(loc="upper left", fontsize=7.2, frameon=False, ncol=3, handlelength=1.5, columnspacing=0.8)

    score = pd.to_numeric(ts["score"], errors="coerce")
    score_mask = np.isfinite(score.to_numpy(dtype=float))
    ax_b.plot(
        time[score_mask],
        score.to_numpy(dtype=float)[score_mask],
        color="#40566B",
        lw=1.45,
        marker="o",
        ms=2.2 if not compact else 1.6,
        mec="none",
        alpha=0.96,
    )
    add_event_lines(ax_b, warning_t, tp)
    ax_b.set_xlim(*xlim)
    ax_b.set_ylim(-0.03, 1.03)
    ax_b.set_ylabel("Risk score", fontsize=9)
    if not compact:
        ax_b.set_title("B  MSRC risk score", loc="left", fontsize=10.5, fontweight="bold", pad=4)

    heat_times, mat = heatmap_matrix(z_df, xlim)
    if heat_times.size:
        step = float(np.nanmedian(np.diff(heat_times))) if heat_times.size > 1 else 1.0
        x_edges = np.r_[heat_times - step / 2.0, heat_times[-1] + step / 2.0]
    else:
        x_edges = np.linspace(xlim[0], xlim[1], 2)
        mat = np.full((len(FEATURE_ORDER), 1), np.nan, dtype=float)
    y_edges = np.arange(len(FEATURE_ORDER) + 1)
    mesh = ax_c.pcolormesh(
        x_edges,
        y_edges,
        np.clip(mat, -2.5, 2.5),
        cmap=SOFT_DIVERGING,
        norm=TwoSlopeNorm(vmin=-2.5, vcenter=0.0, vmax=2.5),
        edgecolors="white",
        linewidth=0.35,
        shading="flat",
        alpha=0.86,
    )
    add_event_lines(ax_c, warning_t, tp)
    ax_c.set_xlim(*xlim)
    ax_c.set_ylim(0, len(FEATURE_ORDER))
    ax_c.set_yticks(np.arange(len(FEATURE_ORDER)) + 0.5)
    ax_c.set_yticklabels([FEATURE_LABELS[name] for name in FEATURE_ORDER], fontsize=8.2)
    ax_c.invert_yaxis()
    ax_c.set_xlabel("Time step", fontsize=9)
    if not compact:
        ax_c.set_title("C  Feature evidence", loc="left", fontsize=10.5, fontweight="bold", pad=4)

    for ax in axes:
        ax.set_facecolor("white")
        ax.tick_params(labelsize=8, length=3, color="#4A4A4A")
        ax.grid(False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#4A4A4A")
        ax.spines["bottom"].set_color("#4A4A4A")
    return mesh


def save_case_figure(spec: CaseSpec, data: dict[str, object], z_df: pd.DataFrame) -> None:
    warning_t = float(data["warning_t"])
    tp = float(data["tp"])
    lead = tp - warning_t if np.isfinite(tp) and np.isfinite(warning_t) else math.nan
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(7.1, 6.3),
        gridspec_kw={"height_ratios": [2.0, 1.05, 1.35], "hspace": 0.26},
        sharex=True,
    )
    mesh = draw_case_axes((axes[0], axes[1], axes[2]), spec, data, z_df)
    fig.suptitle(spec.title, x=0.08, y=0.985, ha="left", fontsize=13.2, fontweight="bold")
    fig.text(
        0.08,
        0.948,
        f"warning = {fmt_num(warning_t)}, tipping point = {fmt_num(tp)}, lead = {fmt_num(lead)}",
        ha="left",
        va="top",
        fontsize=8.5,
        color="#4A4A4A",
    )
    cbar = fig.colorbar(mesh, ax=axes[2], fraction=0.028, pad=0.018)
    cbar.set_label("Feature deviation (z-score)", fontsize=8.2)
    cbar.ax.tick_params(labelsize=7.5, length=2)
    fig.subplots_adjust(left=0.13, right=0.92, top=0.90, bottom=0.08)
    fig.savefig(OUT_DIR / f"{spec.file_stem}.png", dpi=320)
    fig.savefig(OUT_DIR / f"{spec.file_stem}.pdf")
    plt.close(fig)


def save_overview(cases_data: list[tuple[CaseSpec, dict[str, object], pd.DataFrame]]) -> None:
    fig, axes = plt.subplots(
        len(cases_data),
        3,
        figsize=(11.0, 12.6),
        gridspec_kw={"width_ratios": [1.15, 0.8, 1.25], "hspace": 0.45, "wspace": 0.34},
    )
    last_mesh = None
    for row, (spec, data, z_df) in enumerate(cases_data):
        ax_triplet = (axes[row, 0], axes[row, 1], axes[row, 2])
        last_mesh = draw_case_axes(ax_triplet, spec, data, z_df, compact=True)
        for ax in ax_triplet:
            ax.set_title("", loc="left")
            ax.set_title("")
            ax.set_xlabel("")
            ax.set_ylabel("")
        axes[row, 0].set_ylabel(f"{spec.system_label}\n{spec.noise_band}", fontsize=8.5)
        warning_t = float(data["warning_t"])
        tp = float(data["tp"])
        lead = tp - warning_t if np.isfinite(tp) and np.isfinite(warning_t) else math.nan
        axes[row, 1].text(
            0.02,
            0.92,
            f"w={fmt_num(warning_t)}, tp={fmt_num(tp)}, lead={fmt_num(lead)}",
            transform=axes[row, 1].transAxes,
            fontsize=7.0,
            color="#4A4A4A",
            va="top",
            ha="left",
        )
        if row < len(cases_data) - 1:
            for ax in ax_triplet:
                ax.tick_params(labelbottom=False)
    for col, title in enumerate(["A  Signal decomposition", "B  MSRC risk score", "C  Feature evidence"]):
        axes[0, col].set_title(title, loc="left", fontsize=10.5, fontweight="bold")
    fig.suptitle("Synthetic representative early-warning cases", x=0.06, y=0.995, ha="left", fontsize=14, fontweight="bold")
    if last_mesh is not None:
        cbar = fig.colorbar(last_mesh, ax=axes[:, 2], fraction=0.022, pad=0.018)
        cbar.set_label("Feature deviation (z-score)", fontsize=8)
        cbar.ax.tick_params(labelsize=7, length=2)
    fig.subplots_adjust(left=0.075, right=0.91, top=0.955, bottom=0.045)
    fig.savefig(OUT_DIR / "fig_synthetic_representative_alarm_evidence_overview.png", dpi=300)
    fig.savefig(OUT_DIR / "fig_synthetic_representative_alarm_evidence_overview.pdf")
    plt.close(fig)


def top_warning_features(z_df: pd.DataFrame, warning_t: float) -> list[str]:
    if not np.isfinite(warning_t) or z_df.empty:
        return []
    sub = z_df.loc[(z_df["time"] >= warning_t - 5.0) & (z_df["time"] <= warning_t + 5.0)].copy()
    if sub.empty:
        sub = z_df.iloc[(z_df["time"] - warning_t).abs().argsort()[: len(FEATURE_ORDER)]].copy()
    ranks = (
        sub.groupby("feature_label")["zscore"]
        .max()
        .dropna()
        .sort_values(ascending=False)
        .head(3)
    )
    return [f"{name}={value:.2f}" for name, value in ranks.items()]


def plot_reported_case(data_path: Path, output_dir: Path) -> None:
    frame = pd.read_csv(data_path)
    required = {
        "time",
        "raw_observed_signal",
        "slow_component",
        "fast_residual",
        "p_det",
        "warning_time",
        "true_tipping_point",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{data_path} is missing columns: {missing}")
    for column in required:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    warning_time = float(frame["warning_time"].dropna().iloc[0])
    tipping_time = float(frame["true_tipping_point"].dropna().iloc[0])
    lead = tipping_time - warning_time
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(8.2, 5.8),
        sharex=True,
        gridspec_kw={"height_ratios": [1.7, 1.0], "hspace": 0.16},
    )
    axes[0].plot(frame["time"], frame["fast_residual"], color="#C8D5E0", lw=1.0, label="fast")
    axes[0].plot(frame["time"], frame["raw_observed_signal"], color="#8FA3B8", lw=1.2, label="raw")
    axes[0].plot(frame["time"], frame["slow_component"], color="#BD8297", lw=1.6, label="slow")
    axes[0].set_ylabel("Signal")
    axes[0].set_title(f"Representative synthetic warning case (lead = {lead:.0f})", loc="left", fontweight="bold")
    axes[0].legend(frameon=False, ncol=3, loc="upper right")

    axes[1].plot(frame["time"], frame["p_det"], color="#40566B", marker="o", ms=2.8, lw=1.4)
    axes[1].set_ylabel("MSRC risk score")
    axes[1].set_xlabel("Time")
    for axis in axes:
        axis.axvline(warning_time, color="#B25D47", lw=1.2, ls=(0, (5, 3)), label="warning time")
        axis.axvline(tipping_time, color="#333333", lw=1.2, label="true tipping point")
        axis.grid(axis="y", color="#EAEAEA", lw=0.6)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    axes[1].legend(frameon=False, ncol=2, loc="upper right")

    stem = output_dir / "fig5_representative_case_reproduced"
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem.with_suffix('.png')}")
    print(f"Saved {stem.with_suffix('.pdf')}")
    print(f"Saved {stem.with_suffix('.svg')}")


def main_from_raw_run() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_raw: list[pd.DataFrame] = []
    all_z: list[pd.DataFrame] = []
    cases_data: list[tuple[CaseSpec, dict[str, object], pd.DataFrame]] = []
    print("segment_id, alarm_t, tp, lead, available_features, top3_warning_z")
    for idx, spec in enumerate(CASES):
        data = load_case(spec)
        ts = data["timeseries"]
        windows = data["windows"].copy()
        added_delta = add_delta_w_norm(windows, ts["signal_slow"].to_numpy(dtype=float))
        if not added_delta and "deltaW_norm" in windows.columns:
            windows = windows.drop(columns=["deltaW_norm"])
        raw_df, z_df, available = build_feature_tables(spec, windows, float(data["warning_t"]), float(data["tp"]))
        all_raw.append(raw_df)
        all_z.append(z_df)
        cases_data.append((spec, data, z_df))
        save_case_figure(spec, data, z_df)

        warning_t = float(data["warning_t"])
        tp = float(data["tp"])
        lead = tp - warning_t if np.isfinite(tp) and np.isfinite(warning_t) else math.nan
        top3 = top_warning_features(z_df, warning_t)
        print(
            f"{idx:02d} {spec.dataset} {spec.noise_band}, "
            f"alarm_t={fmt_num(warning_t)}, tp={fmt_num(tp)}, lead={fmt_num(lead)}, "
            f"available_features={[FEATURE_LABELS[name] for name in available]}, "
            f"top3_warning_z={top3 if top3 else 'NA'}"
        )
    pd.concat(all_raw, ignore_index=True).to_csv(OUT_DIR / "fig_synthetic_representative_alarm_evidence_all_cases.csv", index=False)
    pd.concat(all_z, ignore_index=True).to_csv(OUT_DIR / "fig_synthetic_representative_alarm_evidence_zscore.csv", index=False)
    save_overview(cases_data)
    print(f"Saved outputs to {OUT_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce the representative synthetic early-warning case for Figure 5."
    )
    parser.add_argument("--data", type=Path, default=REPORTED_DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument(
        "--from-raw-run",
        action="store_true",
        help="Use the complete raw experiment output layout instead of the committed Figure 5 table.",
    )
    args = parser.parse_args()
    if args.from_raw_run:
        main_from_raw_run()
    else:
        plot_reported_case(args.data, args.output_dir)


if __name__ == "__main__":
    main()
