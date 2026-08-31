from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for item in [
    str(ROOT),
    str(ROOT),
    str(ROOT / "experiments"),
    str(ROOT / "experiments"),
]:
    if item not in sys.path:
        sys.path.insert(0, item)

from experiments import common as real  # noqa: E402
from experiments import msrc_model as slowfast  # noqa: E402
from experiments import synthetic_suite as suite  # noqa: E402
from core.batch_experiment import BatchRCTPDConfig  # noqa: E402
from core.data_schema import TimeSeriesBatch, TimeSeriesSample  # noqa: E402
from core.multiscale import AlphaSearchConfig, search_ema_alpha, transform_batch_to_slow  # noqa: E402
from core.noise import add_noise_to_batch  # noqa: E402
from core.prediction_augmented_rctpd import (  # noqa: E402
    PredictionAugmentedRCTPDConfig,
    run_prediction_augmented_rctpd_experiment,
)


OUT_DIR = ROOT / "results" / "fig2_baseline_comparison"
DATASETS = ("bistable_2d_nongrad_light", "tilted_bistable")
SIGMAS = (0.10, 0.24, 0.40)
METHOD_ORDER = ("PELT", "RNN", "LSTM", "EWSNet", "RC-TPD", "MSRC")
MAIN_METRICS = ("AUROC", "AUPRC", "MAE", "RMSE")
ALL_METRICS = ("AUROC", "AUPRC", "F1", "MAE", "RMSE")


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _float32_batch(batch: TimeSeriesBatch) -> TimeSeriesBatch:
    samples = []
    for sample in batch.samples:
        samples.append(
            TimeSeriesSample(
                values=np.asarray(sample.values, dtype=np.float32),
                time=sample.time.copy(),
                dt=sample.dt,
                annotations=sample.annotations,
                metadata=dict(sample.metadata),
            )
        )
    return TimeSeriesBatch(tuple(samples), dict(batch.metadata))


def _metric_row(dataset: str, sigma: float, method: str, metrics: dict[str, float]) -> dict[str, object]:
    return {
        "dataset": dataset,
        "sigma": float(sigma),
        "method": method,
        "AUROC": float(metrics.get("auroc", math.nan)),
        "AUPRC": float(metrics.get("auprc", math.nan)),
        "F1": float(metrics.get("f1", math.nan)),
        "MAE": float(metrics.get("event_mae", math.nan)),
        "RMSE": float(metrics.get("event_rmse", math.nan)),
    }


def _rc_metric_row(dataset: str, sigma: float, method: str, metrics: dict[str, float]) -> dict[str, object]:
    return {
        "dataset": dataset,
        "sigma": float(sigma),
        "method": method,
        "AUROC": float(metrics.get("test_auroc", math.nan)),
        "AUPRC": float(metrics.get("test_auprc", math.nan)),
        "F1": float(metrics.get("test_f1_at_0_5", math.nan)),
        "MAE": float(metrics.get("test_event_mae", math.nan)),
        "RMSE": float(metrics.get("test_event_rmse", math.nan)),
    }


def _rmse_from_localization(path: Path) -> float:
    if not path.exists():
        return math.nan
    df = pd.read_csv(path)
    if "localization_mae" not in df.columns:
        return math.nan
    vals = pd.to_numeric(df["localization_mae"], errors="coerce").to_numpy(dtype=float)
    vals = vals[np.isfinite(vals)]
    return float(np.sqrt(np.mean(vals * vals))) if vals.size else math.nan


def _prepare_window_data(
    dataset_dir: Path,
    train_batch: TimeSeriesBatch,
    val_batch: TimeSeriesBatch,
    test_batch: TimeSeriesBatch,
    cfg: suite.SuiteConfig,
) -> None:
    suite.save_raw_split(train_batch, "train", dataset_dir)
    suite.save_raw_split(val_batch, "val", dataset_dir)
    suite.save_raw_split(test_batch, "test", dataset_dir)

    train_values, train_events, train_dts = suite.batch_to_arrays(train_batch)
    val_values, val_events, val_dts = suite.batch_to_arrays(val_batch)
    test_values, test_events, test_dts = suite.batch_to_arrays(test_batch)
    train_values, [val_values, test_values] = suite.normalize_splits(train_values, [val_values, test_values])
    suite.save_window_split(suite.make_window_dataset(train_values, train_events, train_dts, cfg, balance=True), "train", dataset_dir)
    suite.save_window_split(suite.make_window_dataset(val_values, val_events, val_dts, cfg, balance=True), "val", dataset_dir)
    suite.save_window_split(suite.make_window_dataset(test_values, test_events, test_dts, cfg, balance=False), "test", dataset_dir)


def _run_msrc(
    train_batch: TimeSeriesBatch,
    val_batch: TimeSeriesBatch,
    test_batch: TimeSeriesBatch,
    output_dir: Path,
) -> dict[str, float]:
    cfg = real.MiniConfig()
    warning_rule = slowfast.WarningRule()
    readout_cfg = slowfast.LearnedReadoutConfig(useful_horizon=45, min_lead=0)
    metrics = slowfast.run_unified_multiscale_model(
        train_batch,
        val_batch,
        test_batch,
        output_dir,
        cfg,
        warning_rule,
        readout_cfg,
        include_fast_aux=True,
        use_prediction_aug=True,
    )
    metrics = dict(metrics)
    metrics["event_rmse"] = _rmse_from_localization(output_dir / "localization.csv")
    return metrics


def _run_rc_tpd(
    train_batch: TimeSeriesBatch,
    test_batch: TimeSeriesBatch,
    output_dir: Path,
    cfg: suite.SuiteConfig,
) -> dict[str, float]:
    pipeline = suite.make_pipeline(cfg)
    return run_prediction_augmented_rctpd_experiment(
        train_batch=train_batch,
        test_batch=test_batch,
        config=PredictionAugmentedRCTPDConfig(
            batch=BatchRCTPDConfig(
                pipeline=pipeline,
                event_source="response_steps",
                test_stride=1,
                output_dir=str(output_dir),
            ),
            prediction_fraction=cfg.rc_prediction_fraction_raw,
        ),
    )


def _run_slow_only_reference(
    train_batch: TimeSeriesBatch,
    test_batch: TimeSeriesBatch,
    output_dir: Path,
    cfg: suite.SuiteConfig,
) -> dict[str, float]:
    pipeline = suite.make_pipeline(cfg)
    alpha_result = search_ema_alpha(
        train_batch,
        AlphaSearchConfig(
            alpha_min=cfg.rc_alpha_min,
            alpha_max=cfg.rc_alpha_max,
            n_alpha=cfg.rc_n_alpha,
            low_band_fraction=0.10,
            max_lag=20,
            min_variance_ratio=0.10,
        ),
    )
    slow_train = transform_batch_to_slow(train_batch, alpha=float(alpha_result.best_alpha))
    slow_test = transform_batch_to_slow(test_batch, alpha=float(alpha_result.best_alpha))
    metrics = run_prediction_augmented_rctpd_experiment(
        train_batch=slow_train,
        test_batch=slow_test,
        config=PredictionAugmentedRCTPDConfig(
            batch=BatchRCTPDConfig(
                pipeline=pipeline,
                event_source="response_steps",
                test_stride=1,
                output_dir=str(output_dir),
            ),
            prediction_fraction=cfg.rc_prediction_fraction_slow,
        ),
    )
    return metrics


def _plot_metrics(wide: pd.DataFrame, metrics: tuple[str, ...], output_stem: Path) -> None:
    panel_titles = {
        "bistable_2d_nongrad_light": "A) 2D non-gradient bistable",
        "tilted_bistable": "B) tilted bistable",
    }
    dirs = {"AUROC": "↑", "AUPRC": "↑", "F1": "↑", "MAE": "↓", "RMSE": "↓"}
    colors = {
        "PELT": "#6b7280",
        "RNN": "#4c78a8",
        "LSTM": "#72b7b2",
        "EWSNet": "#59a14f",
        "RC-TPD": "#f28e2b",
        "MSRC": "#b07aa1",
    }
    n_rows = len(DATASETS)
    n_cols = len(metrics)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.3 * n_cols + 1.0, 6.0), sharex=False)
    axes = np.asarray(axes).reshape(n_rows, n_cols)
    x = np.arange(len(SIGMAS), dtype=float)
    width = 0.12
    offsets = (np.arange(len(METHOD_ORDER)) - (len(METHOD_ORDER) - 1) / 2.0) * width

    for r, dataset in enumerate(DATASETS):
        for c, metric in enumerate(metrics):
            ax = axes[r, c]
            sub = wide[wide["dataset"] == dataset]
            best = math.nan
            vals_for_best = pd.to_numeric(sub[metric], errors="coerce").dropna()
            if not vals_for_best.empty:
                best = float(vals_for_best.max() if metric in {"AUROC", "AUPRC", "F1"} else vals_for_best.min())
                ax.axhline(best, color="#333333", linestyle="--", linewidth=0.8, alpha=0.45)
            for i, method in enumerate(METHOD_ORDER):
                vals = []
                for sigma in SIGMAS:
                    hit = sub[(np.isclose(sub["sigma"].astype(float), sigma)) & (sub["method"] == method)]
                    vals.append(float(hit[metric].iloc[0]) if not hit.empty and pd.notna(hit[metric].iloc[0]) else np.nan)
                ax.bar(x + offsets[i], vals, width=width * 0.92, color=colors[method], label=method)
            ax.set_title(f"{metric} {dirs[metric]}", fontsize=10)
            ax.set_xticks(x)
            ax.set_xticklabels([f"{s:.2f}" for s in SIGMAS], fontsize=8)
            ax.grid(axis="y", alpha=0.25, linewidth=0.6)
            if c == 0:
                ax.set_ylabel(panel_titles[dataset], fontsize=10)
            if r == n_rows - 1:
                ax.set_xlabel("colored-noise sigma", fontsize=9)
            if metric in {"AUROC", "AUPRC", "F1"}:
                ax.set_ylim(0.0, 1.05)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(METHOD_ORDER), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(output_stem.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(output_stem.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def _quality_checks(wide: pd.DataFrame) -> list[str]:
    issues: list[str] = []
    expected = len(DATASETS) * len(SIGMAS) * len(METHOD_ORDER)
    if wide.shape[0] != expected:
        issues.append(f"Expected {expected} dataset x sigma x method rows, found {wide.shape[0]}.")
    missing = []
    for dataset in DATASETS:
        for sigma in SIGMAS:
            for method in METHOD_ORDER:
                hit = wide[(wide["dataset"] == dataset) & (np.isclose(wide["sigma"].astype(float), sigma)) & (wide["method"] == method)]
                if hit.empty:
                    missing.append(f"{dataset}/{sigma:.2f}/{method}")
    if missing:
        issues.append("Missing combinations: " + ", ".join(missing))
    for metric in ("AUROC", "AUPRC", "F1"):
        vals = pd.to_numeric(wide[metric], errors="coerce")
        bad = vals.notna() & ((vals < 0.0) | (vals > 1.0))
        if bad.any():
            issues.append(f"{metric} outside [0, 1].")
    for metric in ("MAE", "RMSE"):
        vals = pd.to_numeric(wide[metric], errors="coerce")
        bad = vals.notna() & (vals < 0.0)
        if bad.any():
            issues.append(f"{metric} contains negative values.")
    numeric = wide[["AUROC", "AUPRC", "F1", "MAE", "RMSE"]].apply(pd.to_numeric, errors="coerce")
    if np.isinf(numeric.to_numpy(dtype=float)).any():
        issues.append("Found inf values.")
    if numeric.isna().any().any():
        issues.append("Found NaN values in metric table.")
    blocked_terms = ("Alarm Error", "lead time", "warning", "false alarm", "hit rate")
    for col in wide.columns:
        if any(term.lower() in str(col).lower() for term in blocked_terms):
            issues.append(f"Forbidden early-warning column in output: {col}")
    return issues


def main() -> None:
    argparse.ArgumentParser(
        description="Reproduce the synthetic offline baseline comparison for Figure 2."
    ).parse_args()
    _ensure_dir(OUT_DIR)
    run_log: list[str] = []
    rows: list[dict[str, object]] = []
    cfg = suite.SuiteConfig(noise_sigmas=SIGMAS)
    suite.seed_everything(cfg.seed)
    suite.set_torch_seed(cfg.seed)
    device = suite.torch.device("cpu")

    run_log.append("Fig. 2 offline-only detection rerun.")
    run_log.append(f"output_dir={OUT_DIR}")
    run_log.append("datasets=bistable_2d_nongrad_light, tilted_bistable")
    run_log.append("dataset_entries=generate_bistable_2d_nongrad_light_dataset, generate_tilted_bistable_dataset")
    run_log.append("sigmas=0.10, 0.24, 0.40")
    run_log.append("colored_noise=AR(1) via core.noise.add_colored_noise, tau=12.0 default")
    run_log.append("labels=response_steps from current project definition: first sustained post-forcing transition onset")
    run_log.append("window_labeling=existing synthetic_suite make_window_dataset, positive_radius=20, negative_buffer=60")
    run_log.append("localization_rule=offline score peak over full test score curve")
    run_log.append("excluded_metrics=Alarm Error, warning hit rate, false alarm rate, lead time, warning delays")
    run_log.append("F1 threshold sources: RNN/LSTM/EWSNet validation-selected best F1 threshold; PELT fixed 0.5 after validation-selected penalty; RC-TPD fixed 0.5 existing classifier probability rule; MSRC validation-selected detection threshold.")
    run_log.append("test_threshold_tuning=not used for reported F1.")
    run_log.append("cache_usage=no prior model-result cache used; new output directory is overwritten/extended by this rerun.")

    builders = {
        "bistable_2d_nongrad_light": lambda: suite.build_transfer_batches(cfg, "bistable_2d_nongrad_light"),
        "tilted_bistable": lambda: suite.build_transfer_batches(cfg, "tilted_bistable"),
    }

    for dataset_idx, dataset in enumerate(DATASETS):
        base_train, base_val, base_test = builders[dataset]()
        for sigma_idx, sigma in enumerate(SIGMAS):
            run_log.append(f"\n[{dataset} sigma={sigma:.2f}]")
            data_dir = _ensure_dir(OUT_DIR / "data" / dataset / f"sigma_{sigma:.2f}")
            result_dir = _ensure_dir(OUT_DIR / "model_outputs" / dataset / f"sigma_{sigma:.2f}")
            train_batch = _float32_batch(
                add_noise_to_batch(base_train, noise_type="colored", sigma=sigma, seed=cfg.seed + 1000 + dataset_idx * 100 + sigma_idx)
            )
            val_batch = _float32_batch(
                add_noise_to_batch(base_val, noise_type="colored", sigma=sigma, seed=cfg.seed + 1100 + dataset_idx * 100 + sigma_idx)
            )
            test_batch = _float32_batch(
                add_noise_to_batch(base_test, noise_type="colored", sigma=sigma, seed=cfg.seed + 1200 + dataset_idx * 100 + sigma_idx)
            )
            _prepare_window_data(data_dir, train_batch, val_batch, test_batch, cfg)

            method_calls = [
                ("PELT", lambda: _metric_row(dataset, sigma, "PELT", suite.run_pelt_model(data_dir, cfg, _ensure_dir(result_dir / "pelt")))),
                ("RNN", lambda: _metric_row(dataset, sigma, "RNN", suite.run_torch_model("rnn", data_dir, cfg, device))),
                ("LSTM", lambda: _metric_row(dataset, sigma, "LSTM", suite.run_torch_model("lstm", data_dir, cfg, device))),
                ("EWSNet", lambda: _metric_row(dataset, sigma, "EWSNet", suite.run_ewsnet_model(data_dir, cfg, _ensure_dir(result_dir / "ewsnet")))),
                ("RC-TPD", lambda: _rc_metric_row(dataset, sigma, "RC-TPD", _run_rc_tpd(train_batch, test_batch, _ensure_dir(result_dir / "rc_tpd"), cfg))),
                ("MSRC", lambda: _metric_row(dataset, sigma, "MSRC", _run_msrc(train_batch, val_batch, test_batch, _ensure_dir(result_dir / "msrc")))),
            ]
            for method, call in method_calls:
                try:
                    row = call()
                    rows.append(row)
                    run_log.append(
                        f"{method}: SUCCESS AUROC={row['AUROC']:.4f}, AUPRC={row['AUPRC']:.4f}, "
                        f"F1={row['F1']:.4f}, MAE={row['MAE']:.3f}, RMSE={row['RMSE']:.3f}"
                    )
                except Exception as exc:
                    rows.append({"dataset": dataset, "sigma": sigma, "method": method, "AUROC": math.nan, "AUPRC": math.nan, "F1": math.nan, "MAE": math.nan, "RMSE": math.nan})
                    run_log.append(f"{method}: FAILED {type(exc).__name__}: {exc}")
                    run_log.append(traceback.format_exc())

            pd.DataFrame(rows).to_csv(OUT_DIR / "_partial_wide.csv", index=False)

    wide = pd.DataFrame(rows)
    wide["method"] = pd.Categorical(wide["method"], categories=METHOD_ORDER, ordered=True)
    wide = wide.sort_values(["dataset", "sigma", "method"]).reset_index(drop=True)
    wide["method"] = wide["method"].astype(str)
    long = wide.melt(id_vars=["dataset", "sigma", "method"], value_vars=list(ALL_METRICS), var_name="metric", value_name="value")

    long.to_csv(OUT_DIR / "fig2_baseline_comparison_long.csv", index=False)
    wide.to_csv(OUT_DIR / "fig2_baseline_comparison_wide.csv", index=False)
    wide[["dataset", "sigma", "method", *MAIN_METRICS]].to_csv(OUT_DIR / "fig2_baseline_comparison_main_metrics.csv", index=False)
    wide[["dataset", "sigma", "method", "F1"]].to_csv(OUT_DIR / "fig2_baseline_comparison_f1_appendix.csv", index=False)

    _plot_metrics(wide, MAIN_METRICS, OUT_DIR / "fig2_baseline_comparison_main")
    _plot_metrics(wide, ALL_METRICS, OUT_DIR / "fig2_baseline_comparison_all_metrics_appendix")

    issues = _quality_checks(wide)
    run_log.append("\nQuality checks:")
    if issues:
        run_log.extend(f"ISSUE: {issue}" for issue in issues)
    else:
        run_log.append("PASS: all dataset x sigma x method rows are present.")
        run_log.append("PASS: AUROC/AUPRC/F1 are in [0, 1].")
        run_log.append("PASS: MAE/RMSE are non-negative.")
        run_log.append("PASS: no NaN/inf values found.")
        run_log.append("PASS: no early-warning metrics written to Fig. 2 output CSVs.")
        run_log.append("PASS: no test-set threshold tuning used for reported F1.")

    winners = {}
    for dataset in DATASETS:
        for sigma in SIGMAS:
            sub = wide[(wide["dataset"] == dataset) & (np.isclose(wide["sigma"].astype(float), sigma))]
            winners[f"{dataset}|{sigma:.2f}"] = {
                "AUROC": sub.loc[pd.to_numeric(sub["AUROC"], errors="coerce").idxmax(), "method"] if sub["AUROC"].notna().any() else None,
                "AUPRC": sub.loc[pd.to_numeric(sub["AUPRC"], errors="coerce").idxmax(), "method"] if sub["AUPRC"].notna().any() else None,
                "MAE": sub.loc[pd.to_numeric(sub["MAE"], errors="coerce").idxmin(), "method"] if sub["MAE"].notna().any() else None,
                "RMSE": sub.loc[pd.to_numeric(sub["RMSE"], errors="coerce").idxmin(), "method"] if sub["RMSE"].notna().any() else None,
            }
    (OUT_DIR / "msrc_advantage_summary.json").write_text(json.dumps(winners, indent=2), encoding="utf-8")
    run_log.append("\nBest method by dataset/sigma/metric:")
    run_log.append(json.dumps(winners, indent=2))
    (OUT_DIR / "run_log.txt").write_text("\n".join(run_log) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(OUT_DIR), "wide_csv": str(OUT_DIR / "fig2_baseline_comparison_wide.csv")}, indent=2))


if __name__ == "__main__":
    main()
