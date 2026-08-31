from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[1]
for item in [str(SCRIPT_DIR), str(ROOT), str(ROOT)]:
    if item not in sys.path:
        sys.path.insert(0, item)

from experiments import common as real  # noqa: E402
from core.data_schema import TimeSeriesBatch, TimeSeriesSample  # noqa: E402
from core.noise import add_noise_to_batch  # noqa: E402
from core.multiscale import search_ema_alpha, transform_batch_to_slow  # noqa: E402

FUSION_PATH = ROOT / "experiments" / "exp_robustness_ablation.py"
spec = importlib.util.spec_from_file_location("five_method_fusion", FUSION_PATH)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Cannot load {FUSION_PATH}")
fusion = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = fusion
spec.loader.exec_module(fusion)


MODEL_ALIASES = {
    "two-stage": "two_stage_pre",
    "slowpre": "slow_predict",
    "slownpre": "slow_nopre",
    "raw": "raw_noore",
    "rawpre": "raw_predict",
}

METRICS = (
    "auroc",
    "auprc",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "event_mae",
    "event_rmse",
    "event_signed_error",
    "first_alarm_mae",
    "first_alarm_signed_error",
    "warning_mean_lead_steps",
    "warning_hit_rate",
    "warning_false_alarm_rate",
)


def parse_float_list(text: str) -> list[float]:
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    real.set_torch_seed(seed)


def with_float32(batch: TimeSeriesBatch) -> TimeSeriesBatch:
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


def add_real_noise_triplet(
    train_raw: TimeSeriesBatch,
    val_raw: TimeSeriesBatch,
    test_raw: TimeSeriesBatch,
    *,
    noise_type: str,
    sigma: float,
    tau: float,
    seed: int,
) -> tuple[TimeSeriesBatch, TimeSeriesBatch, TimeSeriesBatch]:
    train, val, test = real.normalize_batch_triplet(train_raw, val_raw, test_raw)
    if float(sigma) <= 0.0:
        return with_float32(train), with_float32(val), with_float32(test)
    return (
        with_float32(add_noise_to_batch(train, noise_type=noise_type, sigma=float(sigma), tau=float(tau), seed=seed + 1000)),
        with_float32(add_noise_to_batch(val, noise_type=noise_type, sigma=float(sigma), tau=float(tau), seed=seed + 2000)),
        with_float32(add_noise_to_batch(test, noise_type=noise_type, sigma=float(sigma), tau=float(tau), seed=seed + 3000)),
    )


def select_threshold_from_sequences(sequences: list[dict[str, np.ndarray]]) -> float:
    return fusion.select_threshold_from_sequences(sequences)


def summarize(
    *,
    sequences: list[dict[str, np.ndarray]],
    test_batch: TimeSeriesBatch,
    threshold: float,
    output_dir: Path,
    title_prefix: str,
    cfg: fusion.AblationConfig,
) -> dict[str, float]:
    return fusion.summarize_sequences(
        sequences=sequences,
        test_batch=test_batch,
        threshold=threshold,
        useful_horizon=cfg.warning_useful_horizon,
        output_dir=output_dir,
        title_prefix=title_prefix,
    )


def run_rawpre(train: TimeSeriesBatch, val: TimeSeriesBatch, test: TimeSeriesBatch, cfg, out_dir: Path) -> dict[str, float]:
    fit_cfg, predictor, extractor, model = fusion.fit_raw_predict(train, cfg, out_dir)
    val_seq = fusion.collect_raw_predict(val, fit_cfg, predictor, extractor, model, threshold=0.5)
    threshold = select_threshold_from_sequences(val_seq)
    test_seq = fusion.collect_raw_predict(test, fit_cfg, predictor, extractor, model, threshold=threshold)
    return summarize(sequences=test_seq, test_batch=test, threshold=threshold, output_dir=out_dir, title_prefix="Raw prediction RC-TPD", cfg=cfg)


def run_raw(train: TimeSeriesBatch, val: TimeSeriesBatch, test: TimeSeriesBatch, cfg, out_dir: Path) -> dict[str, float]:
    fit_cfg, model = fusion.fit_rc_classifier(train, cfg, out_dir, family="delta_wout")
    val_seq = fusion.collect_rc_classifier(val, fit_cfg, model, "delta_wout", threshold=0.5)
    threshold = select_threshold_from_sequences(val_seq)
    test_seq = fusion.collect_rc_classifier(test, fit_cfg, model, "delta_wout", threshold=threshold)
    return summarize(sequences=test_seq, test_batch=test, threshold=threshold, output_dir=out_dir, title_prefix="Raw RC-TPD", cfg=cfg)


def run_slow_variants(
    train: TimeSeriesBatch,
    val: TimeSeriesBatch,
    test: TimeSeriesBatch,
    cfg,
    model_names: set[str],
    model_root: Path,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    if not ({"slowpre", "slownpre", "two-stage"} & model_names):
        return rows

    alpha_result = search_ema_alpha(train, fusion.alpha_search_config(cfg))
    best_alpha = float(alpha_result.best_alpha)
    pd.DataFrame([fusion.asdict(row) for row in alpha_result.candidates]).to_csv(model_root / "alpha_search.csv", index=False)
    slow_train = transform_batch_to_slow(train, alpha=best_alpha)
    slow_val = transform_batch_to_slow(val, alpha=best_alpha)
    slow_test = transform_batch_to_slow(test, alpha=best_alpha)

    if "slowpre" in model_names:
        out_dir = fusion.ensure_dir(model_root / MODEL_ALIASES["slowpre"])
        fit_cfg, predictor, extractor, model = fusion.fit_raw_predict(slow_train, cfg, out_dir)
        val_seq = fusion.collect_raw_predict(slow_val, fit_cfg, predictor, extractor, model, threshold=0.5)
        threshold = select_threshold_from_sequences(val_seq)
        test_seq = fusion.collect_raw_predict(slow_test, fit_cfg, predictor, extractor, model, threshold=threshold)
        metrics = summarize(sequences=test_seq, test_batch=slow_test, threshold=threshold, output_dir=out_dir, title_prefix="Slow prediction RC-TPD", cfg=cfg)
        rows.append({"model": "slowpre", "model_impl": MODEL_ALIASES["slowpre"], "best_alpha": best_alpha, **metrics})

    if "slownpre" in model_names:
        out_dir = fusion.ensure_dir(model_root / MODEL_ALIASES["slownpre"])
        fit_cfg, model = fusion.fit_rc_classifier(slow_train, cfg, out_dir, family="delta_wout")
        val_seq = fusion.collect_rc_classifier(slow_val, fit_cfg, model, "delta_wout", threshold=0.5)
        threshold = select_threshold_from_sequences(val_seq)
        test_seq = fusion.collect_rc_classifier(slow_test, fit_cfg, model, "delta_wout", threshold=threshold)
        metrics = summarize(sequences=test_seq, test_batch=slow_test, threshold=threshold, output_dir=out_dir, title_prefix="Slow RC-TPD no prediction", cfg=cfg)
        rows.append({"model": "slownpre", "model_impl": MODEL_ALIASES["slownpre"], "best_alpha": best_alpha, **metrics})

    if "two-stage" in model_names:
        out_dir = fusion.ensure_dir(model_root / MODEL_ALIASES["two-stage"])
        raw_bundle = None
        rawpre_dir = model_root / MODEL_ALIASES["rawpre"]
        if "rawpre" not in model_names:
            rawpre_dir = fusion.ensure_dir(model_root / "_rawpre_shared_for_twostage")
            raw_bundle = fusion.fit_raw_predict(train, cfg, rawpre_dir)[1:]
        bundle = fusion.fit_full_fusion(train, slow_train, cfg, out_dir, raw_bundle=raw_bundle)
        val_seq = fusion.collect_full_fusion(val, slow_val, *bundle, threshold=0.5)
        threshold = select_threshold_from_sequences(val_seq)
        test_seq = fusion.collect_full_fusion(test, slow_test, *bundle, threshold=threshold)
        metrics = summarize(sequences=test_seq, test_batch=test, threshold=threshold, output_dir=out_dir, title_prefix="Two-stage RC-TPD", cfg=cfg)
        rows.append({"model": "two-stage", "model_impl": MODEL_ALIASES["two-stage"], "best_alpha": best_alpha, **metrics})

    return rows


def run_condition(
    *,
    dataset: str,
    samples: list[TimeSeriesSample],
    noise_type: str,
    sigma: float,
    cfg,
    model_names: set[str],
    run_root: Path,
    dataset_idx: int,
    sigma_idx: int,
) -> list[dict[str, object]]:
    train_raw, val_raw, test_raw = real.split_batch(samples, dataset)
    train, val, test = add_real_noise_triplet(
        train_raw,
        val_raw,
        test_raw,
        noise_type=noise_type,
        sigma=sigma,
        tau=12.0,
        seed=cfg.seed + dataset_idx * 1000 + sigma_idx * 10,
    )
    condition = f"{noise_type}_{sigma:.2f}"
    model_root = fusion.ensure_dir(run_root / "results" / dataset / condition)
    rows: list[dict[str, object]] = []

    if "rawpre" in model_names:
        out_dir = fusion.ensure_dir(model_root / MODEL_ALIASES["rawpre"])
        metrics = run_rawpre(train, val, test, cfg, out_dir)
        rows.append({"model": "rawpre", "model_impl": MODEL_ALIASES["rawpre"], **metrics})

    if "raw" in model_names:
        out_dir = fusion.ensure_dir(model_root / MODEL_ALIASES["raw"])
        metrics = run_raw(train, val, test, cfg, out_dir)
        rows.append({"model": "raw", "model_impl": MODEL_ALIASES["raw"], **metrics})

    rows.extend(run_slow_variants(train, val, test, cfg, model_names, model_root))
    for row in rows:
        row["dataset"] = dataset
        row["noise_type"] = noise_type
        row["noise_sigma"] = float(sigma)
    return rows


def main() -> None:
    default_sigmas = ",".join(f"{x:.2f}" for x in np.arange(0.02, 0.40 + 1e-9, 0.02))
    parser = argparse.ArgumentParser(description="Real-data five-method robustness over colored/white noise.")
    parser.add_argument("--dataset-root", default=str(ROOT / "data" / "real"))
    parser.add_argument("--datasets", default="measles_london,csco_stock")
    parser.add_argument("--noise-types", default="colored,white")
    parser.add_argument("--noise-sigmas", default=default_sigmas)
    parser.add_argument("--models", default="two-stage,slowpre,slownpre,raw,rawpre")
    parser.add_argument("--run-name", default="real_five_method_noise_robustness_20260412")
    parser.add_argument("--n-total", type=int, default=48)
    parser.add_argument("--segment-len", type=int, default=200)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    datasets_requested = [x.strip() for x in args.datasets.split(",") if x.strip()]
    noise_types = [x.strip().lower() for x in args.noise_types.split(",") if x.strip()]
    sigmas = parse_float_list(args.noise_sigmas)
    model_names = {x.strip() for x in args.models.split(",") if x.strip()}
    invalid = sorted(model_names - set(MODEL_ALIASES))
    if invalid:
        raise ValueError(f"Unsupported model(s): {', '.join(invalid)}")

    seed_everything(int(args.seed))
    real_cfg = real.MiniConfig(seed=int(args.seed), n_total=int(args.n_total), segment_len=int(args.segment_len))
    cfg = fusion.AblationConfig(seed=int(args.seed))
    datasets = real.load_real_datasets(Path(args.dataset_root), real_cfg)
    missing = [name for name in datasets_requested if name not in datasets]
    if missing:
        raise ValueError(f"Requested dataset(s) not available: {', '.join(missing)}")
    run_root = fusion.ensure_dir(ROOT / "results" / "real_five_method_noise" / args.run_name)

    all_rows: list[dict[str, object]] = []
    for dataset_idx, dataset in enumerate(datasets_requested):
        samples = datasets[dataset]
        for noise_type in noise_types:
            for sigma_idx, sigma in enumerate(sigmas):
                rows = run_condition(
                    dataset=dataset,
                    samples=samples,
                    noise_type=noise_type,
                    sigma=float(sigma),
                    cfg=cfg,
                    model_names=model_names,
                    run_root=run_root,
                    dataset_idx=dataset_idx,
                    sigma_idx=sigma_idx,
                )
                all_rows.extend(rows)
                pd.DataFrame(all_rows).sort_values(["dataset", "noise_type", "noise_sigma", "model"]).to_csv(run_root / "summary_partial.csv", index=False)
                print(f"[done] {dataset} {noise_type} sigma={sigma:.2f} rows={len(rows)}")

    summary = pd.DataFrame(all_rows).sort_values(["dataset", "noise_type", "noise_sigma", "model"]).reset_index(drop=True)
    summary.to_csv(run_root / "summary.csv", index=False)
    mean_cols = [m for m in METRICS if m in summary.columns]
    summary.groupby(["dataset", "noise_type", "model"], as_index=False)[mean_cols].mean(numeric_only=True).to_csv(run_root / "model_means.csv", index=False)
    summary.groupby(["dataset", "noise_type", "model", "noise_sigma"], as_index=False)[mean_cols].mean(numeric_only=True).to_csv(run_root / "by_sigma.csv", index=False)
    (run_root / "README.txt").write_text(
        "models: two-stage=two_stage_pre, slowpre=slow_predict, slownpre=slow_nopre, raw=raw_noore, rawpre=raw_predict\n"
        "noise is added after train-based normalization of real-data splits; colored uses OU tau=12, white uses iid Gaussian.\n"
        f"datasets={','.join(datasets_requested)}\nnoise_types={','.join(noise_types)}\nnoise_sigmas={','.join(f'{s:.2f}' for s in sigmas)}\n",
        encoding="utf-8",
    )
    print(json.dumps({"run_dir": str(run_root), "summary_csv": str(run_root / "summary.csv"), "rows": int(summary.shape[0])}, indent=2))


if __name__ == "__main__":
    main()
