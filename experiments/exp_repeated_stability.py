from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


MODEL_DIRS = {
    "slow-fast": "slow-fast",
    "raw": "raw_noore",
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export per-series synthetic metrics for Prism boxplots.",
    )
    parser.add_argument(
        "--run-root",
        type=Path,
        default=Path("results/synthetic_existing_split_rc"),
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="bistable_2d_nongrad_light",
    )
    parser.add_argument(
        "--models",
        type=str,
        default="slow-fast,raw",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/repeated_stability"),
    )
    parser.add_argument(
        "--reported-table",
        type=Path,
        default=Path(
            "results/reported/figure4_repeated_stability/"
            "bistable_2d_nongrad_light_prism_long.csv"
        ),
        help="Committed fallback table used when the complete raw run is unavailable.",
    )
    return parser.parse_args()


def _load_probabilities_csv(path: Path, model: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["series_id"] = pd.to_numeric(df["series_id"], errors="coerce").astype(int)
    df["true_label"] = pd.to_numeric(df["true_label"], errors="coerce").astype(int)
    if model == "slow-fast":
        score_col = "slow_fast_probability"
        pred_col = "pred_label"
    else:
        score_col = "probability"
        pred_col = "pred_label"
    df = df[df["true_label"] >= 0].copy()
    df["score"] = pd.to_numeric(df[score_col], errors="coerce")
    df["pred_label_clean"] = pd.to_numeric(df[pred_col], errors="coerce").fillna(0).astype(int)
    return df[["series_id", "true_label", "score", "pred_label_clean"]].copy()


def _per_series_classification_metrics(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | int]] = []
    for series_id, g in df.groupby("series_id", sort=True):
        y_true = g["true_label"].to_numpy(dtype=int)
        y_score = g["score"].to_numpy(dtype=float)
        y_pred = g["pred_label_clean"].to_numpy(dtype=int)
        valid = np.isfinite(y_score)
        y_true = y_true[valid]
        y_score = y_score[valid]
        y_pred = y_pred[valid]
        if len(y_true) == 0:
            continue
        unique = np.unique(y_true)
        auroc = np.nan
        if len(unique) > 1:
            auroc = float(roc_auc_score(y_true, y_score))
        auprc = float(average_precision_score(y_true, y_score))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        rows.append(
            {
                "series_id": int(series_id),
                "auroc": auroc,
                "auprc": auprc,
                "f1": f1,
            }
        )
    return pd.DataFrame(rows)


def _load_mae(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["series_id"] = pd.to_numeric(df["series_id"], errors="coerce").astype(int)
    df["localization_mae"] = pd.to_numeric(df["localization_mae"], errors="coerce")
    return df[["series_id", "localization_mae"]].rename(columns={"localization_mae": "mae"})


def _sigma_from_name(name: str) -> float:
    return float(name.replace("sigma_", ""))


def _wide_for_metric(long_df: pd.DataFrame, metric: str) -> pd.DataFrame:
    wide = long_df.pivot_table(
        index="series_id",
        columns=["noise_sigma", "model"],
        values=metric,
        aggfunc="first",
    )
    wide = wide.sort_index(axis=1, level=[0, 1])
    wide.columns = [f"sigma_{sigma:.2f}_{model}" for sigma, model in wide.columns]
    wide = wide.reset_index()
    return wide


def main() -> None:
    args = _parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    dataset_dir = args.run_root / "results" / args.dataset
    if dataset_dir.exists():
        sigma_dirs = sorted(
            [p for p in dataset_dir.iterdir() if p.is_dir() and p.name.startswith("sigma_")],
            key=lambda p: _sigma_from_name(p.name),
        )
        all_rows: list[pd.DataFrame] = []
        for sigma_dir in sigma_dirs:
            sigma = _sigma_from_name(sigma_dir.name)
            for model in models:
                model_dir = sigma_dir / MODEL_DIRS[model]
                probs_path = model_dir / "window_probabilities.csv"
                loc_path = model_dir / "localization.csv"
                probs = _load_probabilities_csv(probs_path, model=model)
                cls = _per_series_classification_metrics(probs)
                mae = _load_mae(loc_path)
                merged = cls.merge(mae, on="series_id", how="inner")
                merged["dataset"] = args.dataset
                merged["noise_sigma"] = sigma
                merged["model"] = model
                all_rows.append(merged)
        long_df = pd.concat(all_rows, ignore_index=True)
    else:
        long_df = pd.read_csv(args.reported_table)
        long_df = long_df[
            long_df["dataset"].eq(args.dataset) & long_df["model"].isin(models)
        ].copy()
    long_df = long_df[["dataset", "noise_sigma", "model", "series_id", "auroc", "auprc", "f1", "mae"]]
    long_df = long_df.sort_values(["noise_sigma", "model", "series_id"])

    long_path = args.output_dir / f"{args.dataset}_prism_long.csv"
    long_df.to_csv(long_path, index=False)

    for metric in ["auroc", "auprc", "f1", "mae"]:
        wide = _wide_for_metric(long_df, metric)
        wide_path = args.output_dir / f"{args.dataset}_{metric}_prism_wide.csv"
        wide.to_csv(wide_path, index=False)

    print(f"Saved Prism long table to: {long_path}")
    for metric in ["auroc", "auprc", "f1", "mae"]:
        print(f"Saved {metric} wide table to: {args.output_dir / f'{args.dataset}_{metric}_prism_wide.csv'}")
    print(f"Rows exported: {len(long_df)}")


if __name__ == "__main__":
    main()
