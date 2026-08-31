"""Build compact plot tables from the retained raw experiment summaries."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REPORTED = ROOT / "results" / "reported"


def build_figure2() -> None:
    path = REPORTED / "figure2_baseline_comparison" / "fig3_offline_detection_wide.csv"
    frame = pd.read_csv(path)
    plot = frame[
        (frame["dataset"] == "bistable_2d_nongrad_light")
        & frame["sigma"].round(2).isin((0.10, 0.40))
    ].copy()
    plot.to_csv(path.parent / "plot_data.csv", index=False)


def build_figure3() -> None:
    path = REPORTED / "figure3_robustness_ablation" / "summary.csv"
    frame = pd.read_csv(path)
    bins = [(0.02, 0.10), (0.12, 0.20), (0.22, 0.30), (0.32, 0.40), (0.42, 0.50)]
    public_names = {
        "slow-fast": "MSRC",
        "raw": "raw",
        "raw-pre": "raw-pre",
        "slow-only": "slow-only",
        "slow-only-pre": "slow-only-pre",
    }
    rows: list[dict[str, object]] = []
    for lower, upper in bins:
        subset = frame[
            (frame["noise_sigma"] >= lower - 1e-12)
            & (frame["noise_sigma"] <= upper + 1e-12)
        ]
        for (dataset, model), group in subset.groupby(["dataset", "model"]):
            row: dict[str, object] = {
                "dataset": dataset,
                "noise_bin": f"{lower:.2f}-{upper:.2f}",
                "source_model": model,
                "display_model": public_names.get(model, model),
                "n_noise_levels": int(group.shape[0]),
            }
            for metric in ("auroc", "auprc", "event_mae"):
                row[f"{metric}_mean"] = float(group[metric].mean())
                row[f"{metric}_sd"] = float(group[metric].std(ddof=1))
            rows.append(row)
    pd.DataFrame(rows).to_csv(path.parent / "plot_data_binned.csv", index=False)


def build_figure5() -> None:
    path = REPORTED / "figure5_causal_early_warning" / "summary.csv"
    frame = pd.read_csv(path)
    selected_sigmas = (0.10, 0.14, 0.24, 0.32, 0.34)
    selected = frame[
        frame["model"].isin(["split_warning_rc", "ewsnet", "pelt"])
        & frame["noise_sigma"].round(2).isin(selected_sigmas)
    ].copy()
    selected.to_csv(path.parent / "plot_data_panel_a.csv", index=False)


def build_figure7() -> None:
    path = REPORTED / "figure7_real_world" / "summary.csv"
    frame = pd.read_csv(path)
    frame.to_csv(path.parent / "plot_data.csv", index=False)


def main() -> None:
    build_figure2()
    build_figure3()
    build_figure5()
    build_figure7()
    print("Rebuilt compact reported plot tables.")


if __name__ == "__main__":
    main()
