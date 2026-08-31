"""Constrained pseudo-event significance test on the frozen Greenland risk stream."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.greenland_current import (
    GREENLAND_DATA,
    NULL_SEED,
    ROOT,
    constrained_pseudo_event_sets,
    event_indices,
    load_chronology,
    load_risk,
    metrics_for_events,
)


OUTPUT = ROOT / "results" / "reported" / "greenland_pseudo_event_significance"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-null", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=NULL_SEED)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.n_null != 1000:
        raise ValueError("The paper protocol requires exactly 1000 null realizations")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    chronology = load_chronology()
    risk = load_risk()
    n_steps = len(pd.read_csv(GREENLAND_DATA / "NGRIP_causal_safe_5yr.csv", usecols=["age_b2k"]))
    age_grid = pd.read_csv(GREENLAND_DATA / "NGRIP_causal_safe_5yr.csv", usecols=["age_b2k"])["age_b2k"].to_numpy()
    pseudo_sets = constrained_pseudo_event_sets(chronology, n_steps, n_null=args.n_null, seed=args.seed)
    rows = []
    for realization, pseudo in enumerate(pseudo_sets, start=1):
        auroc, auprc, mae = metrics_for_events(risk, pseudo)
        rows.append(
            {
                "pseudo_event_id": realization,
                "auroc": auroc,
                "auprc": auprc,
                "localization_mae_years": mae,
                "pseudo_event_indices": ";".join(map(str, pseudo)),
                "pseudo_event_ages_b2k": ";".join(f"{age_grid[i]:.1f}" for i in pseudo),
            }
        )
    null = pd.DataFrame(rows)
    null.to_csv(args.output_dir / "greenland_pseudo_event_metrics.csv", index=False)
    observed_values = dict(
        zip(("auroc", "auprc", "localization_mae_years"), metrics_for_events(risk, event_indices(chronology)))
    )
    summary_rows = []
    for metric, observed in observed_values.items():
        values = null[metric].to_numpy(dtype=float)
        n_extreme = int(np.sum(values <= observed) if metric == "localization_mae_years" else np.sum(values >= observed))
        summary_rows.append(
            {
                "observed_metric": metric,
                "observed_value": observed,
                "n_null": len(values),
                "n_extreme": n_extreme,
                "empirical_p": (n_extreme + 1) / (len(values) + 1),
            }
        )
    summary = pd.DataFrame(summary_rows)
    if not summary["empirical_p"].eq(1 / 1001).all():
        raise RuntimeError("Frozen pseudo-event significance values did not reproduce")
    summary.to_csv(args.output_dir / "greenland_pseudo_event_summary.csv", index=False)
    print("generated 1000 constrained pseudo-event sets; all empirical p-values=1/1001")


if __name__ == "__main__":
    main()
