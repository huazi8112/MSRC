"""Chronology-fixed Greenland detection/localization evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.greenland_current import (
    ANALYSIS_EVENTS,
    EVENT_ROLES,
    GREENLAND_DATA,
    ROOT,
    assert_close,
    event_indices,
    load_chronology,
    load_risk,
    metrics_for_events,
)


OUTPUT = ROOT / "results" / "reported" / "greenland_detection"


def build_reference(source: Path) -> pd.DataFrame:
    published = pd.read_csv(source)
    grid = pd.read_csv(GREENLAND_DATA / "NGRIP_causal_safe_5yr.csv", usecols=["age_b2k"])
    ages = grid["age_b2k"].to_numpy(dtype=float)
    rows = []
    for row in published.itertuples(index=False):
        index = int(np.argmin(np.abs(ages - float(row.published_age_b2k))))
        rows.append(
            {
                "event": row.event_name,
                "published_onset_age_b2k": float(row.published_age_b2k),
                "mapped_onset_age_b2k": float(ages[index]),
                "event_index": index,
                "published_uncertainty_years": float(row.uncertainty_if_available),
                "reference": f"Rasmussen et al. (2014), DOI {row.source_DOI}",
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-source", type=Path)
    parser.add_argument("--risk-source", type=Path)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    full_reference_path = GREENLAND_DATA / "published_DO_reference_final.csv"
    if args.reference_source:
        full_reference = build_reference(args.reference_source)
        full_reference.to_csv(full_reference_path, index=False)
    else:
        full_reference = pd.read_csv(full_reference_path)

    chronology = full_reference.set_index("event").loc[list(ANALYSIS_EVENTS)].reset_index()
    chronology.to_csv(args.output_dir / "greenland_event_chronology.csv", index=False)
    pd.DataFrame(
        [{"event": event, "role": EVENT_ROLES[event]} for event in ANALYSIS_EVENTS]
    ).to_csv(args.output_dir / "greenland_event_split.csv", index=False)

    risk_path = args.output_dir / "greenland_continuous_risk_scores.csv"
    if args.risk_source:
        pd.read_csv(args.risk_source).to_csv(risk_path, index=False)
    risk = load_risk(risk_path)
    chronology = load_chronology(args.output_dir / "greenland_event_chronology.csv")
    auroc, auprc, mae = metrics_for_events(risk, event_indices(chronology))
    assert_close(auroc, 0.9047836870286834, "Greenland AUROC")
    assert_close(auprc, 0.8435050390036705, "Greenland AUPRC")
    assert_close(mae, 155.0, "Greenland localization MAE")
    pd.DataFrame(
        [{"auroc": auroc, "auprc": auprc, "localization_mae_years": mae, "n_events": 9}]
    ).to_csv(args.output_dir / "greenland_detection_metrics.csv", index=False)
    print(f"AUROC={auroc:.6f} AUPRC={auprc:.6f} localization_MAE={mae:.1f} years")


if __name__ == "__main__":
    main()
