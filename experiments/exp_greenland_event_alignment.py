"""Build nine-event Greenland MSRC risk trajectories on a +/-1000-year grid."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from experiments.greenland_current import EVENT_ROLES, ROOT, load_chronology, load_risk


OUTPUT = ROOT / "results" / "reported" / "greenland_event_alignment"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    chronology = load_chronology()
    risk = load_risk()
    rows = []
    for onset in chronology.itertuples(index=False):
        relative = float(onset.published_onset_age_b2k) - risk["available_age_b2k"]
        keep = relative.between(-1000, 1000)
        for relative_year, score in zip(relative[keep], risk.loc[keep, "risk_score"]):
            rows.append(
                {
                    "event": onset.event,
                    "role": EVENT_ROLES[onset.event],
                    "relative_year": float(relative_year),
                    "risk_score": float(score),
                }
            )
    aligned = pd.DataFrame(rows)
    aligned.to_csv(args.output_dir / "greenland_event_aligned_risk.csv", index=False)
    aligned["relative_year"] = (aligned["relative_year"] / 5).round() * 5
    summary = aligned.groupby("relative_year", as_index=False).agg(
        median_risk_score=("risk_score", "median"),
        n_events=("event", "nunique"),
    )
    summary.to_csv(args.output_dir / "greenland_event_aligned_summary.csv", index=False)
    if summary[summary.relative_year.between(-995, 995)]["n_events"].min() != 9:
        raise RuntimeError("Event-aligned median does not contain all nine events")
    print(f"saved {len(aligned)} event-aligned risk rows")


if __name__ == "__main__":
    main()
