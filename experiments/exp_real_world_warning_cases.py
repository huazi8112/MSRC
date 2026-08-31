"""Export the London and CSCO case-level warning records used in Supplementary."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from experiments.greenland_current import ROOT


OUTPUT = ROOT / "results" / "reported" / "real_world_warning_cases"


def import_completed(source: Path) -> pd.DataFrame:
    audit = pd.read_csv(source)
    rows = []
    london = audit[audit["dataset"].eq("London measles") & audit["segment_id"].eq(0)].iloc[0]
    rows.append(
        {
            "dataset": "London measles",
            "segment_id": int(london.segment_id),
            "stored_center_lead_steps": float(london.lead_steps),
            "causal_available_lead_steps": float(london.tp - london.alarm_t),
            "unit": "sampling step",
            "status": "late alarm",
            "timing_note": "held-out alarm; complete-window available_t",
        }
    )
    csco = audit[audit["dataset"].eq("CSCO stock / price-volume")].copy()
    csco["causal_available_lead_steps"] = csco["lead_steps"] - 12
    csco = csco[csco["causal_available_lead_steps"] > 0]
    for row in csco.itertuples(index=False):
        rows.append(
            {
                "dataset": "CSCO",
                "segment_id": int(row.segment_id),
                "stored_center_lead_steps": float(row.lead_steps),
                "causal_available_lead_steps": float(row.causal_available_lead_steps),
                "unit": "trading day",
                "status": "pre-event alarm",
                "timing_note": "12-step complete-window availability correction applied",
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--import-completed", type=Path)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "real_world_warning_cases.csv"
    frame = import_completed(args.import_completed) if args.import_completed else pd.read_csv(output)
    london = frame[frame.dataset.eq("London measles")]
    csco = frame[frame.dataset.eq("CSCO")]
    if len(london) != 1 or float(london.iloc[0].causal_available_lead_steps) != -13:
        raise RuntimeError("London held-out -13-step alarm record changed")
    if csco.causal_available_lead_steps.min() != 4 or csco.causal_available_lead_steps.max() != 47:
        raise RuntimeError("CSCO corrected positive lead range must remain 4-47 trading days")
    frame.to_csv(output, index=False)
    print(f"saved {len(frame)} Supplementary case-level warning records")


if __name__ == "__main__":
    main()
