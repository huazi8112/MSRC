"""Export and validate the final frozen Greenland causal-warning protocol."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from experiments.greenland_current import ROOT, assert_close


OUTPUT = ROOT / "results" / "reported" / "greenland_causal_warning"
CONFIG = ROOT / "configs" / "greenland_warning_final.json"


def import_completed(test_source: Path, branch_source: Path, feature_source: Path, background_source: Path) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    test = pd.read_csv(test_source)
    events = test.rename(
        columns={"lead_years": "first_alarm_lead_years"}
    )[["event", "first_alarm_lead_years", "lead_samples", "lead_ratio", "status"]]
    events.insert(1, "role", "test")
    events.to_csv(OUTPUT / "greenland_warning_events.csv", index=False)

    branches = pd.read_csv(branch_source)
    features = pd.read_csv(feature_source)
    for event, suffix in (("DO-2", "DO2"), ("DO-1", "DO1")):
        branch = branches[branches["event"].eq(event)].rename(
            columns={
                "relative_years_to_onset": "relative_year",
                "d18O_permille": "raw_signal",
            }
        )
        feature = features[features["event"].eq(event)].rename(
            columns={
                "relative_years_to_published_onset": "relative_year",
                "risk_score": "full_risk",
                "alarm_threshold": "adaptive_threshold",
                "slow_probability": "slow_gate",
                "threshold_pass": "full_risk_condition",
                "final_activation": "joint_alarm_condition",
            }
        )
        merged = feature.merge(
            branch[["relative_year", "raw_signal", "slow_component", "fast_residual"]],
            on="relative_year",
            how="left",
            validate="one_to_one",
        )
        merged[
            [
                "relative_year",
                "raw_signal",
                "slow_component",
                "fast_residual",
                "full_risk",
                "adaptive_threshold",
                "slow_gate",
                "full_risk_condition",
                "joint_alarm_condition",
            ]
        ].to_csv(OUTPUT / f"greenland_warning_{suffix}_timeseries.csv", index=False)

    background = pd.read_csv(background_source).rename(
        columns={"background_alarms_per_1000yr": "alarms_per_1000_background_years"}
    )
    background.to_csv(OUTPUT / "greenland_warning_background.csv", index=False)


def validate() -> None:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    expected = {
        "temporal_resolution_years": 5,
        "window_samples": 180,
        "window_years": 900,
        "slow_timescale_years": 60,
        "ema_alpha": 0.079955585370677,
        "warning_kappa": 3.0,
        "adaptive_threshold_history": 5,
        "threshold_floor": 0.58,
        "slow_gate_threshold": 0.57,
        "consecutive_trigger": 1,
        "valid_warning_horizon_years": 900,
    }
    for key, value in expected.items():
        assert_close(config[key], value, key, atol=1e-14)
    events = pd.read_csv(OUTPUT / "greenland_warning_events.csv").set_index("event")
    assert_close(events.loc["DO-2", "first_alarm_lead_years"], 655, "DO-2 lead")
    assert_close(events.loc["DO-1", "first_alarm_lead_years"], 825, "DO-1 lead")
    if not events["status"].eq("VALID").all():
        raise RuntimeError("Both held-out events must retain VALID warning status")
    background = pd.read_csv(OUTPUT / "greenland_warning_background.csv")
    final = background[background["configuration"].eq("frozen_final_tau60_kappa3")].iloc[0]
    assert_close(final["alarms_per_1000_background_years"], 18.362900715841892, "background burden")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-source", type=Path)
    parser.add_argument("--branch-source", type=Path)
    parser.add_argument("--feature-source", type=Path)
    parser.add_argument("--background-source", type=Path)
    args = parser.parse_args()
    supplied = [args.test_source, args.branch_source, args.feature_source, args.background_source]
    if any(supplied):
        if not all(supplied):
            raise ValueError("All four completed-source paths are required for import")
        import_completed(*supplied)
    validate()
    print("validated final frozen Greenland DO-2/DO-1 causal warnings")


if __name__ == "__main__":
    main()
