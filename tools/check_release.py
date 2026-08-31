from __future__ import annotations

import ast
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MAIN_FIGURES = (
    "fig1_framework",
    "fig2_baseline_comparison",
    "fig3_robustness_ablation",
    "fig4_repeated_stability",
    "fig5_causal_early_warning",
    "fig6_parameter_sensitivity",
    "fig7_real_world",
    "fig8_ice_core_case",
)
REQUIRED = (
    "README.md",
    "MODIFICATION_REPORT.md",
    "LICENSE",
    "CITATION.cff",
    "pyproject.toml",
    "core/multiscale.py",
    "core/prediction_augmented_rctpd.py",
    "baselines/rc_tpd.py",
    "baselines/ewsnet.py",
    "baselines/pelt.py",
    "ablations/raw.py",
    "ablations/raw_pre.py",
    "ablations/slow_only.py",
    "ablations/slow_only_pre.py",
    "experiments/exp_baseline_comparison.py",
    "experiments/exp_robustness_ablation.py",
    "experiments/run_ablation.py",
    "experiments/exp_initialization_robustness.py",
    "experiments/exp_model_specification_robustness.py",
    "experiments/exp_greenland_regularization.py",
    "experiments/exp_greenland_detection.py",
    "experiments/exp_greenland_pseudo_event.py",
    "experiments/exp_greenland_warning.py",
    "experiments/exp_greenland_event_alignment.py",
    "experiments/exp_real_world_warning_cases.py",
    "experiments/greenland_current.py",
    "data/MANIFEST.csv",
    "data/raw/real/greenland_highres/NGRIP_d18O_and_dust_5cm.xls",
    "data/raw/real/greenland_highres/NGRIP_regular_5yr.csv",
    "data/raw/real/greenland_highres/published_DO_reference_final.csv",
    "results/reported/MANIFEST.csv",
    "results/reported/figure3_robustness_ablation/delong_auroc_bh_fdr.csv",
    "results/reported/figure4_repeated_stability/delong_auroc_bh_fdr.csv",
    "results/reported/initialization_robustness/initialization_robustness_runs.csv",
    "results/reported/initialization_robustness/initialization_robustness_summary.csv",
    "results/reported/model_specification_robustness/model_specification_results.csv",
    "results/reported/greenland_temporal_regularization/regularization_summary.csv",
    "results/reported/greenland_detection/greenland_detection_metrics.csv",
    "results/reported/greenland_detection/greenland_continuous_risk_scores.csv",
    "results/reported/greenland_pseudo_event_significance/greenland_pseudo_event_metrics.csv",
    "results/reported/greenland_pseudo_event_significance/greenland_pseudo_event_summary.csv",
    "results/reported/greenland_causal_warning/greenland_warning_events.csv",
    "results/reported/greenland_event_alignment/greenland_event_aligned_summary.csv",
    "results/reported/real_world_warning_cases/real_world_warning_cases.csv",
    "images/MANIFEST.csv",
    "images/README.md",
    "images/FIGURE_INVENTORY.md",
    "images/supplementary/figs1_fast_branch_early_warning.png",
    "images/supplementary/figs2_additional_warning_cases.png",
    "images/supplementary/initialization_robustness.png",
    "images/supplementary/model_specification_robustness.png",
    "images/supplementary/greenland_temporal_regularization.png",
    "images/supplementary/greenland_pseudo_event_significance.png",
    "images/supplementary/greenland_event_aligned_risk.png",
    "images/supplementary/greenland_causal_warning_DO2_DO1.png",
    "docs/EXPERIMENTS.md",
    "docs/REFERENCES.md",
) + tuple(
    f"images/{basename}.{extension}"
    for basename in MAIN_FIGURES
    for extension in ("png", "pdf", "svg")
) + tuple(f"images/source/{basename}.ai" for basename in MAIN_FIGURES)
FORBIDDEN_TEXT = ("G:\\mamba", "C:\\Users", "rc_tpd_repro", "synthetic_suite_baselines")
MARKDOWN_LINK = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def main() -> None:
    missing = [path for path in REQUIRED if not (ROOT / path).is_file()]
    if missing:
        raise SystemExit(f"Missing release files: {missing}")

    violations: list[str] = []
    for path in ROOT.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        ast.parse(text, filename=str(path))

    public_text_suffixes = {".py", ".md", ".json", ".toml", ".cff", ".txt", ".csv"}
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in public_text_suffixes:
            continue
        if path.resolve() == Path(__file__).resolve():
            continue
        text = path.read_text(encoding="utf-8-sig")
        for token in FORBIDDEN_TEXT:
            if token in text:
                violations.append(f"{path.relative_to(ROOT)} contains {token!r}")

    for path in ROOT.rglob("*.md"):
        text = path.read_text(encoding="utf-8-sig")
        for raw_target in MARKDOWN_LINK.findall(text):
            target = raw_target.strip().strip("<>").split("#", 1)[0]
            if not target or "://" in target or target.startswith(("mailto:", "#")):
                continue
            resolved = (path.parent / target).resolve()
            if not resolved.exists():
                violations.append(
                    f"{path.relative_to(ROOT)} has broken local link {raw_target!r}"
                )
    if violations:
        raise SystemExit("\n".join(violations))

    print("MSRC release structure and Python syntax checks passed.")


if __name__ == "__main__":
    main()
