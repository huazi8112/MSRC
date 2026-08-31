from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]

OUT_INVENTORY = ROOT / "delong_score_inventory.csv"
OUT_TESTS = ROOT / "delong_auroc_tests.csv"
OUT_INTERPRETATION = ROOT / "delong_interpretation.md"
OUT_MISSING = ROOT / "delong_missing_data_report.md"

SEARCHED_PATHS = ["results"]
SEARCH_KEYWORDS = [
    "fig2",
    "fig3",
    "real",
    "measles",
    "CSCO",
    "baseline",
    "score",
    "prob",
    "prediction",
    "risk",
    "y_true",
    "label",
    "window",
]

MODEL_MAP = {
    "MSRC": "MSRC",
    "msrc": "MSRC",
    "slow-fast": "MSRC",
    "two_stage_pre": "MSRC",
    "two-stage": "MSRC",
    "two-stage-unified": "MSRC",
    "split_warning_rc": "MSRC",
    "raw": "raw",
    "rc-raw": "raw",
    "raw_rc": "raw",
    "raw_noore": "raw",
    "raw-pre": "raw-pre",
    "raw_predict": "raw-pre",
    "slow-only": "slow-only",
    "slow_nopre": "slow-only",
    "slow-only-pre": "slow-only-pre",
    "slow_predict": "slow-only-pre",
    "slow_sep_predict_rc": "slow-only-pre",
    "EWSNET": "EWSNet",
    "ewsnet": "EWSNet",
    "EWSNet": "EWSNet",
    "pelt": "PELT",
    "PELT": "PELT",
    "rnn": "RNN",
    "RNN": "RNN",
    "lstm": "LSTM",
    "LSTM": "LSTM",
    "RC-TPD": "RC-TPD",
    "rc_tpd": "RC-TPD",
}

INVENTORY_COLUMNS = [
    "section",
    "figure",
    "dataset",
    "condition",
    "noise_level",
    "model_original",
    "model_unified",
    "has_y_true",
    "has_score",
    "has_sample_id",
    "n_samples",
    "n_positive",
    "n_negative",
    "score_file",
    "y_true_column",
    "score_column",
    "sample_id_column",
    "available_columns",
    "notes",
]

TEST_COLUMNS = [
    "section",
    "figure",
    "dataset",
    "condition",
    "noise_level",
    "model_a",
    "model_b",
    "n_samples",
    "n_positive",
    "n_negative",
    "auc_a",
    "auc_b",
    "delta_auc",
    "p_value",
    "p_adjusted_holm",
    "significant",
    "data_status",
    "score_file_a",
    "score_file_b",
    "alignment_key",
    "notes",
]


@dataclass(frozen=True)
class ModelSpec:
    original: str
    file_path: Path | None
    score_col: str | None = None
    y_col: str | None = None
    sample_cols: tuple[str, ...] = ()
    summary_auc: float | None = None
    notes: str = ""

    @property
    def unified(self) -> str:
        return MODEL_MAP.get(self.original, self.original)


@dataclass(frozen=True)
class ComparisonSpec:
    section: str
    figure: str
    dataset: str
    condition: str
    noise_level: str
    correction_group: str
    model_a: ModelSpec
    model_b: ModelSpec


@dataclass
class ScoreData:
    spec: ModelSpec
    status: str
    df: pd.DataFrame | None
    y_col: str
    score_col: str
    sample_cols: tuple[str, ...]
    notes: str


def rel(path: Path | None) -> str:
    if path is None:
        return ""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def unified(name: str) -> str:
    return MODEL_MAP.get(name, name)


def first_existing(paths: Iterable[Path]) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def read_summary_auc(summary_file: Path, dataset_col: str, dataset: str, model_col: str, model: str, noise_col: str | None = None, noise: float | None = None) -> float | None:
    if not summary_file.exists():
        return None
    df = pd.read_csv(summary_file)
    mask = df[dataset_col].astype(str).eq(dataset) & df[model_col].astype(str).eq(model)
    if noise_col is not None and noise is not None:
        mask &= np.isclose(pd.to_numeric(df[noise_col], errors="coerce"), noise)
    sub = df[mask]
    if sub.empty or "auroc" not in sub.columns and "AUROC" not in sub.columns:
        return None
    col = "auroc" if "auroc" in sub.columns else "AUROC"
    return float(pd.to_numeric(sub.iloc[0][col], errors="coerce"))


def choose_y_col(columns: Iterable[str], preferred: str | None = None) -> str:
    cols = list(columns)
    if preferred and preferred in cols:
        return preferred
    for col in ["y_true", "label", "target", "gt", "true_label"]:
        if col in cols:
            return col
    return ""


def choose_score_col(columns: Iterable[str], preferred: str | None = None) -> str:
    cols = list(columns)
    if preferred and preferred in cols:
        return preferred
    for col in [
        "slow_fast_probability",
        "event_score_after_rerank",
        "slow_probability",
        "probability",
        "pred_prob",
        "risk_score",
        "p_det",
        "y_score",
        "score",
    ]:
        if col in cols:
            return col
    return ""


def choose_sample_cols(columns: Iterable[str], preferred: tuple[str, ...] = ()) -> tuple[str, ...]:
    cols = list(columns)
    if preferred and all(c in cols for c in preferred):
        return preferred
    candidates = [
        ("sample_id",),
        ("window_id",),
        ("segment_id", "center_idx"),
        ("series_id", "center_idx"),
        ("series_id", "score_index"),
        ("series_id", "window_start"),
    ]
    for cand in candidates:
        if all(c in cols for c in cand):
            return cand
    return ()


def load_score_data(spec: ModelSpec) -> ScoreData:
    if spec.file_path is None or not spec.file_path.exists():
        return ScoreData(spec, "insufficient_raw_scores", None, "", "", (), "score file not found")
    try:
        df = pd.read_csv(spec.file_path)
    except Exception as exc:
        return ScoreData(spec, "insufficient_raw_scores", None, "", "", (), f"could not read score file: {exc}")
    y_col = choose_y_col(df.columns, spec.y_col)
    score_col = choose_score_col(df.columns, spec.score_col)
    sample_cols = choose_sample_cols(df.columns, spec.sample_cols)
    notes = []
    if not y_col:
        return ScoreData(spec, "missing_y_true", df, "", score_col, sample_cols, "no y_true/label/target/gt/true_label column")
    if not score_col:
        return ScoreData(spec, "missing_score", df, y_col, "", sample_cols, "no continuous score/probability/risk column")
    y = pd.to_numeric(df[y_col], errors="coerce")
    score = pd.to_numeric(df[score_col], errors="coerce")
    valid = y.notna() & score.notna() & (y >= 0)
    df = df.loc[valid].copy()
    df[y_col] = pd.to_numeric(df[y_col], errors="coerce").astype(int)
    df[score_col] = pd.to_numeric(df[score_col], errors="coerce")
    if df.empty:
        return ScoreData(spec, "missing_y_true", df, y_col, score_col, sample_cols, "no valid rows after dropping negative/NaN labels and NaN scores")
    n_unique = df[score_col].nunique(dropna=True)
    if n_unique <= 2:
        return ScoreData(spec, "hard_labels_only", df, y_col, score_col, sample_cols, f"score has only {n_unique} unique values")
    if df[y_col].nunique() < 2:
        return ScoreData(spec, "single_class_y_true", df, y_col, score_col, sample_cols, "y_true has a single class")
    if not sample_cols:
        notes.append("no explicit sample/window id columns found; row-order alignment may be attempted only if y_true sequences match")
    if spec.notes:
        notes.append(spec.notes)
    return ScoreData(spec, "ok", df, y_col, score_col, sample_cols, "; ".join(notes))


def inventory_row(section: str, figure: str, dataset: str, condition: str, noise: str, data: ScoreData) -> dict:
    df = data.df
    y_vals = pd.Series(dtype=float)
    if df is not None and data.y_col:
        y_vals = pd.to_numeric(df[data.y_col], errors="coerce")
        y_vals = y_vals[y_vals >= 0].dropna()
    return {
        "section": section,
        "figure": figure,
        "dataset": dataset,
        "condition": condition,
        "noise_level": noise,
        "model_original": data.spec.original,
        "model_unified": data.spec.unified,
        "has_y_true": bool(data.y_col),
        "has_score": bool(data.score_col),
        "has_sample_id": bool(data.sample_cols),
        "n_samples": int(len(y_vals)) if len(y_vals) else "",
        "n_positive": int((y_vals == 1).sum()) if len(y_vals) else "",
        "n_negative": int((y_vals == 0).sum()) if len(y_vals) else "",
        "score_file": rel(data.spec.file_path),
        "y_true_column": data.y_col,
        "score_column": data.score_col,
        "sample_id_column": ";".join(data.sample_cols),
        "available_columns": ";".join(df.columns) if df is not None else "",
        "notes": data.notes or data.status,
    }


def compute_midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    sorted_x = x[order]
    n = len(x)
    midranks = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        midranks[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    out = np.empty(n, dtype=float)
    out[order] = midranks
    return out


def fast_delong(predictions_sorted: np.ndarray, n_pos: int) -> tuple[np.ndarray, np.ndarray]:
    m = n_pos
    n = predictions_sorted.shape[1] - m
    pos = predictions_sorted[:, :m]
    neg = predictions_sorted[:, m:]
    k = predictions_sorted.shape[0]
    tx = np.empty((k, m), dtype=float)
    ty = np.empty((k, n), dtype=float)
    tz = np.empty((k, m + n), dtype=float)
    for r in range(k):
        tx[r] = compute_midrank(pos[r])
        ty[r] = compute_midrank(neg[r])
        tz[r] = compute_midrank(predictions_sorted[r])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    cov = sx / m + sy / n
    return aucs, np.atleast_2d(cov)


def delong_pvalue(y_true: np.ndarray, score_a: np.ndarray, score_b: np.ndarray) -> tuple[float, float, float]:
    order = np.argsort(-y_true)
    y_sorted = y_true[order]
    n_pos = int(np.sum(y_sorted == 1))
    preds = np.vstack([score_a, score_b])[:, order]
    aucs, cov = fast_delong(preds, n_pos)
    diff = aucs[0] - aucs[1]
    var = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var <= 0 or not np.isfinite(var):
        p = 1.0 if abs(diff) < 1e-15 else 0.0
    else:
        z = abs(diff) / math.sqrt(var)
        p = math.erfc(z / math.sqrt(2.0))
    return float(aucs[0]), float(aucs[1]), float(p)


def align_pair(a: ScoreData, b: ScoreData) -> tuple[str, str, pd.DataFrame | None]:
    if a.status != "ok":
        return a.status, a.notes, None
    if b.status != "ok":
        return b.status, b.notes, None
    assert a.df is not None and b.df is not None
    common_sample_cols = tuple(c for c in a.sample_cols if c in b.sample_cols)
    if common_sample_cols:
        left = a.df[list(common_sample_cols) + [a.y_col, a.score_col]].copy()
        right = b.df[list(common_sample_cols) + [b.y_col, b.score_col]].copy()
        left.columns = list(common_sample_cols) + ["y_a", "score_a"]
        right.columns = list(common_sample_cols) + ["y_b", "score_b"]
        merge_cols = list(common_sample_cols)
        if left.duplicated(merge_cols).any() or right.duplicated(merge_cols).any():
            left["_occurrence"] = left.groupby(merge_cols).cumcount()
            right["_occurrence"] = right.groupby(merge_cols).cumcount()
            merge_cols = merge_cols + ["_occurrence"]
        merged = left.merge(right, on=merge_cols, how="inner", validate="one_to_one")
        if len(merged) != len(left) or len(merged) != len(right):
            return "unaligned_samples", f"sample-id merge on {merge_cols} kept {len(merged)} of {len(left)}/{len(right)} rows", None
        if not np.array_equal(merged["y_a"].to_numpy(), merged["y_b"].to_numpy()):
            return "unaligned_samples", f"y_true mismatch after sample-id merge on {merge_cols}", None
        merged["y"] = merged["y_a"].astype(int)
        return "ok", ";".join(merge_cols), merged[["y", "score_a", "score_b"]]
    if len(a.df) == len(b.df) and np.array_equal(a.df[a.y_col].to_numpy(), b.df[b.y_col].to_numpy()):
        merged = pd.DataFrame(
            {
                "y": a.df[a.y_col].to_numpy(dtype=int),
                "score_a": a.df[a.score_col].to_numpy(dtype=float),
                "score_b": b.df[b.score_col].to_numpy(dtype=float),
            }
        )
        return "ok", "row_order_with_identical_y_true_sequence", merged
    return "unaligned_samples", "no common sample id and row-order y_true sequences differ", None


def holm_adjust(rows: list[dict]) -> None:
    groups: dict[str, list[dict]] = {}
    for row in rows:
        if row["data_status"] == "ok" and row.get("_correction_group") and row.get("p_value") not in ("", None):
            groups.setdefault(row["_correction_group"], []).append(row)
    for group_rows in groups.values():
        ordered = sorted(group_rows, key=lambda r: float(r["p_value"]))
        m = len(ordered)
        prev = 0.0
        for i, row in enumerate(ordered):
            adj = min(1.0, (m - i) * float(row["p_value"]))
            adj = max(prev, adj)
            row["p_adjusted_holm"] = adj
            row["significant"] = bool(adj < 0.05)
            prev = adj


def find_fig2_specs() -> list[ComparisonSpec]:
    base = ROOT / "results/fig2_baseline_comparison"
    summary = base / "fig3_offline_detection_wide.csv"
    specs = []
    dataset = "bistable_2d_nongrad_light"
    for sigma, condition, group, baselines in [
        (0.10, "low-noise baseline comparison; confirmed sigma=0.10 from result table/file path", "Fig. 2 low-noise condition", ["ewsnet", "lstm", "rc_tpd"]),
        (0.40, "high-noise baseline comparison; confirmed sigma=0.40 from result table/file path", "Fig. 2 high-noise condition", ["lstm", "ewsnet", "rc_tpd"]),
    ]:
        msrc_path = base / f"model_outputs/{dataset}/sigma_{sigma:.2f}/msrc/window_probabilities.csv"
        msrc_auc = read_summary_auc(summary, "dataset", dataset, "method", "MSRC", "sigma", sigma)
        model_a = ModelSpec("msrc", msrc_path, "slow_fast_probability", "true_label", summary_auc=msrc_auc)
        for b in baselines:
            if b in {"lstm", "rnn"}:
                path = base / f"data/{dataset}/sigma_{sigma:.2f}/{b}/window_probabilities.csv"
                score_col = "probability"
                method = b.upper()
            elif b == "rc_tpd":
                path = base / f"model_outputs/{dataset}/sigma_{sigma:.2f}/rc_tpd/window_probabilities.csv"
                score_col = None
                method = "RC-TPD"
            else:
                path = base / f"model_outputs/{dataset}/sigma_{sigma:.2f}/{b}/window_probabilities.csv"
                score_col = "probability"
                method = b
            auc = read_summary_auc(summary, "dataset", dataset, "method", method if method != "ewsnet" else "EWSNet", "sigma", sigma)
            specs.append(
                ComparisonSpec(
                    "Fig.2 baseline comparison",
                    "Fig. 2",
                    dataset,
                    condition,
                    f"{sigma:.2f}",
                    group,
                    model_a,
                    ModelSpec(method, path, score_col, "true_label", summary_auc=auc),
                )
            )
    return specs


def find_fig3_specs() -> list[ComparisonSpec]:
    root = ROOT / "results/robustness_ablation"
    summary = root / "summary.csv"
    specs = []
    for dataset, group in [
        ("bistable_2d_nongrad_light", "Fig. 3 2D highest-noise supplementary checks"),
        ("tilted_bistable", "Fig. 3 tilted highest-noise supplementary checks"),
    ]:
        sigma = 0.50
        condition = "highest concrete colored-noise sigma available in ablation run; sigma=0.50; source run has all five raw score files"
        msrc_path = root / f"results/{dataset}/sigma_{sigma:.2f}/two_stage_pre/window_probabilities.csv"
        msrc_auc = read_summary_auc(summary, "dataset_name", dataset, "model", "two_stage_pre", "noise_sigma", sigma)
        model_a = ModelSpec("two_stage_pre", msrc_path, "probability", "true_label", ("series_id", "center_idx"), msrc_auc)
        for model in ["slow_predict", "raw_predict", "raw_noore"]:
            path = root / f"results/{dataset}/sigma_{sigma:.2f}/{model}/window_probabilities.csv"
            auc = read_summary_auc(summary, "dataset_name", dataset, "model", model, "noise_sigma", sigma)
            specs.append(
                ComparisonSpec(
                    "Fig.3 robustness / ablation supplementary checks",
                    "Fig. 3",
                    dataset,
                    condition,
                    f"{sigma:.2f}",
                    group,
                    model_a,
                    ModelSpec(model, path, "probability", "true_label", ("series_id", "center_idx"), auc),
                )
            )
    return specs


def find_real_specs() -> list[ComparisonSpec]:
    root = ROOT / "results/real_world"
    summary = root / "summary.csv"
    specs = []
    for dataset, baselines, group in [
        ("measles_london", ["rc-raw", "lstm", "rnn", "ewsnet", "pelt"], "Fig. 7 London measles"),
        ("csco_stock", ["ewsnet", "rc-raw", "lstm", "rnn", "pelt"], "Fig. 7 CSCO"),
    ]:
        condition = "real no-noise offline detection; colored_0.000"
        msrc_path = root / f"results/{dataset}/colored_0.000/two-stage/window_probabilities.csv"
        msrc_auc = read_summary_auc(summary, "dataset", dataset, "model", "two-stage", "noise_sigma", 0.0)
        model_a = ModelSpec("two-stage", msrc_path, "slow_probability", "true_label", ("series_id", "center_idx"), msrc_auc)
        for model in baselines:
            if model in {"lstm", "rnn"}:
                path = root / f"data/{dataset}/colored_0.000/{model}/window_probabilities.csv"
                score_col = "probability"
            else:
                path = root / f"results/{dataset}/colored_0.000/{model}/window_probabilities.csv"
                score_col = "probability"
            auc = read_summary_auc(summary, "dataset", dataset, "model", model, "noise_sigma", 0.0)
            specs.append(
                ComparisonSpec(
                    "Fig.7 real-world datasets",
                    "Fig. 7",
                    dataset,
                    condition,
                    "0.000",
                    group,
                    model_a,
                    ModelSpec(model, path, score_col, "true_label", ("series_id", "center_idx"), auc),
                )
            )
    return specs


def make_specs() -> list[ComparisonSpec]:
    return find_real_specs() + find_fig2_specs() + find_fig3_specs()


def auc_mismatch_note(data: ScoreData, auc: float | None) -> str:
    if data.status != "ok" or data.df is None or data.spec.summary_auc is None:
        return ""
    y = data.df[data.y_col].to_numpy(dtype=int)
    score = data.df[data.score_col].to_numpy(dtype=float)
    calc = float(roc_auc_score(y, score))
    if abs(calc - float(data.spec.summary_auc)) > 5e-3:
        return f"auc_mismatch_with_summary: computed {calc:.6g} vs summary {float(data.spec.summary_auc):.6g}"
    return f"computed AUC matches summary within tolerance: {calc:.6g}"


def test_comparison(spec: ComparisonSpec, data_a: ScoreData, data_b: ScoreData) -> dict:
    status, alignment, merged = align_pair(data_a, data_b)
    base = {
        "section": spec.section,
        "figure": spec.figure,
        "dataset": spec.dataset,
        "condition": spec.condition,
        "noise_level": spec.noise_level,
        "model_a": "MSRC",
        "model_b": data_b.spec.unified,
        "n_samples": "",
        "n_positive": "",
        "n_negative": "",
        "auc_a": "",
        "auc_b": "",
        "delta_auc": "",
        "p_value": "",
        "p_adjusted_holm": "",
        "significant": "",
        "data_status": status,
        "score_file_a": rel(data_a.spec.file_path),
        "score_file_b": rel(data_b.spec.file_path),
        "alignment_key": alignment if status == "ok" else "",
        "notes": "",
        "_correction_group": spec.correction_group,
    }
    notes = [x for x in [data_a.notes, data_b.notes] if x]
    notes.extend([x for x in [auc_mismatch_note(data_a, None), auc_mismatch_note(data_b, None)] if x])
    if status != "ok" or merged is None:
        base["notes"] = "; ".join(notes + [alignment])
        return base
    y = merged["y"].to_numpy(dtype=int)
    score_a = merged["score_a"].to_numpy(dtype=float)
    score_b = merged["score_b"].to_numpy(dtype=float)
    if len(np.unique(y)) < 2:
        base["data_status"] = "single_class_y_true"
        base["notes"] = "; ".join(notes + ["aligned y_true has a single class"])
        return base
    if len(np.unique(score_a)) <= 2 or len(np.unique(score_b)) <= 2:
        base["data_status"] = "hard_labels_only"
        base["notes"] = "; ".join(notes + ["one aligned score vector has <=2 unique values"])
        return base
    auc_a, auc_b, p = delong_pvalue(y, score_a, score_b)
    base.update(
        {
            "n_samples": int(len(y)),
            "n_positive": int(np.sum(y == 1)),
            "n_negative": int(np.sum(y == 0)),
            "auc_a": auc_a,
            "auc_b": auc_b,
            "delta_auc": auc_a - auc_b,
            "p_value": p,
            "data_status": "ok",
            "notes": "; ".join(notes),
        }
    )
    return base


def interp_sentence(row: dict) -> str:
    baseline = row["model_b"]
    status = row["data_status"]
    if status != "ok":
        return f"DeLong comparison could not be completed for MSRC vs {baseline} because `{status}`."
    delta = float(row["delta_auc"])
    sig = str(row["significant"]).lower() == "true"
    if delta > 0 and sig:
        return f"MSRC achieved a higher AUROC than {baseline}, and the difference was significant by DeLong's test after Holm-Bonferroni correction."
    if delta > 0 and not sig:
        return f"MSRC achieved a numerically higher AUROC than {baseline}, although the difference was not significant after correction."
    if delta < 0 and not sig:
        return f"MSRC showed a comparable AUROC to {baseline}, with no significant difference after correction."
    return f"MSRC had a lower AUROC than {baseline} in this setting; the manuscript should not claim AUROC superiority for this comparison."


def write_markdown(test_rows: list[dict]) -> None:
    df = pd.DataFrame(test_rows)
    ok_df = df[df["data_status"].eq("ok")].copy()
    lines = [
        "# DeLong AUROC Interpretation",
        "",
        "Only AUROC was tested. No DeLong tests were run for AUPRC, F1, MAE, RMSE, Alarm Error, warning hit rate, false alarm rate, or lead time.",
        "",
    ]
    for (section, dataset, condition), g in df.groupby(["section", "dataset", "condition"], dropna=False):
        lines += [f"## {section}: {dataset}", "", f"- Condition: {condition}", ""]
        for _, row in g.iterrows():
            if row["data_status"] == "ok":
                lines.append(
                    f"- MSRC vs {row['model_b']}: MSRC AUROC={float(row['auc_a']):.6g}, "
                    f"baseline AUROC={float(row['auc_b']):.6g}, delta_auc={float(row['delta_auc']):.6g}, "
                    f"Holm-adjusted p={float(row['p_adjusted_holm']):.6g}, significant={row['significant']}."
                )
            else:
                lines.append(f"- MSRC vs {row['model_b']}: not tested, data_status={row['data_status']}.")
            lines.append(f"  Recommended wording: {interp_sentence(row)}")
        lines.append("")
    OUT_INTERPRETATION.write_text("\n".join(lines), encoding="utf-8")

    miss = df[~df["data_status"].eq("ok")]
    mlines = [
        "# DeLong Missing Data Report",
        "",
        "Search scope:",
        "",
        *[f"- `{p}`" for p in SEARCHED_PATHS],
        "",
        "Search keywords:",
        "",
        "- " + ", ".join(f"`{k}`" for k in SEARCH_KEYWORDS),
        "",
    ]
    if miss.empty:
        mlines.append("All requested comparisons with available raw score files completed.")
    else:
        for _, row in miss.iterrows():
            mlines += [
                f"## {row['section']} / {row['dataset']} / MSRC vs {row['model_b']}",
                "",
                f"- Condition: {row['condition']}",
                f"- Noise level: {row['noise_level']}",
                f"- Data status: `{row['data_status']}`",
                f"- MSRC score file: `{row['score_file_a']}`",
                f"- Baseline score file: `{row['score_file_b']}`",
                f"- Related files found: see `delong_score_inventory.csv` for this section/dataset/model.",
                f"- Missing or blocking issue: {row['notes']}",
                "- Summary AUROC only: if a model has no score file listed or no continuous score column, only aggregate AUROC/figures were available and were not used for DeLong.",
                "- To complete later: save one row per tested window/sample with stable sample id, y_true, and continuous score/probability for both MSRC and the baseline on the same test windows.",
                "",
            ]
    OUT_MISSING.write_text("\n".join(mlines), encoding="utf-8")


def run_inventory_audit(output_dir: Path) -> None:
    global OUT_INVENTORY, OUT_TESTS, OUT_INTERPRETATION, OUT_MISSING
    output_dir.mkdir(parents=True, exist_ok=True)
    OUT_INVENTORY = output_dir / "delong_score_inventory.csv"
    OUT_TESTS = output_dir / "delong_auroc_tests.csv"
    OUT_INTERPRETATION = output_dir / "delong_interpretation.md"
    OUT_MISSING = output_dir / "delong_missing_data_report.md"
    specs = make_specs()
    inventory_rows = []
    test_rows = []
    loaded: dict[tuple[str, str, str, str, str, str], ScoreData] = {}
    for spec in specs:
        for model_spec in [spec.model_a, spec.model_b]:
            key = (spec.section, spec.dataset, spec.condition, spec.noise_level, model_spec.original, rel(model_spec.file_path))
            if key not in loaded:
                loaded[key] = load_score_data(model_spec)
                inventory_rows.append(inventory_row(spec.section, spec.figure, spec.dataset, spec.condition, spec.noise_level, loaded[key]))
        data_a = loaded[(spec.section, spec.dataset, spec.condition, spec.noise_level, spec.model_a.original, rel(spec.model_a.file_path))]
        data_b = loaded[(spec.section, spec.dataset, spec.condition, spec.noise_level, spec.model_b.original, rel(spec.model_b.file_path))]
        test_rows.append(test_comparison(spec, data_a, data_b))
    holm_adjust(test_rows)
    clean_rows = []
    for row in test_rows:
        row = dict(row)
        row.pop("_correction_group", None)
        clean_rows.append(row)
    pd.DataFrame(inventory_rows, columns=INVENTORY_COLUMNS).drop_duplicates().to_csv(OUT_INVENTORY, index=False)
    pd.DataFrame(clean_rows, columns=TEST_COLUMNS).to_csv(OUT_TESTS, index=False)
    write_markdown(clean_rows)
    ok_count = sum(1 for r in clean_rows if r["data_status"] == "ok")
    skip_count = len(clean_rows) - ok_count
    needs = [f"{r['section']} | {r['dataset']} | {r['condition']} | MSRC vs {r['model_b']} | {r['data_status']}" for r in clean_rows if r["data_status"] != "ok"]
    print(f"Successful DeLong comparisons: {ok_count}")
    print(f"Skipped comparisons: {skip_count}")
    print(f"Output file: {OUT_INVENTORY}")
    print(f"Output file: {OUT_TESTS}")
    print(f"Output file: {OUT_INTERPRETATION}")
    print(f"Output file: {OUT_MISSING}")
    print("Comparisons needing manual confirmation:")
    if needs:
        for item in needs:
            print(f"- {item}")
    else:
        print("- none")


def verify_reported() -> None:
    tables = (
        ROOT / "results" / "reported" / "figure3_robustness_ablation" / "delong_auroc_bh_fdr.csv",
        ROOT / "results" / "reported" / "figure4_repeated_stability" / "delong_auroc_bh_fdr.csv",
    )
    expected = (40, 24)
    for path, expected_rows in zip(tables, expected):
        frame = pd.read_csv(path)
        required = {"p_value", "p_value_bh", "significant_bh"}
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"{path} is missing columns: {missing}")
        if len(frame) != expected_rows:
            raise ValueError(f"{path} contains {len(frame)} rows; expected {expected_rows}")
        significant = frame["significant_bh"].astype(str).str.lower().eq("true").sum()
        print(f"{path.relative_to(ROOT)}: {len(frame)} comparisons, {significant} BH-FDR significant")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify the reported DeLong AUROC tables or audit available raw score files."
    )
    parser.add_argument(
        "--mode",
        choices=("verify-reported", "inventory-audit"),
        default="verify-reported",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "delong_inventory_audit",
        help="Output directory used by inventory-audit mode.",
    )
    args = parser.parse_args()
    if args.mode == "verify-reported":
        verify_reported()
    else:
        run_inventory_audit(args.output_dir)


if __name__ == "__main__":
    main()
