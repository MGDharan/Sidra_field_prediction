"""Data-quality report generation (Phase 1 output)."""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from . import preprocessing as pp

logger = logging.getLogger(__name__)

INDEX_COLUMN = "Field name"
DATE_COLUMN = "Date"


def _missing_analysis_rows(df: pd.DataFrame, columns: list[str]) -> list[dict]:
    rows = []
    for col in columns:
        if col not in df.columns:
            continue
        n = int(df[col].isna().sum())
        rows.append(
            {
                "Column": col,
                "Type": str(df[col].dtype),
                "Missing": n,
                "Missing %": round(100 * n / len(df), 2),
            }
        )
    return rows


def generate_data_quality_report(
    raw: pd.DataFrame,
    cleaned: pd.DataFrame,
    summary: dict,
    cfg: dict,
    out_path: str | Path = "reports/data_quality_report.md",
) -> str:
    """Write the Phase-1 data-quality report to Markdown."""
    numeric_cols = cfg["cleaning"]["numeric_columns"]
    index_files = cfg["data"]["index_files"][0]["glob"]

    lines: list[str] = []
    lines.append("# Data Quality Report")
    lines.append("")
    lines.append(f"Generated: {pd.Timestamp.now():%Y-%m-%d %H:%M}")
    lines.append("")
    lines.append(f"Raw pattern: `{index_files}`")
    lines.append(f"Source: **{raw[INDEX_COLUMN].nunique()} field(s)** - "
                 f"{', '.join(raw[INDEX_COLUMN].unique().astype(str))}")
    lines.append("")

    # --- Overview ---
    lines.append("## 1. Overview")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    lines.append(f"| Raw rows | {len(raw)} |")
    lines.append(f"| Unique fields | {raw[INDEX_COLUMN].nunique()} |")
    lines.append(f"| Date range | {raw[DATE_COLUMN].min():%Y-%m-%d} to {raw[DATE_COLUMN].max():%Y-%m-%d} |")
    lines.append(f"| Rows after cleaning | {len(cleaned)} |")
    lines.append(f"| Rows removed | {summary.get('rows_removed_total', 0)} |")
    lines.append(f"| Missing-token cells converted | {summary.get('missing_token_cells', 0)} |")
    lines.append(f"| Duplicate rows found | {summary.get('duplicate_rows', 0)} |")
    lines.append(f"| Fully-missing columns dropped | {', '.join(summary.get('fully_missing_columns_dropped', [])) or 'none'} |")
    lines.append("")

    # --- Columns (missing analysis on cleaned frame) ---
    lines.append("## 2. Columns")
    lines.append("")
    lines.append("| Column | Type | Missing | Missing % |")
    lines.append("|---|---|---|---|")
    for r in _missing_analysis_rows(cleaned, list(cleaned.columns)):
        lines.append(f"| {r['Column']} | {r['Type']} | {r['Missing']} | {r['Missing %']} |")
    lines.append("")

    # --- Missing-value analysis ---
    lines.append("## 3. Missing-Value Analysis")
    lines.append("")
    lines.append("**Note:** Missing values in the raw files are encoded as the "
                 "token `-`; they were converted to `NA` during cleaning.")
    lines.append("")
    sat_cols = ["NDVI", "MSAVI", "NDMI", "NDRE", "RECI"]
    lines.append("### 3.1 Satellite vegetation indices")
    lines.append("")
    for col in sat_cols:
        if col in cleaned.columns:
            real = int(cleaned[col].notna().sum())
            pct = round(100 * real / len(cleaned), 2)
            lines.append(f"- **{col}**: {real} measured observations "
                         f"({pct}% of days); {len(cleaned) - real} missing")
    lines.append("")
    lines.append("### 3.2 Consecutive missing periods (longest runs, per column)")
    lines.append("")
    lines.append("| Column | Field | Start | End | Length (days) |")
    lines.append("|---|---|---|---|---|")
    all_periods: list[dict] = []
    for col in sat_cols:
        if col not in cleaned.columns:
            continue
        periods = pp.consecutive_missing_periods(cleaned, col)
        if len(periods) == 0:
            all_periods.append({"column": col, "start": pd.NaT, "end": pd.NaT,
                                "length_days": 0, "field": "-"})
            continue
        for _, p in periods.iterrows():
            all_periods.append(
                {"column": col, "field": p["field"], "start": p["start"],
                 "end": p["end"], "length_days": p["length_days"]}
            )
    if all_periods:
        top = sorted(
            [p for p in all_periods if p["length_days"] > 0],
            key=lambda x: x["length_days"], reverse=True,
        )[:15]
        lines.append("*Only the 15 longest runs are shown; all satellite "
                     "columns share the same pattern.*")
        lines.append("")
        for p in top:
            lines.append(
                f"| {p['column']} | {p['field']} | {p['start']:%Y-%m-%d} | "
                f"{p['end']:%Y-%m-%d} | {p['length_days']} |"
            )
    lines.append("")

    # --- Observation frequency ---
    lines.append("## 4. Observation Frequency")
    lines.append("")
    observed = cleaned[cleaned["NDVI"].notna()][DATE_COLUMN].sort_values()
    if len(observed) > 1:
        gaps = observed.diff().dt.days.dropna()
        lines.append(f"- Satellite observations per year:")
        yr = observed.dt.year.value_counts().sort_index()
        lines.append("  | Year | Observations |")
        lines.append("  |---|---|")
        for y, c in yr.items():
            lines.append(f"  | {y} | {c} |")
        lines.append("")
        lines.append(f"- Median gap between satellite observations: **{gaps.median():.0f} days**")
        lines.append(f"- Mean gap: **{gaps.mean():.1f} days**; max gap: **{gaps.max():.0f} days**")
    lines.append("")

    # --- Water data ---
    lines.append("## 5. Water / Irrigation Data")
    lines.append("")
    if "Precipitation (mm)" in cleaned.columns:
        prec = cleaned["Precipitation (mm)"]
        lines.append("- **Precipitation (mm)**: present on "
                     f"{int(prec.notna().sum())}/{len(prec)} days; "
                     f"max single-day = {prec.max():.1f} mm")
    lines.append("- **No irrigation/water-application column exists** in the raw "
                 "dataset. The only water signal available is precipitation. "
                 "Water-scenario predictions must therefore rely on precipitation "
                 "response and documented assumptions, not measured irrigation.")
    lines.append("")

    # --- Conclusion ---
    lines.append("## 6. Conclusions for Modeling")
    lines.append("")
    lines.append("1. Satellite indices are sparse (~9% of days). Interpolation is "
                 "only safe for short gaps; long gaps must remain missing.")
    lines.append("2. Several columns are entirely missing (evapotranspiration, "
                 "global radiation, soil moisture, typical-range) and are dropped.")
    lines.append("3. Only one field exists; the 30-day forecast must be built with "
                 "walk-forward validation on the single field.")
    lines.append("4. No irrigation data - the irrigation scenario is a "
                 "model-based estimate under the stated assumption.")
    lines.append("")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Wrote data-quality report to %s", out_path)
    return str(out_path)
