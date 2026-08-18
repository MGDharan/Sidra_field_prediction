"""Cleaning pipeline.

Handles date parsing, missing-token conversion, numeric coercion, duplicate
detection/removal, invalid values and time ordering. All decisions are logged
and no data is silently removed.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def replace_missing_token(
    df: pd.DataFrame, token: str, columns: list[str] | None = None
) -> pd.DataFrame:
    """Convert a string missing token (e.g. '-') to pd.NA."""
    cols = columns or list(df.columns)
    before = 0
    for col in cols:
        if df[col].dtype == object:
            mask = df[col].eq(token)
            before += int(mask.sum())
            df.loc[mask, col] = pd.NA
    if before:
        logger.info("Replaced %d missing-token cells (%r) with NA", before, token)
    return df


def coerce_numeric(
    df: pd.DataFrame, columns: list[str], strict: bool = False
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Coerce columns to numeric; returns (df, counts_of_invalid_replaced_by_nan)."""
    counts: dict[str, int] = {}
    for col in columns:
        if col not in df.columns:
            logger.warning("Requested numeric column %r not present", col)
            continue
        converted = pd.to_numeric(df[col], errors="coerce")
        if strict:
            bad = converted.isna() & df[col].notna()
            if bad.any():
                raise ValueError(
                    f"Column {col!r} contains {int(bad.sum())} non-numeric values "
                    "and strict mode is enabled."
                )
        else:
            bad = converted.isna() & df[col].notna()
            if bad.any():
                counts[col] = int(bad.sum())
                logger.warning(
                    "Column %r: %d invalid values replaced with NA", col, int(bad.sum())
                )
        df[col] = converted
    return df, counts


def detect_duplicates(
    df: pd.DataFrame, index_column: str, date_column: str
) -> pd.DataFrame:
    """Return duplicate rows with a marker column."""
    dup = df.duplicated(subset=[index_column, date_column], keep=False)
    return df.loc[dup].copy()


def remove_duplicates(
    df: pd.DataFrame, index_column: str, date_column: str
) -> tuple[pd.DataFrame, int]:
    """Remove exact duplicate field+date rows; logs how many were dropped."""
    n_before = len(df)
    df = df.drop_duplicates(subset=[index_column, date_column], keep="first")
    n_removed = n_before - len(df)
    if n_removed:
        logger.info("Removed %d duplicate field/date rows", n_removed)
    return df, n_removed


def drop_fully_missing_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Drop columns that are entirely missing; report which were dropped."""
    n = len(df)
    all_missing = df.columns[df.isna().sum() == n].tolist()
    dropped = [c for c in all_missing if not c.startswith("_")]
    if dropped:
        logger.info("Dropping fully-missing columns: %s", dropped)
    return df.drop(columns=dropped, errors="ignore"), dropped


def sort_by_time(df: pd.DataFrame, index_column: str, date_column: str) -> pd.DataFrame:
    """Sort by field + date and drop rows with invalid dates."""
    bad_dates = df[date_column].isna().sum()
    if bad_dates:
        logger.warning("Dropping %d rows with invalid/unparseable dates", bad_dates)
    df = df.dropna(subset=[date_column])
    return (
        df.sort_values([index_column, date_column], kind="mergesort")
        .reset_index(drop=True)
        .copy()
    )


def clean(
    df: pd.DataFrame,
    cfg: dict,
    index_column: str = "Field name",
    date_column: str = "Date",
) -> dict:
    """Run the full cleaning pipeline. Returns summary statistics."""
    summary: dict = {}
    n0 = len(df)

    # 1. Missing token -> NA
    missing_token = cfg.get("data", {}).get("missing_token")
    n_token_before = int(df.isna().sum().sum())
    df = replace_missing_token(df, missing_token)
    summary["missing_token_cells"] = int(df.isna().sum().sum()) - n_token_before
    summary["missing_token_cells"] = max(summary["missing_token_cells"], 0)

    # 2. Numeric coercion (non-strict)
    numeric = cfg["cleaning"]["numeric_columns"]
    df, invalid = coerce_numeric(df, numeric, strict=False)
    summary["invalid_numeric_replaced"] = invalid

    # 3. Duplicate detection / removal
    dups = detect_duplicates(df, index_column, date_column)
    summary["duplicate_rows"] = int(len(dups))
    df, removed = remove_duplicates(df, index_column, date_column)
    summary["duplicate_rows_removed"] = removed

    # 4. Drop fully-missing columns
    df, dropped = drop_fully_missing_columns(df)
    summary["fully_missing_columns_dropped"] = dropped

    # 5. Sort by field + date
    df = sort_by_time(df, index_column, date_column)
    summary["invalid_dates_dropped"] = int(n0 - len(df)) - summary["duplicate_rows_removed"]

    summary["rows_after_clean"] = int(len(df))
    summary["rows_removed_total"] = int(n0 - len(df))
    return {"df": df, "summary": summary}
