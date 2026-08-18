"""Preprocessing: missing-value analysis, time-aware interpolation,
missingness flags and output of a processed dataset.

Original measured values are preserved. Imputed values are stored in
separate columns with flags, per the project specification.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

INDEX_COLUMN = "Field name"
DATE_COLUMN = "Date"


def missing_summary(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Per-column missing count and percentage."""
    rows = []
    for col in columns:
        if col not in df.columns:
            continue
        n_missing = int(df[col].isna().sum())
        rows.append(
            {
                "column": col,
                "missing_count": n_missing,
                "missing_percent": round(100 * n_missing / len(df), 2),
            }
        )
    return pd.DataFrame(rows)


def consecutive_missing_periods(
    df: pd.DataFrame, column: str
) -> pd.DataFrame:
    """Identify runs of consecutive missing values in a column."""
    mask = df[column].isna()
    if not mask.any():
        return pd.DataFrame(
            columns=["start", "end", "length_days", "n_values", "field"]
        )
    runs: list[dict] = []
    run_start = None
    prev_date = None
    for i, (idx, is_missing) in enumerate(mask.items()):
        date = df.loc[idx, DATE_COLUMN]
        if is_missing:
            if run_start is None:
                run_start = (date, idx)
            prev_date = date
        else:
            if run_start is not None:
                runs.append(
                    {
                        "field": df.loc[idx, INDEX_COLUMN],
                        "start": run_start[0],
                        "end": prev_date,
                        "length_days": int((prev_date - run_start[0]).days) + 1,
                        "n_values": int((prev_date - run_start[0]).days) + 1,
                    }
                )
                run_start = None
    if run_start is not None:
        runs.append(
            {
                "field": df.loc[df.index[-1], INDEX_COLUMN],
                "start": run_start[0],
                "end": prev_date,
                "length_days": int((prev_date - run_start[0]).days) + 1,
                "n_values": int((prev_date - run_start[0]).days) + 1,
            }
        )
    return pd.DataFrame(runs)


def time_aware_interpolate(
    series: pd.Series,
    dates: pd.Series,
    max_gap_days: int,
    min_observations: int,
) -> pd.Series:
    """Interpolate only across gaps that are short enough and well-supported.

    Returns the interpolated series (original values preserved, NaNs remain
    where gaps are too large or data too sparse).
    """
    n_obs = int(series.notna().sum())
    if n_obs < min_observations:
        return series.copy()

    series = series.astype(float)
    interp = series.interpolate(method="linear", limit_direction="both")

    filled = interp.notna() & series.isna()
    if filled.any():
        dates = pd.to_datetime(dates).reset_index(drop=True)
        known_mask = series.notna().to_numpy()
        known_dates = dates[known_mask].to_numpy()
        for idx in series.index[filled]:
            d = pd.to_datetime(dates[idx])
            before = known_dates[known_dates <= d]
            after = known_dates[known_dates >= d]
            if len(before) == 0 or len(after) == 0:
                interp[idx] = np.nan
                continue
            gap_len = (pd.Timestamp(after.min()) - pd.Timestamp(before.max())).days
            if gap_len > max_gap_days:
                interp[idx] = np.nan
    return interp


def build_imputed_dataset(
    df: pd.DataFrame,
    methods: dict[str, str],
    max_gap_days: int,
    min_observations: int,
) -> pd.DataFrame:
    """Produce *_original, *_imputed, *_missing_flag columns per index."""
    out = df.copy()
    for col, method in methods.items():
        if col not in df.columns:
            logger.warning("Interpolation column %r not present", col)
            continue
        out[f"{col}_original"] = df[col]
        imputed = time_aware_interpolate(
            df[col], df[DATE_COLUMN], max_gap_days, min_observations
        )
        out[f"{col}_imputed"] = imputed
        out[f"{col}_missing_flag"] = df[col].isna().astype(int)
        out[col] = df[col].where(df[col].notna(), imputed)
        n_filled = int((df[col].isna() & imputed.notna()).sum())
        logger.info(
            "Column %r: filled %d/%d missing values via %s interpolation",
            col, n_filled, int(df[col].isna().sum()), method,
        )
    return out


def save_processed(df: pd.DataFrame, path: str | None = None) -> str:
    """Persist the processed dataset to CSV; returns the file path."""
    if path is None:
        path = "data/processed/processed.csv"
    df.to_csv(path, index=False)
    logger.info("Saved processed dataset to %s", path)
    return path
