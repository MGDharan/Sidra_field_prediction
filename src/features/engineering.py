"""Temporal and rolling feature engineering.

All lag and rolling features are computed *within* each field, in
chronological order, using only past observations (no future leakage).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

INDEX_COLUMN = "Field name"
DATE_COLUMN = "Date"

SEASON_MAP = {
    "winter": [12, 1, 2],
    "spring": [3, 4, 5],
    "summer": [6, 7, 8],
    "autumn": [9, 10, 11],
}
SEASON_FOR_MONTH = {
    12: "winter", 1: "winter", 2: "winter",
    3: "spring", 4: "spring", 5: "spring",
    6: "summer", 7: "summer", 8: "summer",
    9: "autumn", 10: "autumn", 11: "autumn",
}


def _add_season(df: pd.DataFrame) -> pd.DataFrame:
    df["season"] = df[DATE_COLUMN].dt.month.map(SEASON_FOR_MONTH)
    return df


def add_temporal_features(
    df: pd.DataFrame,
    use_season: bool = True,
    add_days_since_previous: bool = True,
) -> pd.DataFrame:
    """Add year, month, day-of-year, week, (season), days-since-previous-obs."""
    out = df.copy()
    dates = pd.to_datetime(out[DATE_COLUMN])
    out["year"] = dates.dt.year
    out["month"] = dates.dt.month
    out["day_of_year"] = dates.dt.dayofyear
    out["week"] = dates.dt.isocalendar().week.astype(int)
    if use_season:
        _add_season(out)
    if add_days_since_previous:
        out = out.sort_values([INDEX_COLUMN, DATE_COLUMN]).copy()
        out["days_since_previous_observation"] = (
            out.groupby(INDEX_COLUMN)[DATE_COLUMN].diff().dt.days
        )
    return out


def add_lag_features(
    df: pd.DataFrame, lag_spec: dict[str, list[int]]
) -> pd.DataFrame:
    """Add lag features per column, computed within each field."""
    out = df.copy()
    out = out.sort_values([INDEX_COLUMN, DATE_COLUMN]).copy()
    for col, lags in lag_spec.items():
        if col not in out.columns:
            logger.warning("Lag column %r not present", col)
            continue
        for lag in lags:
            out[f"{col}_lag{lag}"] = out.groupby(INDEX_COLUMN)[col].shift(lag)
    return out


def add_rolling_features(
    df: pd.DataFrame,
    columns: list[str],
    windows_days: list[int],
) -> pd.DataFrame:
    """Add rolling mean/std over calendar-day windows within each field."""
    out = df.copy()
    out = out.sort_values([INDEX_COLUMN, DATE_COLUMN]).copy()
    for col in columns:
        if col not in out.columns:
            logger.warning("Rolling column %r not present", col)
            continue
        for w in windows_days:
            out[f"{col}_roll{w}d_mean"] = (
                out.groupby(INDEX_COLUMN)[col]
                .rolling(w, min_periods=2, center=False)
                .mean()
                .reset_index(level=0, drop=True)
            )
            out[f"{col}_roll{w}d_std"] = (
                out.groupby(INDEX_COLUMN)[col]
                .rolling(w, min_periods=2, center=False)
                .std()
                .reset_index(level=0, drop=True)
            )
    return out


def add_trend_features(
    df: pd.DataFrame,
    columns: list[str],
    window_days: int = 30,
) -> pd.DataFrame:
    """Approximate slope over a rolling window within each field."""
    out = df.copy()
    out = out.sort_values([INDEX_COLUMN, DATE_COLUMN]).copy()
    for col in columns:
        if col not in out.columns:
            continue

        def _trend(s: pd.Series) -> float:
            s = s.dropna()
            if len(s) < 2:
                return np.nan
            x = np.arange(len(s))
            return float(np.polyfit(x, s.to_numpy(), 1)[0])

        out[f"{col}_trend_{window_days}d"] = (
            out.groupby(INDEX_COLUMN)[col]
            .rolling(window_days, min_periods=2)
            .apply(_trend, raw=False)
            .reset_index(level=0, drop=True)
        )
    return out


def add_cumulative_rain_features(
    df: pd.DataFrame,
    windows_days: list[int] | None = None,
) -> pd.DataFrame:
    """Cumulative precipitation over trailing calendar-day windows per field."""
    out = df.copy()
    out = out.sort_values([INDEX_COLUMN, DATE_COLUMN]).copy()
    if "Precipitation (mm)" not in out.columns:
        logger.warning("No Precipitation column; skipping cumulative rain features")
        return out
    for w in windows_days or [7, 14, 30]:
        out[f"precip_cum{w}d"] = (
            out.groupby(INDEX_COLUMN)["Precipitation (mm)"]
            .rolling(w, min_periods=1).sum()
            .reset_index(level=0, drop=True)
        )
    return out


def build_features(
    df: pd.DataFrame,
    cfg: dict,
    index_columns: list[str] | None = None,
    date_column: str | None = None,
) -> pd.DataFrame:
    """Run the complete feature-engineering pipeline."""
    global INDEX_COLUMN, DATE_COLUMN
    if index_columns:
        INDEX_COLUMN = index_columns[0]
    if date_column:
        DATE_COLUMN = date_column

    feat_cfg = cfg["features"]
    out = df.copy()
    out = add_temporal_features(out)
    out = add_lag_features(out, feat_cfg["lags"])
    out = add_cumulative_rain_features(out, feat_cfg["rolling"]["windows_days"])

    rolling_cols = feat_cfg["lags"].keys()
    out = add_rolling_features(
        out,
        list(rolling_cols),
        feat_cfg["rolling"]["windows_days"],
    )
    out = add_trend_features(
        out, list(rolling_cols), feat_cfg["rolling"]["windows_days"][-1]
    )
    logger.info("Feature engineering produced %d columns", out.shape[1])
    return out
