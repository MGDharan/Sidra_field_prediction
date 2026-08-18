"""0mm-water 30-day day-by-day forecast.

Given land data (daily weather + Sentinel-2 vegetation indices), this module
produces a day-by-day simulation for the next N days under the *no irrigation*
scenario (0 mm of additional water). For each day it returns the predicted
value of NDVI, MSAVI, NDMI, NDRE and RECI, plus a condition label and a
plain-language description an ordinary user can understand.

How it works
------------
- An XGBoost regressor is trained per indicator on multi-horizon pairs
  (observation T -> measured value at T+h for h in 1..max_horizon), using
  ``horizon_days`` as an input feature.
- The forecast is recursive: each day's prediction becomes the input
  (lag / rolling / moisture features) for the next day.
- Future weather uses day-of-year climatology computed from the dataset,
  because no weather forecast is available.
- The scenario is always **0 mm** of water (no additional irrigation). Rain is
  still simulated from historical climatology, so "0 mm" means no irrigation on
  top of the expected natural rainfall.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from src.evaluation.metrics import regression_metrics

logger = logging.getLogger(__name__)

INDEX_COLUMN = "Field name"
DATE_COLUMN = "Date"

INDICATORS = ["NDVI", "MSAVI", "NDMI", "NDRE", "RECI"]

WEATHER_COLS = [
    "Max Deg.C", "Min Deg.C", "Wind Speed (m/s)", "Humidity (%)",
    "Precipitation (mm)", "Heat Stress", "Cold Stress",
]

# Literature-supported reference ranges used to normalise each index to a
# 0..1 vegetation-health score.
REFERENCE_RANGES = {
    "NDVI": (0.2, 0.9),
    "MSAVI": (0.1, 0.8),
    "NDMI": (-0.1, 0.5),
    "NDRE": (0.1, 0.7),
    "RECI": (1.0, 12.0),
}

CLASS_ORDER = ["Healthy", "Normal", "Mild Stress", "Moderate Stress", "Severe Stress"]

CONDITION_THRESHOLDS = {
    "Healthy": 0.65,
    "Normal": 0.55,
    "Mild Stress": 0.45,
    "Moderate Stress": 0.35,
    "Severe Stress": 0.0,
}

# Plain-language explanation shown to the user for each condition.
CONDITION_TEXT = {
    "Healthy": "Your land is in excellent health - the vegetation is growing "
               "very well and looks strong.",
    "Normal": "Your land is in good condition - the vegetation is growing "
              "normally.",
    "Mild Stress": "Your land is showing early signs of stress - the vegetation "
                   "is a little weaker. Keep an eye on it, water soon would help.",
    "Moderate Stress": "Your land is under noticeable stress - the vegetation "
                       "needs water. You should consider irrigating.",
    "Severe Stress": "Your land is in serious trouble - the vegetation is "
                     "badly stressed and urgently needs water.",
}

# Water-balance model used for the "0 mm + no rain" scenario.
#
# The trained model reacts only weakly to rainfall (the historical record has
# no long droughts), so a simple physically-based moisture bucket is layered on
# top: every day the soil loses water through evapotranspiration (ET) and only
# gains it from rain. As the bucket empties, the vegetation indices are scaled
# down -- greenness indices mildly, moisture indices more strongly.
#
# These values are assumptions (documented), not learned parameters:
ET_DAILY_MM = 5.0            # daily evapotranspiration loss (mm/day)
MOISTURE_CAPACITY_MM = 100.0  # plant-available soil moisture holding capacity
MIN_BUCKET_MM = 20.0          # bucket cannot fall below this (deep soil water)
GREEN_FACTOR = 0.65           # how strongly empty soil reduces NDVI/NDRE/RECI
MOIST_FACTOR = 0.75           # how strongly empty soil reduces NDMI/MSAVI

# Feature set used both for training and daily simulation. Identical names are
# required so the recursive state can reproduce the training representation.
DAILY_FEATURES = [
    "NDVI", "MSAVI", "NDMI", "NDRE", "RECI",
    "Max Deg.C", "Min Deg.C", "Wind Speed (m/s)", "Humidity (%)",
    "Precipitation (mm)", "Heat Stress", "Cold Stress",
    "year", "month", "day_of_year", "week", "days_since_previous_observation",
    "NDVI_lag1", "NDVI_lag2", "MSAVI_lag1", "MSAVI_lag2",
    "NDMI_lag1", "NDMI_lag2", "NDRE_lag1", "RECI_lag1",
    "NDVI_roll7d_mean", "NDVI_roll14d_mean", "NDVI_roll30d_mean",
    "MSAVI_roll7d_mean", "MSAVI_roll14d_mean", "MSAVI_roll30d_mean",
    "NDMI_roll7d_mean", "NDMI_roll14d_mean", "NDMI_roll30d_mean",
    "NDRE_roll7d_mean", "NDRE_roll14d_mean", "NDRE_roll30d_mean",
    "RECI_roll7d_mean", "RECI_roll14d_mean", "RECI_roll30d_mean",
    "precip_cum7d", "precip_cum14d", "precip_cum30d",
    "horizon_days",
]


# --------------------------------------------------------------------------
# Condition (health score + plain text)
# --------------------------------------------------------------------------

def compute_health_score(df: pd.DataFrame) -> pd.Series:
    """Composite vegetation-health score in [0,1] from the five indices."""
    scores = []
    for col, (lo, hi) in REFERENCE_RANGES.items():
        s = (pd.to_numeric(df[col], errors="coerce") - lo) / (hi - lo)
        scores.append(s.clip(0, 1))
    return pd.concat(scores, axis=1).mean(axis=1)


def assign_condition(health_score: pd.Series) -> pd.Series:
    """Map a health score to a condition class."""
    def _label(score: float) -> str:
        if pd.isna(score):
            return "Unknown"
        for cls in CLASS_ORDER:
            if score >= CONDITION_THRESHOLDS[cls]:
                return cls
        return "Severe Stress"
    return health_score.map(_label)


def condition_plain_text(condition: str) -> str:
    """Human-friendly explanation for a condition class."""
    return CONDITION_TEXT.get(condition, "Condition unknown.")


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------

def build_climatology(featured: pd.DataFrame) -> pd.DataFrame:
    """Day-of-year climatology (mean per weather column), 1..366 smoothed."""
    dates = pd.to_datetime(featured[DATE_COLUMN])
    doy = dates.dt.dayofyear
    clim = featured.groupby(doy)[WEATHER_COLS].mean()
    clim = clim.reindex(range(1, 367))
    clim = clim.interpolate(limit_direction="both")
    clim["Heat Stress"] = clim["Heat Stress"].fillna(0).round()
    clim["Cold Stress"] = clim["Cold Stress"].fillna(0).round()
    return clim


def build_multihorizon_dataset(
    featured: pd.DataFrame,
    max_horizon_days: int = 30,
) -> tuple[pd.DataFrame, list[str]]:
    """Build (features at T, measured target at T+h, horizon) pairs.

    Only rows with a *measured* satellite observation are used as targets, so
    the model learns from real measurements rather than interpolated values.
    """
    measured = featured[featured["NDVI_missing_flag"] == 0].sort_values(
        [INDEX_COLUMN, DATE_COLUMN]
    )

    rows: list[dict] = []
    feat_cols = DAILY_FEATURES[:-1]  # horizon_days added per pair
    for field, group in measured.groupby(INDEX_COLUMN):
        dates = pd.to_datetime(group[DATE_COLUMN]).to_numpy()
        indices = group.index.to_numpy()
        pos = {orig: p for p, orig in enumerate(indices)}
        for i, t in enumerate(indices):
            deltas = (dates - dates[i]).astype("timedelta64[D]").astype(int)
            valid = (deltas >= 1) & (deltas <= max_horizon_days)
            base = {c: float(featured.loc[t, c]) for c in feat_cols}
            for j in indices[valid]:
                row = dict(base)
                row["horizon_days"] = int(deltas[pos[j]])
                for ind in INDICATORS:
                    row[f"future_{ind}"] = float(featured.loc[j, ind])
                row[DATE_COLUMN] = pd.to_datetime(featured.loc[j, DATE_COLUMN])
                rows.append(row)
    if not rows:
        raise ValueError("No multi-horizon training pairs could be built.")
    df = pd.DataFrame(rows)
    df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN])
    return df, DAILY_FEATURES


def _train_regressors(
    df: pd.DataFrame,
    features: list[str],
    params: dict,
) -> dict:
    """Train one XGBoost regressor per indicator."""
    X = df[features]
    models = {}
    for ind in INDICATORS:
        y = pd.to_numeric(df[f"future_{ind}"], errors="coerce")
        mask = y.notna()
        m = XGBRegressor(**params)
        m.fit(X[mask], y[mask])
        models[ind] = m
        logger.info("Daily model for %s trained on %d samples", ind, int(mask.sum()))
    return models


def evaluate_daily(
    df: pd.DataFrame,
    models: dict,
    features: list[str],
    test_mask: pd.Series,
) -> dict:
    """Evaluate per-indicator metrics on the held-out mask."""
    X = df[features]
    per_target = {}
    for ind in INDICATORS:
        y = pd.to_numeric(df[f"future_{ind}"], errors="coerce")
        keep = test_mask & y.notna()
        pred = models[ind].predict(X[keep])
        per_target[f"future_{ind}"] = regression_metrics(y[keep], pred)
    return per_target


def train_daily_forecast(
    featured: pd.DataFrame,
    split: dict,
    model_params: dict,
    max_horizon_days: int = 30,
) -> dict:
    """Train the 0mm daily recursive forecast; returns an artifact dict.

    Uses chronological splits: train / test (no shuffling).
    """
    df, features = build_multihorizon_dataset(featured, max_horizon_days)
    dates = pd.to_datetime(df[DATE_COLUMN])
    train_mask = (dates >= split["train_start"]) & (dates <= split["train_end"])
    test_mask = (dates >= split["test_start"]) & (dates <= split["test_end"])

    params = dict(model_params)
    params.pop("eval_metric", None)
    models = _train_regressors(df[train_mask], features, params)

    test_metrics = evaluate_daily(df, models, features, test_mask)
    avg_rmse = float(np.mean([m["rmse"] for m in test_metrics.values()]))
    logger.info("Daily forecast avg test RMSE=%.4f", avg_rmse)

    return {
        "models": models,
        "features": features,
        "metrics": test_metrics,
        "avg_rmse": avg_rmse,
        "trained_at": datetime.now().isoformat(),
        "max_horizon_days": max_horizon_days,
        "scenario": "0mm water",
    }


def train_daily_full(
    featured: pd.DataFrame,
    model_params: dict,
    max_horizon_days: int = 30,
) -> dict:
    """Train the final 0mm daily recursive model on the COMPLETE dataset.

    The full historical record is used so the deployed model makes the best
    possible predictions. Honest performance numbers come from
    ``walk_forward_validate`` (a separate, strictly chronological procedure).
    """
    df, features = build_multihorizon_dataset(featured, max_horizon_days)
    params = dict(model_params)
    params.pop("eval_metric", None)
    models = _train_regressors(df, features, params)
    return {
        "models": models,
        "features": features,
        "n_pairs": int(len(df)),
        "trained_at": datetime.now().isoformat(),
        "max_horizon_days": max_horizon_days,
        "scenario": "0mm water",
    }


def _condition_accuracy(
    df: pd.DataFrame,
    models: dict,
    features: list[str],
    mask: pd.Series,
) -> float:
    """Fraction of validation rows where predicted condition == actual condition."""
    keep = mask
    for ind in INDICATORS:
        keep = keep & pd.to_numeric(df[f"future_{ind}"], errors="coerce").notna()
    if int(keep.sum()) == 0:
        return float("nan")
    X = df[features]
    actual = df[keep][[f"future_{ind}" for ind in INDICATORS]]
    actual.columns = INDICATORS
    pred = pd.DataFrame({
        ind: models[ind].predict(X[keep]) for ind in INDICATORS
    })
    actual_cond = assign_condition(compute_health_score(actual)).to_numpy()
    pred_cond = assign_condition(compute_health_score(pred)).to_numpy()
    return float((actual_cond == pred_cond).mean())


def walk_forward_validate(
    featured: pd.DataFrame,
    model_params: dict,
    max_horizon_days: int = 30,
) -> dict:
    """Expanding-window (walk-forward) time-series validation.

    For each year after the first, the model is trained on all data up to the
    end of the previous year and evaluated strictly on that year's samples
    (no future leakage). Metrics are reported per fold and pooled overall.

    Returns:
        { method, folds: {year: {...}}, overall: {...} }
    """
    df, features = build_multihorizon_dataset(featured, max_horizon_days)
    dates = pd.to_datetime(df[DATE_COLUMN])
    years = sorted(dates.dt.year.unique())
    params = dict(model_params)
    params.pop("eval_metric", None)
    X = df[features]

    pooled: dict[str, dict[str, list[float]]] = {
        ind: {"y": [], "pred": []} for ind in INDICATORS
    }
    folds: dict[str, dict] = {}
    cond_pool_true: list[str] = []
    cond_pool_pred: list[str] = []

    for year in years[1:]:
        train_mask = dates.dt.year < year
        test_mask = dates.dt.year == year
        if int(train_mask.sum()) < 20 or int(test_mask.sum()) < 5:
            continue
        models = _train_regressors(df[train_mask], features, params)
        fold_metrics: dict = {}
        for ind in INDICATORS:
            y = pd.to_numeric(df[f"future_{ind}"], errors="coerce")
            keep = test_mask & y.notna()
            pred = models[ind].predict(X[keep])
            pooled[ind]["y"].extend(y[keep].tolist())
            pooled[ind]["pred"].extend(pred.tolist())
            fold_metrics[f"future_{ind}"] = regression_metrics(y[keep], pred)
        acc = _condition_accuracy(df, models, features, test_mask)
        fold_metrics["condition_accuracy"] = acc
        fold_metrics["n_test"] = int(test_mask.sum())
        folds[str(year)] = fold_metrics
        logger.info("Fold %d: condition_acc=%.3f", year, acc)

    overall = {
        f"future_{ind}": regression_metrics(
            pooled[ind]["y"], pooled[ind]["pred"]
        ) for ind in INDICATORS
    }
    # pooled condition accuracy across all folds
    cond_true, cond_pred = [], []
    for year in years[1:]:
        test_mask = dates.dt.year == year
        if int(test_mask.sum()) < 5:
            continue
        models = _train_regressors(
            df[dates.dt.year < year], features, params
        )
        keep = test_mask
        for ind in INDICATORS:
            keep = keep & pd.to_numeric(df[f"future_{ind}"], errors="coerce").notna()
        if int(keep.sum()) == 0:
            continue
        actual = df[keep][[f"future_{ind}" for ind in INDICATORS]]
        actual.columns = INDICATORS
        pred = pd.DataFrame({ind: models[ind].predict(X[keep]) for ind in INDICATORS})
        cond_true.extend(assign_condition(compute_health_score(actual)).to_numpy().tolist())
        cond_pred.extend(assign_condition(compute_health_score(pred)).to_numpy().tolist())

    overall["condition_accuracy"] = (
        float(np.mean([t == p for t, p in zip(cond_true, cond_pred)]))
        if cond_true else float("nan")
    )
    overall["condition_n"] = int(len(cond_true))
    overall["avg_rmse"] = float(np.mean([
        overall[f"future_{ind}"]["rmse"] for ind in INDICATORS
    ]))
    overall["avg_r2"] = float(np.mean([
        overall[f"future_{ind}"]["r2"] for ind in INDICATORS
    ]))
    return {
        "method": "Expanding-window walk-forward (time-series) validation, "
                  "XGBoost per indicator",
        "folds": folds,
        "overall": overall,
    }


def save_daily_artifact(artifact: dict, path: str | Path) -> None:
    import joblib

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact["models"], path.with_suffix(".joblib"))
    meta = {k: v for k, v in artifact.items() if k != "models"}
    meta["model_file"] = path.with_suffix(".joblib").name
    with open(path.with_suffix(".json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, default=str)
    logger.info("Saved daily forecast artifact to %s", path)


def load_daily_models(path: str | Path) -> dict:
    import joblib

    return joblib.load(str(path))


# --------------------------------------------------------------------------
# 0mm daily recursive simulation
# --------------------------------------------------------------------------

def _rolling_mean(values: list[float], window: int) -> float:
    return float(np.mean(values[-window:]))


def _build_sim_features(
    idx_hist: dict[str, list[float]],
    precip_hist: list[float],
    weather: dict[str, float],
    current_date: pd.Timestamp,
    horizon: int = 1,
) -> pd.DataFrame:
    """Build the exact DAILY_FEATURES row from simulation state."""
    feat = {}
    for ind in INDICATORS:
        hist = idx_hist[ind]
        feat[ind] = hist[-1]
        feat[f"{ind}_lag1"] = hist[-2] if len(hist) >= 2 else hist[-1]
        feat[f"{ind}_lag2"] = hist[-3] if len(hist) >= 3 else hist[-1]
        feat[f"{ind}_roll7d_mean"] = _rolling_mean(hist, min(7, len(hist)))
        feat[f"{ind}_roll14d_mean"] = _rolling_mean(hist, min(14, len(hist)))
        feat[f"{ind}_roll30d_mean"] = _rolling_mean(hist, min(30, len(hist)))
    for col in WEATHER_COLS:
        feat[col] = weather[col]
    feat["year"] = current_date.year
    feat["month"] = current_date.month
    feat["day_of_year"] = current_date.dayofyear
    feat["week"] = current_date.isocalendar().week
    feat["days_since_previous_observation"] = 1
    feat["precip_cum7d"] = sum(precip_hist[-7:])
    feat["precip_cum14d"] = sum(precip_hist[-14:])
    feat["precip_cum30d"] = sum(precip_hist[-30:])
    feat["horizon_days"] = horizon
    return pd.DataFrame([feat])[DAILY_FEATURES]


def _init_histories(
    featured: pd.DataFrame,
    field: str,
    start_date: pd.Timestamp,
) -> tuple[dict[str, list[float]], list[float]]:
    """History (last ~30 days) of indices and precipitation up to start_date."""
    rows = featured[featured[INDEX_COLUMN] == field]
    rows = rows[pd.to_datetime(rows[DATE_COLUMN]) <= start_date].tail(30)
    idx_hist: dict[str, list[float]] = {}
    for ind in INDICATORS:
        vals = pd.to_numeric(rows[ind], errors="coerce").dropna().tolist()
        idx_hist[ind] = [float(v) for v in vals]
    precip = pd.to_numeric(rows["Precipitation (mm)"], errors="coerce").fillna(0).tolist()
    return idx_hist, [float(p) for p in precip]


def simulate_0mm(
    models: dict,
    featured: pd.DataFrame,
    climatology: pd.DataFrame,
    field: str,
    start_date: pd.Timestamp,
    n_days: int = 30,
    no_rain: bool = False,
) -> dict:
    """Recursive day-by-day simulation under 0 mm of additional water.

    Args:
        no_rain: when True, precipitation is set to 0 for the whole forecast
            period (no irrigation *and* no rainfall). When False, natural
            rainfall from day-of-year climatology is still simulated.

    Returns:
        { field, start_date, n_days, water_mm: 0.0, no_rain, days: [...] }
        where each day has { day, date, NDVI, MSAVI, NDMI, NDRE, RECI,
        condition, description }.
    """
    idx_hist, precip_hist = _init_histories(featured, field, start_date)
    if len(idx_hist["NDVI"]) == 0:
        raise ValueError(f"No history available for field {field!r} up to {start_date:%Y-%m-%d}.")

    # initial soil-moisture bucket: the field currently looks healthy (measured
    # indices are high), so assume the soil starts near capacity and drains
    # gradually as no water arrives.
    bucket = MOISTURE_CAPACITY_MM

    days: list[dict] = []
    anchor = start_date
    for d in range(1, n_days + 1):
        target_date = anchor + pd.Timedelta(days=d)
        doy = target_date.dayofyear
        weather = {col: float(climatology.loc[doy, col]) for col in WEATHER_COLS}
        # 0 mm irrigation AND (optionally) zero rainfall for the entire window
        rain_today = 0.0 if no_rain else float(climatology.loc[doy, "Precipitation (mm)"])
        weather["Precipitation (mm)"] = rain_today

        feats = _build_sim_features(idx_hist, precip_hist, weather, start_date, horizon=1)
        pred: dict[str, float] = {}
        for ind in INDICATORS:
            pred[ind] = float(models[ind].predict(feats)[0])
            pred[ind] = max(0.0, pred[ind])  # indices cannot be negative
        precip_hist.append(rain_today)

        # water-balance: soil loses water daily through evapotranspiration
        bucket += rain_today
        bucket -= ET_DAILY_MM
        bucket = max(bucket, MIN_BUCKET_MM)
        ratio = min(1.0, bucket / MOISTURE_CAPACITY_MM)
        if ratio < 1.0:
            green_scale = 1.0 - GREEN_FACTOR * (1.0 - ratio)
            moist_scale = 1.0 - MOIST_FACTOR * (1.0 - ratio)
            for ind in ("NDVI", "NDRE", "RECI", "MSAVI"):
                pred[ind] *= green_scale
            pred["NDMI"] *= moist_scale
        for ind in INDICATORS:
            pred[ind] = max(0.0, pred[ind])
            idx_hist[ind].append(pred[ind])

        score = compute_health_score(pd.DataFrame([pred])).iloc[0]
        cond = assign_condition(pd.Series([score])).iloc[0]
        days.append({
            "day": d,
            "date": target_date.strftime("%Y-%m-%d"),
            "NDVI": round(pred["NDVI"], 4),
            "MSAVI": round(pred["MSAVI"], 4),
            "NDMI": round(pred["NDMI"], 4),
            "NDRE": round(pred["NDRE"], 4),
            "RECI": round(pred["RECI"], 4),
            "soil_moisture": round(ratio, 3),
            "condition": cond,
            "description": condition_plain_text(cond),
        })
        start_date = target_date

    return {
        "field": field,
        "start_date": anchor.strftime("%Y-%m-%d"),
        "n_days": n_days,
        "water_mm": 0.0,
        "water_unit": "mm",
        "no_rain": no_rain,
        "days": days,
    }