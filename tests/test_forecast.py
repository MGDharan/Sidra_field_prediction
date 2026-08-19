import os
import sys

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.getcwd())

from backend.main import app
from src.models import daily_forecast as dly

client = TestClient(app)

FIELD_NAME = "Field 1"


def make_featured_df():
    dates = pd.date_range("2024-01-01", periods=730, freq="1D")
    n = len(dates)
    rng = np.random.default_rng(3)
    df = pd.DataFrame(
        {
            "Field name": ["F1"] * n,
            "Date": dates,
            "NDVI": rng.uniform(0.2, 0.9, n).round(3),
            "MSAVI": rng.uniform(0.1, 0.7, n).round(3),
            "NDMI": rng.uniform(-0.05, 0.45, n).round(3),
            "NDRE": rng.uniform(0.1, 0.65, n).round(3),
            "RECI": rng.uniform(0.5, 10.0, n).round(3),
            "Max Deg.C": rng.uniform(20, 40, n).round(1),
            "Min Deg.C": rng.uniform(15, 30, n).round(1),
            "Wind Speed (m/s)": rng.uniform(0.5, 8, n).round(1),
            "Humidity (%)": rng.uniform(30, 95, n).round(1),
            "Precipitation (mm)": rng.uniform(0, 25, n).round(1),
            "Heat Stress": rng.integers(0, 2, n),
            "Cold Stress": rng.integers(0, 2, n),
            "year": pd.to_datetime(dates).year,
            "month": pd.to_datetime(dates).month,
            "day_of_year": pd.to_datetime(dates).dayofyear,
            "week": pd.to_datetime(dates).isocalendar().week,
            "days_since_previous_observation": 1,
        }
    )
    for ind in ["NDVI", "MSAVI", "NDMI", "NDRE", "RECI"]:
        df[f"{ind}_lag1"] = df[ind].shift(1)
        df[f"{ind}_lag2"] = df[ind].shift(2)
        for w in [7, 14, 30]:
            df[f"{ind}_roll{w}d_mean"] = df[ind].rolling(w).mean()
    df["precip_cum7d"] = df["Precipitation (mm)"].rolling(7).sum()
    df["precip_cum14d"] = df["Precipitation (mm)"].rolling(14).sum()
    df["precip_cum30d"] = df["Precipitation (mm)"].rolling(30).sum()
    df["horizon_days"] = 1
    df["NDVI_missing_flag"] = 1
    df.loc[::3, "NDVI_missing_flag"] = 0
    return df.dropna().reset_index(drop=True)


# ---------------------------------------------------------------- condition

def test_compute_health_score_and_condition():
    df = pd.DataFrame({"NDVI": [0.8], "MSAVI": [0.6], "NDMI": [0.4],
                       "NDRE": [0.6], "RECI": [8.0]})
    score = dly.compute_health_score(df).iloc[0]
    assert 0.0 <= score <= 1.0
    cond = dly.assign_condition(pd.Series([score])).iloc[0]
    assert cond == "Healthy"
    assert "excellent health" in dly.condition_plain_text(cond)


def test_condition_plain_text_all_classes():
    for cls in dly.CLASS_ORDER:
        assert len(dly.condition_plain_text(cls)) > 10


# ---------------------------------------------------------------- daily model

def test_build_multihorizon_dataset_shape():
    df = make_featured_df()
    out, feats = dly.build_multihorizon_dataset(df, max_horizon_days=15)
    assert "horizon_days" in out.columns
    assert "future_NDVI" in out.columns
    assert (out["horizon_days"] >= 1).all()
    assert (out["horizon_days"] <= 15).all()
    assert set(feats) == set(dly.DAILY_FEATURES)


def test_train_daily_forecast_end_to_end(tmp_path):
    df = make_featured_df()
    split = {
        "train_start": "2024-01-01", "train_end": "2024-05-31",
        "test_start": "2024-06-01", "test_end": "2024-12-31",
    }
    params = {"n_estimators": 20, "max_depth": 3, "learning_rate": 0.1, "random_state": 42}
    artifact = dly.train_daily_forecast(df, split, params, max_horizon_days=15)
    assert set(artifact["models"]) == set(dly.INDICATORS)
    assert artifact["avg_rmse"] >= 0
    dly.save_daily_artifact(artifact, str(tmp_path / "daily"))
    assert (tmp_path / "daily.joblib").exists()
    assert (tmp_path / "daily.json").exists()


def test_simulate_0mm_produces_30_days(tmp_path):
    df = make_featured_df()
    models = {}
    for ind in dly.INDICATORS:
        from xgboost import XGBRegressor
        m = XGBRegressor(n_estimators=20, max_depth=3, random_state=42)
        m.fit(df[dly.DAILY_FEATURES], df[ind])
        models[ind] = m
    clim = dly.build_climatology(df)
    result = dly.simulate_0mm(models, df, clim, "F1", pd.Timestamp("2024-06-01"), 30)
    assert len(result["days"]) == 30
    assert result["water_mm"] == 0.0
    assert result["days"][0]["date"] == "2024-06-02"
    assert result["days"][-1]["date"] == "2024-07-01"
    for row in result["days"]:
        for ind in dly.INDICATORS:
            assert row[ind] >= 0
        assert row["condition"] in dly.CLASS_ORDER
        assert "description" in row


# ---------------------------------------------------------------- API

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_fields():
    r = client.get("/fields")
    assert r.status_code == 200
    assert FIELD_NAME in r.json()["fields"]


def test_forecast_returns_30_days_with_plain_text():
    r = client.post("/forecast", json={"field": FIELD_NAME})
    assert r.status_code == 200
    body = r.json()
    assert body["n_days"] == 30
    assert body["water_mm"] == 0.0
    assert len(body["days"]) == 30
    assert body["days"][0]["day"] == 1
    assert body["days"][-1]["day"] == 30
    day1 = body["days"][0]
    for ind in ["NDVI", "MSAVI", "NDMI", "NDRE", "RECI"]:
        assert ind in day1
    assert day1["condition"] in dly.CLASS_ORDER
    assert isinstance(day1["description"], str) and len(day1["description"]) > 10


def test_forecast_unknown_field_404():
    r = client.post("/forecast", json={"field": "Missing"})
    assert r.status_code == 404


def test_simulate_0mm_no_rain():
    df = make_featured_df()
    models = {}
    for ind in dly.INDICATORS:
        from xgboost import XGBRegressor
        m = XGBRegressor(n_estimators=20, max_depth=3, random_state=42)
        m.fit(df[dly.DAILY_FEATURES], df[ind])
        models[ind] = m
    clim = dly.build_climatology(df)
    result = dly.simulate_0mm(models, df, clim, "F1", pd.Timestamp("2024-06-01"), 30, no_rain=True)
    assert result["no_rain"] is True
    assert len(result["days"]) == 30
    # no-rain must not be drier-than-climate in the cumulative-moisture sense;
    # each simulated day still carries values and a condition
    for row in result["days"]:
        for ind in dly.INDICATORS:
            assert row[ind] >= 0
        assert row["condition"] in dly.CLASS_ORDER


def test_api_no_rain_returns_30_days():
    r = client.post("/forecast", json={"field": FIELD_NAME, "no_rain": True})
    assert r.status_code == 200
    body = r.json()
    assert body["no_rain"] is True
    assert body["water_mm"] == 0.0
    assert len(body["days"]) == 30


def test_validation_endpoint():
    r = client.get("/validation")
    assert r.status_code == 200
    v = r.json()
    assert "overall" in v
    assert "condition_accuracy" in v["overall"]
    assert "avg_rmse" in v["overall"]
    assert "avg_r2" in v["overall"]


def test_forecast_report_endpoint_html():
    r = client.get("/forecast/report", params={"field": FIELD_NAME, "no_rain": True, "format": "html"})
    assert r.status_code == 200
    html = r.text
    assert "Time-Series Validation" in html
    assert "NDVI" in html


def test_forecast_report_endpoint_pdf():
    r = client.get("/forecast/report", params={"field": FIELD_NAME, "no_rain": True})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/pdf")
    assert r.content.startswith(b"%PDF")


def test_walk_forward_validate_runs():
    df = make_featured_df()
    params = {"n_estimators": 20, "max_depth": 3, "learning_rate": 0.1, "random_state": 42}
    v = dly.walk_forward_validate(df, params, max_horizon_days=15)
    assert v["folds"]
    o = v["overall"]
    assert "future_NDVI" in o
    assert "condition_accuracy" in o
    assert "avg_rmse" in o
    assert o["avg_rmse"] >= 0


def test_train_daily_full_uses_all_pairs():
    df = make_featured_df()
    params = {"n_estimators": 20, "max_depth": 3, "learning_rate": 0.1, "random_state": 42}
    artifact = dly.train_daily_full(df, params, max_horizon_days=15)
    assert set(artifact["models"]) == set(dly.INDICATORS)
    assert artifact["n_pairs"] > 0
