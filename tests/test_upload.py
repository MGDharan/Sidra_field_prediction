"""Tests for the user-upload + retrain workflow."""
import io
import os
import sys

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.getcwd())

from backend.main import app

client = TestClient(app)

INDICES = ["NDVI", "MSAVI", "NDMI", "NDRE", "RECI"]
WEATHER = [
    "Max Deg.C", "Min Deg.C", "Wind Speed (m/s)", "Humidity (%)",
    "Precipitation (mm)", "Heat Stress", "Cold Stress",
]


def make_index_excel(index: str, n: int = 400) -> io.BytesIO:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2022-01-01", periods=n, freq="7D")
    df = pd.DataFrame({"Field name": ["Field 1"] * n, "Date": dates})
    for c in WEATHER:
        if c == "Heat Stress":
            df[c] = rng.integers(0, 2, n)
        elif c == "Cold Stress":
            df[c] = rng.integers(0, 2, n)
        else:
            df[c] = rng.uniform(0, 30, n).round(1)
    if index == "RECI":
        df[index] = rng.uniform(1, 10, n).round(3)
    else:
        df[index] = rng.uniform(0.1, 0.8, n).round(3)
    buf = io.BytesIO()
    df.to_excel(buf, index=False)
    buf.seek(0)
    return buf


def make_upload_files(n=400):
    files = []
    for ind in INDICES:
        buf = make_index_excel(ind, n)
        files.append(
            ("files", (f"BETEL {ind}.xlsx", buf.getvalue(),
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"))
        )
    return files


def test_upload_invalid_file_type_rejected():
    r = client.post(
        "/upload",
        files=[("files", ("bad.txt", b"not excel", "text/plain"))],
    )
    assert r.status_code == 400
    assert "only Excel" in r.json()["detail"]


def test_upload_missing_index_files_rejected():
    buf = make_index_excel("NDVI")
    r = client.post(
        "/upload",
        files=[("files", ("BETEL NDVI.xlsx", buf.getvalue(),
                          "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"))],
    )
    assert r.status_code == 400
    assert "Missing index file" in r.json()["detail"]


def test_upload_and_train_success():
    r = client.post("/upload", files=make_upload_files(n=120))
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["fields"] == ["Field 1"]
    assert body["rows"] > 0
    assert body["n_pairs"] > 0
    assert len(body["files"]) == 5
    assert "avg_rmse" in body["validation"]


def test_upload_refreshes_fields_and_forecast():
    r = client.post("/upload", files=make_upload_files(n=120))
    assert r.status_code == 200
    fields = client.get("/fields").json()["fields"]
    assert "Field 1" in fields
    r2 = client.post("/forecast", json={"field": "Field 1"})
    assert r2.status_code == 200
    body = r2.json()
    assert body["n_days"] == 30
    assert len(body["days"]) == 30