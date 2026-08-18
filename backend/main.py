"""FastAPI backend - 0mm 30-day day-by-day forecast.

Run:
    uvicorn backend.main:app --host 0.0.0.0 --port 8000

Single purpose: given the land data, return the Day 1..30 prediction of
NDVI / MSAVI / NDMI / NDRE / RECI under 0 mm of additional water, with a
plain-language condition for each day.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.models.daily_forecast import (
    build_climatology,
    load_daily_models,
    simulate_0mm,
)
from src.reporting.pdf_report import render_pdf_report
from src.reporting.report import render_validation_report
from src.utils.config import load_config, setup_logging

setup_logging()
logger = logging.getLogger(__name__)

app = FastAPI(
    title="0mm 30-Day Land Forecast",
    description="Day-by-day vegetation forecast for 30 days under 0 mm of "
                "additional water. Predictions are model-based estimates.",
    version="1.0.0",
)

cfg = load_config()
featured = pd.read_csv("data/processed/featured.csv", parse_dates=["Date"])
FIELDS = sorted(featured["Field name"].unique().tolist())

DAILY_MODELS = load_daily_models(cfg["outputs"]["models_dir"] + "/daily_forecast.joblib")
DAILY_CLIMATOLOGY = build_climatology(featured)
N_DAYS = cfg["targets"]["forecast_horizon_days"]
logger.info("Daily 0mm forecast ready: %d regressors, horizon %d days", len(DAILY_MODELS), N_DAYS)

_STATIC = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(_STATIC)), name="static")

_VALIDATION_PATH = Path(cfg["outputs"]["models_dir"]) / "validation.json"
VALIDATION: dict = {}
if _VALIDATION_PATH.exists():
    VALIDATION = json.loads(_VALIDATION_PATH.read_text(encoding="utf-8"))
    logger.info("Loaded time-series validation metrics.")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(str(_STATIC / "index.html"))


class ForecastRequest(BaseModel):
    field: str = Field(..., description="Land/field identifier")
    date: str | None = Field(None, description="Start date (YYYY-MM-DD). Defaults to last available day.")
    no_rain: bool = Field(False, description="True = 0 mm water AND no rainfall for the whole period.")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "fields": len(FIELDS)}


@app.get("/fields")
def list_fields() -> dict:
    return {"fields": FIELDS}


@app.post("/forecast")
def forecast(req: ForecastRequest) -> dict:
    """Day-by-day 30-day forecast under 0 mm of water.

    Returns for every day the predicted NDVI, MSAVI, NDMI, NDRE, RECI, the
    land condition label, and a plain-language description.
    """
    return _run_forecast(req.field, req.date, req.no_rain)


@app.get("/forecast")
def forecast_get(field: str = "Vaazhai", date: str | None = None, no_rain: bool = False) -> dict:
    """Same forecast, browser-friendly (works from a plain GET in the browser)."""
    return _run_forecast(field, date, no_rain)


def _run_forecast(field: str, date: str | None, no_rain: bool = False) -> dict:
    if field not in FIELDS:
        raise HTTPException(status_code=404, detail=f"Unknown land/field {field!r}")
    start = pd.to_datetime(date) if date else None
    start = start or pd.to_datetime(featured["Date"]).max()
    try:
        return simulate_0mm(
            DAILY_MODELS, featured, DAILY_CLIMATOLOGY,
            field, start, n_days=N_DAYS, no_rain=no_rain,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/validation")
def validation() -> dict:
    """Time-series (walk-forward) validation metrics: accuracy, RMSE, R2."""
    if not VALIDATION:
        raise HTTPException(status_code=404,
                            detail="No validation metrics. Run `python -m src.train` first.")
    return VALIDATION


@app.get("/forecast/report")
def forecast_report(field: str = "Vaazhai", date: str | None = None,
                    no_rain: bool = False, format: str = "pdf") -> Response:
    """Full validation + forecast report. `format` = pdf (default) or html.

    Downloadable in the browser.
    """
    if not VALIDATION:
        raise HTTPException(status_code=404,
                            detail="No validation metrics. Run `python -m src.train` first.")
    result = _run_forecast(field, date, no_rain)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    fname = f"forecast_report_{field}_{'no_rain' if no_rain else '0mm'}_{stamp}"

    if format == "html":
        html = render_validation_report(field, result, VALIDATION)
        return HTMLResponse(content=html, headers={
            "Content-Disposition": f'attachment; filename="{fname}.html"'
        })
    pdf = render_pdf_report(field, result, VALIDATION)
    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{fname}.pdf"'},
    )