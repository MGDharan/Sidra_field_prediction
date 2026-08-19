"""User-uploaded data training workflow.

Uploaded index Excel files (one per vegetation index: NDVI, MSAVI, NDMI,
NDRE, RECI) are validated, saved, run through the same pipeline as the
built-in dataset (load -> clean -> preprocess -> features), and used to
retrain the daily forecast model. The backend reloads its runtime state
after a successful training run.
"""
from __future__ import annotations

import json
import logging
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.data import cleaning, loader, preprocessing
from src.data.quality_report import generate_data_quality_report
from src.features.engineering import build_features
from src.models.daily_forecast import save_daily_artifact, train_daily_full, walk_forward_validate
from src.utils.config import load_config

logger = logging.getLogger(__name__)

INDEX_COLUMN = "Field name"
DATE_COLUMN = "Date"
MERGE_KEYS = [INDEX_COLUMN, DATE_COLUMN]
REQUIRED_INDICES = ["NDVI", "MSAVI", "NDMI", "NDRE", "RECI"]


class UploadError(Exception):
    """Raised when uploaded files cannot be validated or trained on."""


def _detect_index_column(df: pd.DataFrame) -> str:
    for col in REQUIRED_INDICES:
        if col in df.columns:
            return col
    return ""


def load_uploaded_files(paths: list[Path]) -> pd.DataFrame:
    """Load and merge user-uploaded per-index Excel files into one frame.

    Mirrors ``src.data.loader.load_dataset`` but works from explicit file
    paths instead of a configured glob. Validates that every required
    vegetation index is present across the uploaded files.
    """
    frames = []
    found = set()
    for p in paths:
        df = loader.load_index_file(p, INDEX_COLUMN, DATE_COLUMN)
        ind = _detect_index_column(df)
        if ind:
            found.add(ind)
        frames.append(df)
    missing = set(REQUIRED_INDICES) - found
    if missing:
        raise UploadError(f"Missing index file(s): {sorted(missing)}. "
                          "Upload one Excel file per index (NDVI, MSAVI, NDMI, NDRE, RECI).")

    merged = loader.merge_index_files(frames, MERGE_KEYS)
    merged = loader.drop_duplicate_merge_columns(merged)
    merged[DATE_COLUMN] = pd.to_datetime(merged[DATE_COLUMN], errors="coerce")
    merged = merged.sort_values([INDEX_COLUMN, DATE_COLUMN]).reset_index(drop=True)
    return merged


def save_uploads(files) -> list[Path]:
    """Persist uploaded files to a per-run temp directory; return the paths."""
    temp_dir = Path(tempfile.mkdtemp(prefix="upload_"))
    saved = []
    for f in files:
        if not f.filename or not f.filename.lower().endswith((".xlsx", ".xls")):
            raise UploadError(f"{f.filename}: only Excel files (.xlsx) are supported")
        dest = temp_dir / Path(f.filename).name
        dest.write_bytes(f.file.read())
        saved.append(dest)
    return saved


def train_from_uploads(paths: list[Path], cfg: dict | None = None) -> dict:
    """Run the full pipeline + retrain the daily forecast on uploaded data.

    Returns a summary of what was trained and the resulting fields, so the
    caller can refresh its runtime state.
    """
    cfg = cfg or load_config()
    raw = load_uploaded_files(paths)

    result = cleaning.clean(raw.copy(), cfg)
    cleaned = result["df"]
    report_path = generate_data_quality_report(raw, cleaned, result["summary"], cfg)

    missing_cfg = cfg["missing"]
    processed = preprocessing.build_imputed_dataset(
        cleaned,
        missing_cfg["methods"],
        missing_cfg["interp_max_gap_days"],
        missing_cfg["interp_min_observations"],
    )
    processed.to_csv("data/processed/processed_imputed.csv", index=False)

    featured = build_features(processed, cfg)
    featured.to_csv("data/processed/featured.csv", index=False)

    horizon = cfg["targets"]["forecast_horizon_days"]
    params = cfg["models"]["forecast"]["params"]

    validation = walk_forward_validate(featured, params, max_horizon_days=horizon)
    with open("models/validation.json", "w", encoding="utf-8") as fh:
        json.dump(validation, fh, indent=2, default=str)

    artifact = train_daily_full(featured, params, max_horizon_days=horizon)
    save_daily_artifact(artifact, cfg["outputs"]["models_dir"] + "/daily_forecast")

    summary = {
        "status": "ok",
        "fields": sorted(featured[INDEX_COLUMN].unique().tolist()),
        "rows": int(len(featured)),
        "n_pairs": artifact["n_pairs"],
        "files": [p.name for p in paths],
        "report": str(report_path),
        "trained_at": datetime.now().isoformat(),
        "validation": {
            "condition_accuracy": validation["overall"].get("condition_accuracy"),
            "avg_rmse": validation["overall"].get("avg_rmse"),
            "avg_r2": validation["overall"].get("avg_r2"),
        },
    }
    logger.info("Trained on uploaded data: %d rows, %d pairs", summary["rows"], summary["n_pairs"])
    return summary


def train_from_upload_objects(files, cfg: dict | None = None) -> dict:
    """Convenience wrapper: save UploadFile objects, train, clean up temp files."""
    cfg = cfg or load_config()
    temp_dir = Path(tempfile.mkdtemp(prefix="upload_"))
    try:
        paths = []
        for f in files:
            if not f.filename or not f.filename.lower().endswith((".xlsx", ".xls")):
                raise UploadError(f"{f.filename}: only Excel files (.xlsx) are supported")
            dest = temp_dir / Path(f.filename).name
            dest.write_bytes(f.file.read())
            paths.append(dest)
        return train_from_uploads(paths, cfg)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)