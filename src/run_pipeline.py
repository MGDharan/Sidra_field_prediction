"""End-to-end pipeline: load -> clean -> preprocess -> features -> report.

Usage:
    python src/run_pipeline.py [--config configs/config.yaml]
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from src.data import cleaning, loader, preprocessing
from src.data.quality_report import generate_data_quality_report
from src.features.engineering import build_features
from src.utils.config import load_config, setup_logging

logger = logging.getLogger(__name__)


def main(cfg_path: str) -> None:
    cfg = load_config(cfg_path)

    # --- Phase 1: load ---
    logger.info("=== Phase 1: Load ===")
    raw = loader.load_dataset(cfg)
    print(f"RAW shape: {raw.shape}")

    # --- Phase 1b: clean ---
    logger.info("=== Phase 2: Clean ===")
    result = cleaning.clean(raw.copy(), cfg)
    cleaned = result["df"]
    print(f"CLEAN shape: {cleaned.shape}")
    print("CLEAN summary:", result["summary"])

    # --- data-quality report ---
    report_path = generate_data_quality_report(
        raw, cleaned, result["summary"], cfg
    )
    print(f"REPORT: {report_path}")

    # --- preprocess / impute ---
    logger.info("=== Preprocess (missing-value treatment) ===")
    missing_cfg = cfg["missing"]
    processed = preprocessing.build_imputed_dataset(
        cleaned,
        missing_cfg["methods"],
        missing_cfg["interp_max_gap_days"],
        missing_cfg["interp_min_observations"],
    )
    processed.to_csv("data/processed/processed_imputed.csv", index=False)
    print(f"IMPUTED shape: {processed.shape}")

    # --- feature engineering ---
    logger.info("=== Feature engineering ===")
    featured = build_features(processed, cfg)
    featured.to_csv("data/processed/featured.csv", index=False)
    print(f"FEATURED shape: {featured.shape}")
    print(f"FEATURED columns: {list(featured.columns)}")


if __name__ == "__main__":
    setup_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    main(args.config)