"""Train the 0mm 30-day day-by-day forecast model.

Run:
    python -m src.train --config configs/config.yaml

1. Time-series validation: expanding-window walk-forward (XGBoost), reports
   per-indicator MAE / RMSE / R2 and overall condition accuracy.
2. Final model trained on the COMPLETE dataset for production predictions.
"""
from __future__ import annotations

import argparse
import json
import logging

import pandas as pd

from src.models.daily_forecast import (
    save_daily_artifact,
    train_daily_full,
    walk_forward_validate,
)
from src.utils.config import load_config, setup_logging

logger = logging.getLogger(__name__)


def main(cfg_path: str) -> None:
    cfg = load_config(cfg_path)
    featured = pd.read_csv("data/processed/featured.csv", parse_dates=["Date"])
    horizon = cfg["targets"]["forecast_horizon_days"]
    params = cfg["models"]["forecast"]["params"]

    # 1) Time-series validation (walk-forward, no leakage)
    logger.info("=== Time-series validation ===")
    validation = walk_forward_validate(featured, params, max_horizon_days=horizon)
    overall = validation["overall"]

    print("TIME-SERIES VALIDATION (walk-forward, XGBoost):")
    print("  folds: %s", list(validation["folds"]))
    for t, m in overall.items():
        if t.startswith("future_") or t in ("condition_accuracy",):
            print(f"  {t:>18}: {m}")
    print(f"  avg_rmse={overall['avg_rmse']:.4f}  avg_r2={overall['avg_r2']:.4f}  "
          f"condition_accuracy={overall['condition_accuracy']:.4f}")
    with open("models/validation.json", "w", encoding="utf-8") as fh:
        json.dump(validation, fh, indent=2, default=str)
    print("Saved models/validation.json")

    # 2) Final model on the COMPLETE dataset
    logger.info("=== Final model (complete data) ===")
    artifact = train_daily_full(featured, params, max_horizon_days=horizon)
    save_daily_artifact(artifact, cfg["outputs"]["models_dir"] + "/daily_forecast")
    print(f"Trained final model on complete dataset ({artifact['n_pairs']} pairs).")
    print("Saved models/daily_forecast.joblib")
    print("FINISHED")


if __name__ == "__main__":
    setup_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    main(args.config)