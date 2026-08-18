"""Project utilities: config loading and logging setup."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import yaml


def load_config(path: str | Path = "configs/config.yaml") -> dict:
    """Load YAML configuration."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    return cfg


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logging with a single handler."""
    root = logging.getLogger()
    if root.handlers:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    )
    root.addHandler(handler)
    root.setLevel(level)