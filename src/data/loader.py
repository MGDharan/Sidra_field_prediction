"""Dataset loading utilities.

Raw data is loaded from the configured Excel files and merged into a single
long/tidy frame keyed by field identifier and date. Raw files are never
modified.
"""
from __future__ import annotations

import glob
import hashlib
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


class DataLoadError(Exception):
    """Raised when raw data cannot be loaded or validated."""


def _file_hash(path: Path, blocksize: int = 1 << 20) -> str:
    """SHA-256 hash of a file, used for dataset versioning."""
    hasher = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(blocksize), b""):
            hasher.update(block)
    return hasher.hexdigest()


def discover_index_files(raw_dir: str | Path, pattern: str) -> list[Path]:
    """Return the raw Excel files matching the configured glob pattern."""
    files = sorted(glob.glob(str(Path(raw_dir) / pattern)))
    if not files:
        raise DataLoadError(
            f"No index files matched pattern {pattern!r} in {raw_dir!r}"
        )
    return [Path(f) for f in files]


def load_index_file(path: str | Path, index_column: str, date_column: str) -> pd.DataFrame:
    """Load a single raw index Excel file."""
    path = Path(path)
    logger.info("Loading raw file: %s", path.name)
    if not path.exists():
        raise DataLoadError(f"Raw file does not exist: {path}")
    df = pd.read_excel(path)
    required = {index_column, date_column}
    missing = required - set(df.columns)
    if missing:
        raise DataLoadError(
            f"File {path.name} missing required columns: {sorted(missing)}"
        )
    df["_source_file"] = path.name
    df["_source_hash"] = _file_hash(path)
    return df


def merge_index_files(frames: list[pd.DataFrame], merge_keys: list[str]) -> pd.DataFrame:
    """Merge per-index frames into a single frame on field + date."""
    if not frames:
        raise DataLoadError("No frames to merge.")
    merged = frames[0]
    for extra in frames[1:]:
        merged = merged.merge(
            extra,
            on=merge_keys,
            how="outer",
            suffixes=("", "_drop"),
        )
    return merged


def drop_duplicate_merge_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Remove columns produced by pandas merge suffixes."""
    cols = [c for c in frame.columns if not c.endswith("_drop")]
    return frame[cols].copy()


def load_dataset(cfg: dict) -> pd.DataFrame:
    """Load and merge all raw index files into one tidy frame."""
    data_cfg = cfg["data"]
    raw_dir = Path(data_cfg["raw_dir"])
    pattern = data_cfg["index_files"][0]["glob"]
    index_column = data_cfg["index_files"][0]["index_column"]
    date_column = data_cfg["index_files"][0]["date_column"]

    files = discover_index_files(raw_dir, pattern)
    frames = []
    for f in files:
        df = load_index_file(f, index_column, date_column)
        frames.append(df)

    merged = merge_index_files(frames, data_cfg["merge_keys"])
    merged = drop_duplicate_merge_columns(merged)

    merged[date_column] = pd.to_datetime(merged[date_column], errors="coerce")
    merged = merged.sort_values([index_column, date_column]).reset_index(drop=True)

    logger.info(
        "Loaded %d rows, %d columns from %d files", merged.shape[0], merged.shape[1], len(files)
    )
    return merged
