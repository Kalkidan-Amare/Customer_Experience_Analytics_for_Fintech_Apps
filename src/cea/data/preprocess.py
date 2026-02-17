"""Review data preprocessing.

Cleans, deduplicates, and normalises raw review CSVs into a single
analysis-ready dataset.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.cea.config import DATA_PROCESSED_DIR, DATA_RAW_DIR

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS: frozenset[str] = frozenset(
    {"review", "rating", "date", "bank", "source"}
)


def load_raw_reviews(raw_dir: Path = DATA_RAW_DIR) -> pd.DataFrame:
    """Concatenate all ``*_reviews.csv`` files from *raw_dir*.

    Raises
    ------
    FileNotFoundError
        If no CSV files are found.
    """
    files = sorted(raw_dir.glob("*_reviews.csv"))
    if not files:
        raise FileNotFoundError(f"No raw review CSVs in {raw_dir}")
    dfs = [pd.read_csv(fp) for fp in files]
    combined = pd.concat(dfs, ignore_index=True)
    logger.info("Loaded %d raw reviews from %d files", len(combined), len(files))
    return combined


def clean_reviews(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of *df*.

    Steps
    -----
    1. Standardise column names (lowercase, stripped).
    2. Validate required columns exist.
    3. Drop rows with empty review text.
    4. Coerce ``rating`` to numeric.
    5. Normalise ``date`` to ``datetime.date``.
    6. Remove exact duplicates (review + rating + date + bank).
    7. Back-fill metadata defaults.
    """
    out = df.copy()
    out.columns = [c.strip().lower() for c in out.columns]

    missing = REQUIRED_COLUMNS - set(out.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Text cleanup
    out["review"] = out["review"].fillna("").astype(str).str.strip()
    out = out[out["review"].str.len() > 0]

    # Numeric rating
    out["rating"] = pd.to_numeric(out["rating"], errors="coerce")

    # Date normalisation
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.date

    # Deduplication
    before = len(out)
    out = out.drop_duplicates(
        subset=["review", "rating", "date", "bank"]
    ).reset_index(drop=True)
    logger.info("Removed %d duplicates", before - len(out))

    # Defaults
    out["bank"] = out["bank"].fillna("Unknown")
    out["source"] = out["source"].fillna("Google Play")
    return out


def preprocess(
    raw_dir: Path = DATA_RAW_DIR,
    out_dir: Path = DATA_PROCESSED_DIR,
) -> Path:
    """End-to-end preprocessing: load → clean → save.

    Returns the path to the cleaned CSV.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = load_raw_reviews(raw_dir)
    clean = clean_reviews(raw)
    out_path = out_dir / "reviews_clean.csv"
    clean.to_csv(out_path, index=False)
    logger.info("Saved %d clean reviews → %s", len(clean), out_path)
    return out_path
