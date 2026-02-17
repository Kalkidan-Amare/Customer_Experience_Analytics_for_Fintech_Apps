"""VADER-based sentiment scoring.

Adds ``sentiment_score`` (compound) and ``sentiment_label`` columns.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from src.cea.config import (
    DATA_PROCESSED_DIR,
    NEGATIVE_THRESHOLD,
    POSITIVE_THRESHOLD,
)

logger = logging.getLogger(__name__)


def label_from_compound(score: float) -> str:
    """Map VADER compound score to a human-readable label."""
    if score >= POSITIVE_THRESHOLD:
        return "positive"
    if score <= NEGATIVE_THRESHOLD:
        return "negative"
    return "neutral"


def compute_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """Return *df* augmented with sentiment columns.

    Parameters
    ----------
    df:
        Must contain a ``review`` column.
    """
    analyzer = SentimentIntensityAnalyzer()
    scores = (
        df["review"]
        .fillna("")
        .astype(str)
        .apply(analyzer.polarity_scores)
    )
    out = df.copy()
    out["sentiment_score"] = scores.apply(lambda s: s["compound"])
    out["sentiment_label"] = out["sentiment_score"].apply(label_from_compound)
    logger.info("Computed sentiment for %d reviews", len(out))
    return out


def run_sentiment(
    clean_path: Path | None = None,
    out_dir: Path = DATA_PROCESSED_DIR,
) -> Path:
    """Load cleaned reviews, score sentiment, and save.

    Returns path to the output CSV.
    """
    clean_path = clean_path or (out_dir / "reviews_clean.csv")
    if not clean_path.exists():
        raise FileNotFoundError(clean_path)

    df = pd.read_csv(clean_path)
    result = compute_sentiment(df)
    out = out_dir / "reviews_sentiment.csv"
    result.to_csv(out, index=False)
    logger.info("Saved sentiment → %s", out)
    return out
