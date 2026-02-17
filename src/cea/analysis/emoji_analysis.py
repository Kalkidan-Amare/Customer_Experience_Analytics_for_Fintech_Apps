"""Emoji extraction and frequency / sentiment analysis.

Produces:
- ``emoji_counts.csv``: per-bank emoji frequency.
- ``emoji_sentiment.csv``: mean sentiment per emoji per bank.
"""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from pathlib import Path

import emoji
import pandas as pd

from src.cea.config import DATA_PROCESSED_DIR

logger = logging.getLogger(__name__)

_EMOJI_RE = emoji.get_emoji_regexp()


def extract_emojis(text: str) -> list[str]:
    """Return all emoji characters found in *text*."""
    if not isinstance(text, str):
        return []
    return [m.group(0) for m in _EMOJI_RE.finditer(text)]


def compute_emoji_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Count emojis per bank.

    Returns a DataFrame with columns ``bank, emoji, count``.
    """
    rows: list[dict] = []
    for bank, sub in df.groupby("bank"):
        counter: Counter[str] = Counter()
        for txt in sub["review"].fillna("").astype(str):
            counter.update(extract_emojis(txt))
        for e, c in counter.items():
            rows.append({"bank": bank, "emoji": e, "count": int(c)})
    out = pd.DataFrame(rows)
    if not out.empty:
        out.sort_values(["bank", "count"], ascending=[True, False], inplace=True)
    return out


def compute_emoji_sentiment(
    df: pd.DataFrame,
    sentiment_col: str = "sentiment_score",
) -> pd.DataFrame:
    """Mean sentiment per emoji per bank.

    *df* must have ``review``, ``bank``, and *sentiment_col* columns.
    """
    agg: dict[tuple[str, str], list[float]] = defaultdict(list)
    for _, row in df.iterrows():
        emjs = extract_emojis(str(row.get("review", "")))
        if not emjs:
            continue
        sc = row.get(sentiment_col)
        if pd.isna(sc):
            continue
        bank = row.get("bank", "Unknown")
        for e in emjs:
            agg[(bank, e)].append(float(sc))

    rows = [
        {"bank": b, "emoji": e, "n": len(v), "sentiment_mean": sum(v) / len(v)}
        for (b, e), v in agg.items()
        if v
    ]
    out = pd.DataFrame(rows)
    if not out.empty:
        out.sort_values(["bank", "n"], ascending=[True, False], inplace=True)
    return out


def run_emoji(
    clean_path: Path | None = None,
    sentiment_path: Path | None = None,
    out_dir: Path = DATA_PROCESSED_DIR,
) -> tuple[Path, Path | None]:
    """Compute emoji counts (and optional sentiment), write CSVs."""
    clean_path = clean_path or (out_dir / "reviews_clean.csv")
    sentiment_path = sentiment_path or (out_dir / "reviews_sentiment.csv")

    if not clean_path.exists():
        raise FileNotFoundError(clean_path)

    df = pd.read_csv(clean_path)
    counts = compute_emoji_counts(df)
    counts_path = out_dir / "emoji_counts.csv"
    counts.to_csv(counts_path, index=False)
    logger.info("Saved emoji counts → %s", counts_path)

    sent_out_path: Path | None = None
    if sentiment_path.exists():
        sent_df = pd.read_csv(sentiment_path)
        merged = df.merge(
            sent_df[["review", "sentiment_score"]], on="review", how="left"
        )
        emoji_sent = compute_emoji_sentiment(merged)
        sent_out_path = out_dir / "emoji_sentiment.csv"
        emoji_sent.to_csv(sent_out_path, index=False)
        logger.info("Saved emoji sentiment → %s", sent_out_path)

    return counts_path, sent_out_path
