"""TF-IDF keyword extraction and rule-based theme tagging.

Produces two artefacts:
- ``keywords_by_bank.csv``: top TF-IDF terms per bank.
- ``reviews_themes.csv``: every review tagged with matching themes.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.cea.config import (
    DATA_PROCESSED_DIR,
    THEME_RULES,
    TFIDF_MIN_DF,
    TFIDF_NGRAM_RANGE,
    TFIDF_TOP_N,
)

logger = logging.getLogger(__name__)


def top_tfidf_keywords(
    corpus: list[str],
    *,
    top_n: int = TFIDF_TOP_N,
    min_df: int = TFIDF_MIN_DF,
    ngram_range: tuple[int, int] = TFIDF_NGRAM_RANGE,
) -> list[tuple[str, float]]:
    """Extract the highest-scoring TF-IDF terms from *corpus*.

    Returns a list of ``(term, avg_score)`` pairs sorted descending.
    """
    vec = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=ngram_range,
        min_df=min_df,
    )
    X = vec.fit_transform(corpus)
    avg = X.mean(axis=0).A1
    terms = vec.get_feature_names_out()
    ranked = sorted(zip(terms, avg), key=lambda t: t[1], reverse=True)
    return ranked[:top_n]


def assign_themes(text: str) -> list[str]:
    """Return matching theme labels for a single review."""
    lower = text.lower()
    matched: list[str] = []
    for theme, patterns in THEME_RULES.items():
        for pat in patterns:
            if re.search(pat, lower):
                matched.append(theme)
                break
    return matched or ["Other"]


def run_themes(
    clean_path: Path | None = None,
    out_dir: Path = DATA_PROCESSED_DIR,
) -> tuple[Path, Path]:
    """Compute keywords and themes, write CSVs.

    Returns ``(keywords_path, themes_path)``.
    """
    clean_path = clean_path or (out_dir / "reviews_clean.csv")
    if not clean_path.exists():
        raise FileNotFoundError(clean_path)

    df = pd.read_csv(clean_path)
    banks = sorted(df["bank"].dropna().unique())

    # Keywords per bank
    kw_rows: list[dict] = []
    for bank in banks:
        sub = df[df["bank"] == bank]
        if sub.empty:
            continue
        corpus = sub["review"].fillna("").astype(str).tolist()
        for rank, (term, score) in enumerate(
            top_tfidf_keywords(corpus), start=1
        ):
            kw_rows.append(
                {"bank": bank, "rank": rank, "term": term, "score": float(score)}
            )
    kw_df = pd.DataFrame(kw_rows)
    kw_path = out_dir / "keywords_by_bank.csv"
    kw_df.to_csv(kw_path, index=False)

    # Theme tagging
    df["themes"] = (
        df["review"]
        .fillna("")
        .astype(str)
        .apply(lambda t: ", ".join(assign_themes(t)))
    )
    themes_path = out_dir / "reviews_themes.csv"
    df.to_csv(themes_path, index=False)

    logger.info("Saved keywords → %s  |  themes → %s", kw_path, themes_path)
    return kw_path, themes_path
