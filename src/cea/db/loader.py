"""Database loader — creates schema and bulk-inserts reviews.

Usage::

    from src.cea.db.loader import load_reviews_to_db
    load_reviews_to_db()
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from src.cea.config import DATA_PROCESSED_DIR, DatabaseConfig
from src.cea.db.models import Bank, Base, Review

logger = logging.getLogger(__name__)


def _get_or_create_bank(session: Session, name: str) -> Bank:
    bank = session.query(Bank).filter_by(bank_name=name).first()
    if bank is None:
        bank = Bank(bank_name=name)
        session.add(bank)
        session.flush()
    return bank


def load_reviews_to_db(
    db_cfg: DatabaseConfig | None = None,
    data_dir: Path = DATA_PROCESSED_DIR,
) -> int:
    """Create tables (if needed) and insert cleaned reviews.

    Returns the number of rows inserted.
    """
    db_cfg = db_cfg or DatabaseConfig()
    engine = create_engine(db_cfg.url, echo=False, future=True)
    Base.metadata.create_all(engine)

    clean_path = data_dir / "reviews_clean.csv"
    sent_path = data_dir / "reviews_sentiment.csv"

    if not clean_path.exists():
        raise FileNotFoundError(clean_path)

    df = pd.read_csv(clean_path)

    # Merge sentiment if available
    if sent_path.exists():
        sent = pd.read_csv(sent_path)
        df = df.merge(
            sent[["review", "sentiment_label", "sentiment_score"]],
            on="review",
            how="left",
        )
    else:
        df["sentiment_label"] = None
        df["sentiment_score"] = None

    # Merge themes if available
    themes_path = data_dir / "reviews_themes.csv"
    if themes_path.exists():
        themes = pd.read_csv(themes_path)
        if "themes" in themes.columns:
            df = df.merge(themes[["review", "themes"]], on="review", how="left")
            df.rename(columns={"themes": "theme"}, inplace=True)

    inserted = 0
    with Session(engine) as session:
        for _, row in df.iterrows():
            bank = _get_or_create_bank(session, row.get("bank", "Unknown"))
            review = Review(
                bank_id=bank.bank_id,
                review_text=str(row.get("review", ""))[:10_000],
                rating=int(row["rating"]) if pd.notna(row.get("rating")) else None,
                review_date=(
                    pd.to_datetime(row.get("date"), errors="coerce").date()
                    if pd.notna(row.get("date"))
                    else None
                ),
                sentiment_label=row.get("sentiment_label"),
                sentiment_score=(
                    float(row["sentiment_score"])
                    if pd.notna(row.get("sentiment_score"))
                    else None
                ),
                theme=row.get("theme"),
                source=row.get("source"),
            )
            session.add(review)
            inserted += 1
        session.commit()

        # Quick verification
        for r in session.execute(
            text(
                "SELECT b.bank_name, COUNT(*) AS n, "
                "ROUND(AVG(r.rating)::numeric, 2) AS avg "
                "FROM reviews r JOIN banks b ON r.bank_id = b.bank_id "
                "GROUP BY b.bank_name ORDER BY n DESC"
            )
        ):
            logger.info("  %s — %d reviews, avg %.2f★", r.bank_name, r.n, r.avg)

    logger.info("Inserted %d reviews into %s", inserted, db_cfg.database)
    return inserted
