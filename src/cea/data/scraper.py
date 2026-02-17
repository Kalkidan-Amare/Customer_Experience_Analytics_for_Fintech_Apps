"""Google Play Store review scraper.

Fetches reviews using ``google-play-scraper`` and persists them as
per-bank CSV files under ``data/raw/``.
"""

from __future__ import annotations

import csv
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from google_play_scraper import Sort, reviews

from src.cea.config import (
    BANK_APPS,
    DATA_RAW_DIR,
    DEFAULT_COUNTRY,
    DEFAULT_LANGUAGE,
    DEFAULT_REVIEWS_PER_BANK,
    SCRAPE_BATCH_SIZE,
)

logger = logging.getLogger(__name__)

# CSV columns written by the scraper
CSV_FIELDS: tuple[str, ...] = ("review", "rating", "date", "bank", "source")


def fetch_reviews(
    app_id: str,
    *,
    lang: str = DEFAULT_LANGUAGE,
    country: str = DEFAULT_COUNTRY,
    count: int = DEFAULT_REVIEWS_PER_BANK,
) -> list[dict[str, Any]]:
    """Fetch up to *count* newest reviews for a Play Store app.

    Parameters
    ----------
    app_id:
        Google Play package name (e.g. ``com.combanketh.mobilebanking``).
    lang:
        ISO-639 language code.
    country:
        ISO-3166 country code.
    count:
        Maximum number of reviews to return.

    Returns
    -------
    list[dict]
        Raw review dicts as returned by ``google-play-scraper``.
    """
    all_reviews: list[dict[str, Any]] = []
    token: str | None = None

    while len(all_reviews) < count:
        batch_size = min(SCRAPE_BATCH_SIZE, count - len(all_reviews))
        batch, token = reviews(
            app_id,
            lang=lang,
            country=country,
            sort=Sort.NEWEST,
            count=batch_size,
            continuation_token=token,
        )
        all_reviews.extend(batch)
        if not token:
            break

    logger.info("Fetched %d reviews for %s", len(all_reviews), app_id)
    return all_reviews[:count]


def save_reviews_csv(
    raw_reviews: list[dict[str, Any]],
    bank_name: str,
    output_path: Path,
) -> int:
    """Write scraped reviews to a CSV file.

    Returns the number of rows written.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for r in raw_reviews:
            dt = r.get("at")
            writer.writerow(
                {
                    "review": str(r.get("content", "")).strip(),
                    "rating": r.get("score"),
                    "date": dt.strftime("%Y-%m-%d") if isinstance(dt, datetime) else "",
                    "bank": bank_name,
                    "source": "Google Play",
                }
            )
    return len(raw_reviews)


def scrape_all(
    *,
    per_bank: int = DEFAULT_REVIEWS_PER_BANK,
    lang: str = DEFAULT_LANGUAGE,
    country: str = DEFAULT_COUNTRY,
) -> dict[str, Path]:
    """Scrape reviews for every bank in ``BANK_APPS``.

    Returns a mapping ``{bank_name: csv_path}``.
    """
    results: dict[str, Path] = {}
    for app in BANK_APPS:
        logger.info("Scraping %s (%s) …", app.bank_name, app.app_id)
        raw = fetch_reviews(app.app_id, lang=lang, country=country, count=per_bank)
        slug = app.bank_name.replace(" ", "_").lower()
        out = DATA_RAW_DIR / f"{slug}_reviews.csv"
        n = save_reviews_csv(raw, app.bank_name, out)
        results[app.bank_name] = out
        logger.info("Wrote %d reviews → %s", n, out)
    return results
