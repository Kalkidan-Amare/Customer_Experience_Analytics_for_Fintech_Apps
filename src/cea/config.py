"""Centralised configuration using dataclasses and named constants.

All magic numbers, file paths, and tunable parameters live here so that
every module pulls from a single source of truth.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

# ── Directory layout ────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"

# ── Scraping defaults ──────────────────────────────────────────────────────
DEFAULT_REVIEWS_PER_BANK: int = 500
SCRAPE_BATCH_SIZE: int = 200
DEFAULT_LANGUAGE: str = "en"
DEFAULT_COUNTRY: str = "us"

# ── Sentiment thresholds (VADER compound) ──────────────────────────────────
POSITIVE_THRESHOLD: float = 0.05
NEGATIVE_THRESHOLD: float = -0.05

# ── TF-IDF settings ───────────────────────────────────────────────────────
TFIDF_TOP_N: int = 30
TFIDF_MIN_DF: int = 3
TFIDF_NGRAM_RANGE: tuple[int, int] = (1, 2)


@dataclass(frozen=True)
class BankApp:
    """Immutable descriptor for a bank's Play Store app."""

    bank_name: str
    app_id: str


# Official Play Store package IDs (verified)
BANK_APPS: tuple[BankApp, ...] = (
    BankApp("Commercial Bank of Ethiopia", "com.combanketh.mobilebanking"),
    BankApp("Bank of Abyssinia", "com.infonow.bofa"),
    BankApp("Dashen Bank", "com.dashen.dashensuperapp"),
)

# ── Theme definitions ─────────────────────────────────────────────────────
THEME_RULES: Dict[str, List[str]] = {
    "Transaction Performance": [
        r"\bslow\b", r"loading", r"lag", r"delay",
        r"timeout", r"transfer[s]?", r"processing",
    ],
    "Reliability & Access": [
        r"crash", r"error", r"bug", r"fail",
        r"freeze", r"login", r"verify", r"otp", r"session",
    ],
    "UX & Navigation": [
        r"ui", r"ux", r"interface", r"design",
        r"navigation", r"confus", r"hard to", r"layout",
    ],
    "Features & Requests": [
        r"feature", r"fingerprint|biometric|face id",
        r"notification", r"statement", r"beneficiar", r"template",
    ],
    "Support & Service": [
        r"support", r"help", r"response",
        r"call", r"email", r"contact",
    ],
}


@dataclass(frozen=True)
class DatabaseConfig:
    """PostgreSQL connection parameters (from env or sensible defaults)."""

    host: str = field(default_factory=lambda: os.getenv("PGHOST", "localhost"))
    port: int = field(default_factory=lambda: int(os.getenv("PGPORT", "5432")))
    user: str = field(default_factory=lambda: os.getenv("PGUSER", "postgres"))
    password: str = field(default_factory=lambda: os.getenv("PGPASSWORD", "postgres"))
    database: str = field(default_factory=lambda: os.getenv("PGDATABASE", "bank_reviews"))

    @property
    def url(self) -> str:
        """SQLAlchemy-compatible connection string."""
        return (
            f"postgresql+psycopg2://{self.user}:{self.password}"
            f"@{self.host}:{self.port}/{self.database}"
        )
