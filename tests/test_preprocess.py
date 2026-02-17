"""Unit tests for src.cea.data.preprocess."""

import pandas as pd
import pytest

from src.cea.data.preprocess import clean_reviews


# ── Helpers ──────────────────────────────────────────────────────────────────

def _sample_df() -> pd.DataFrame:
    """Return a small DataFrame that exercises every cleaning branch."""
    return pd.DataFrame(
        [
            {"review": "Great app", "rating": 5, "date": "2025-11-28", "bank": "CBE", "source": "Google Play"},
            {"review": "Great app", "rating": 5, "date": "2025-11-28", "bank": "CBE", "source": "Google Play"},  # dup
            {"review": "", "rating": 4, "date": "2025-11-29", "bank": "BOA", "source": "Google Play"},  # empty
            {"review": None, "rating": 3, "date": "2025-11-30", "bank": "BOA", "source": "Google Play"},  # None
            {"review": "slow loading", "rating": 2, "date": "2025-11-29", "bank": "Dashen", "source": "Google Play"},
            {"review": "fine", "rating": "bad", "date": "not-a-date", "bank": None, "source": None},
        ]
    )


# ── Tests ────────────────────────────────────────────────────────────────────

class TestCleanReviews:
    """Group of tests for the clean_reviews function."""

    def test_removes_duplicates(self) -> None:
        out = clean_reviews(_sample_df())
        dupes = out[out["review"] == "Great app"]
        assert len(dupes) == 1

    def test_drops_empty_reviews(self) -> None:
        out = clean_reviews(_sample_df())
        assert all(len(r) > 0 for r in out["review"])

    def test_drops_none_reviews(self) -> None:
        out = clean_reviews(_sample_df())
        assert out["review"].isna().sum() == 0

    def test_coerces_invalid_rating(self) -> None:
        out = clean_reviews(_sample_df())
        fine_row = out[out["review"] == "fine"]
        assert fine_row["rating"].isna().all()

    def test_normalises_valid_dates(self) -> None:
        out = clean_reviews(_sample_df())
        valid_dates = out[out["review"] == "Great app"]["date"]
        assert str(valid_dates.iloc[0]) == "2025-11-28"

    def test_fills_missing_bank(self) -> None:
        out = clean_reviews(_sample_df())
        assert "Unknown" in out["bank"].values

    def test_fills_missing_source(self) -> None:
        out = clean_reviews(_sample_df())
        assert all(out["source"] == "Google Play")

    def test_raises_if_columns_missing(self) -> None:
        bad_df = pd.DataFrame({"review": ["hi"], "rating": [5]})
        with pytest.raises(ValueError, match="Missing required columns"):
            clean_reviews(bad_df)
