"""Unit tests for src.cea.analysis.sentiment."""

import pandas as pd

from src.cea.analysis.sentiment import compute_sentiment, label_from_compound


class TestLabelFromCompound:
    """Labelling thresholds align with config constants."""

    def test_positive(self) -> None:
        assert label_from_compound(0.5) == "positive"

    def test_negative(self) -> None:
        assert label_from_compound(-0.5) == "negative"

    def test_neutral(self) -> None:
        assert label_from_compound(0.0) == "neutral"

    def test_boundary_positive(self) -> None:
        assert label_from_compound(0.05) == "positive"

    def test_boundary_negative(self) -> None:
        assert label_from_compound(-0.05) == "negative"

    def test_just_inside_neutral(self) -> None:
        assert label_from_compound(0.04) == "neutral"


class TestComputeSentiment:
    """End-to-end scoring on a DataFrame."""

    def test_adds_columns(self) -> None:
        df = pd.DataFrame({"review": ["I love this app", "Terrible crashes"]})
        out = compute_sentiment(df)
        assert "sentiment_score" in out.columns
        assert "sentiment_label" in out.columns

    def test_scores_are_floats(self) -> None:
        df = pd.DataFrame({"review": ["Good banking experience"]})
        out = compute_sentiment(df)
        assert out["sentiment_score"].dtype == float

    def test_known_positive_review(self) -> None:
        df = pd.DataFrame({"review": ["Absolutely wonderful, best banking app!"]})
        out = compute_sentiment(df)
        assert out["sentiment_label"].iloc[0] == "positive"

    def test_known_negative_review(self) -> None:
        df = pd.DataFrame({"review": ["Worst app, keeps crashing and losing money"]})
        out = compute_sentiment(df)
        assert out["sentiment_label"].iloc[0] == "negative"

    def test_preserves_original_columns(self) -> None:
        df = pd.DataFrame({"review": ["ok"], "bank": ["CBE"], "rating": [3]})
        out = compute_sentiment(df)
        assert list(df.columns) == ["review", "bank", "rating"]
        assert "bank" in out.columns and "rating" in out.columns
