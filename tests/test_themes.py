"""Unit tests for src.cea.analysis.themes."""


from src.cea.analysis.themes import assign_themes, top_tfidf_keywords


class TestAssignThemes:
    """Rule-based theme tagging."""

    def test_transaction_theme(self) -> None:
        themes = assign_themes("The app is very slow and keeps loading forever")
        assert "Transaction Performance" in themes

    def test_reliability_theme(self) -> None:
        themes = assign_themes("The app crashes every time I try to login")
        assert "Reliability & Access" in themes

    def test_ux_theme(self) -> None:
        themes = assign_themes("The UI design is very confusing")
        assert "UX & Navigation" in themes

    def test_features_theme(self) -> None:
        themes = assign_themes("Please add fingerprint notification feature")
        assert "Features & Requests" in themes

    def test_support_theme(self) -> None:
        themes = assign_themes("I called support but no response")
        assert "Support & Service" in themes

    def test_no_match_returns_other(self) -> None:
        themes = assign_themes("Hello world")
        assert themes == ["Other"]

    def test_multiple_themes(self) -> None:
        themes = assign_themes("App crashes and the interface design is bad")
        assert len(themes) >= 2


class TestTopTfidfKeywords:
    """TF-IDF keyword extraction."""

    def test_returns_list_of_tuples(self) -> None:
        corpus = ["good app", "bad app", "nice app"] * 5
        result = top_tfidf_keywords(corpus, min_df=1)
        assert isinstance(result, list)
        assert all(isinstance(t, tuple) and len(t) == 2 for t in result)

    def test_respects_top_n(self) -> None:
        corpus = ["good app banking", "bad app slow", "nice app fast"] * 5
        result = top_tfidf_keywords(corpus, top_n=2, min_df=1)
        assert len(result) <= 2

    def test_scores_are_positive(self) -> None:
        corpus = ["mobile banking transfer", "bank transfer slow"] * 5
        result = top_tfidf_keywords(corpus, min_df=1)
        assert all(score >= 0 for _, score in result)
