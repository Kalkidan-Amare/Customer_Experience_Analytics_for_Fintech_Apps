"""Streamlit interactive dashboard for Customer Experience Analytics.

Run with:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Ensure src is importable when running from dashboard/
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cea.config import DATA_PROCESSED_DIR, FIGURES_DIR  # noqa: E402

st.set_page_config(
    page_title="Bank App Review Analytics",
    page_icon="🏦",
    layout="wide",
)

# ── Helpers ──────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner="Loading data …")
def load_data() -> dict[str, pd.DataFrame]:
    """Load all processed datasets; return name→DataFrame map."""
    data: dict[str, pd.DataFrame] = {}
    for name, fname in {
        "clean": "reviews_clean.csv",
        "sentiment": "reviews_sentiment.csv",
        "keywords": "keywords_by_bank.csv",
        "themes": "reviews_themes.csv",
        "emoji_counts": "emoji_counts.csv",
        "emoji_sentiment": "emoji_sentiment.csv",
    }.items():
        path = DATA_PROCESSED_DIR / fname
        if path.exists():
            data[name] = pd.read_csv(path)
    # Fallback: use old sentiment file name
    if "sentiment" not in data:
        alt = DATA_PROCESSED_DIR / "reviews_sentiment_partial.csv"
        if alt.exists():
            data["sentiment"] = pd.read_csv(alt)
    return data


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    st.title("🏦 Customer Experience Analytics for Fintech Apps")
    st.markdown(
        "Interactive exploration of Google Play reviews for **CBE**, **BOA**, and **Dashen Bank**."
    )

    data = load_data()
    if not data:
        st.error("No processed data found. Run the pipeline first.")
        return

    # Sidebar filters
    banks = ["All"]
    if "clean" in data:
        banks += sorted(data["clean"]["bank"].dropna().unique().tolist())
    selected_bank = st.sidebar.selectbox("Bank", banks)

    def _filter(df: pd.DataFrame) -> pd.DataFrame:
        if selected_bank != "All" and "bank" in df.columns:
            return df[df["bank"] == selected_bank]
        return df

    # ── KPI row ──────────────────────────────────────────────────────────────
    if "sentiment" in data:
        sent = _filter(data["sentiment"])
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Reviews", f"{len(sent):,}")
        col2.metric("Avg Rating", f"{sent['rating'].mean():.2f} ★")
        pos_pct = (sent["sentiment_label"] == "positive").mean() * 100
        col3.metric("Positive %", f"{pos_pct:.1f}%")
        neg_pct = (sent["sentiment_label"] == "negative").mean() * 100
        col4.metric("Negative %", f"{neg_pct:.1f}%")

    # ── Tabs ─────────────────────────────────────────────────────────────────
    tabs = st.tabs(["📊 Ratings & Sentiment", "🔑 Keywords & Themes", "😀 Emoji", "📋 Raw Data"])

    # Tab 1 — Ratings & Sentiment
    with tabs[0]:
        if "sentiment" in data:
            sent = _filter(data["sentiment"])
            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Rating Distribution")
                st.bar_chart(sent.groupby("rating").size())
            with c2:
                st.subheader("Sentiment Labels")
                st.bar_chart(
                    sent.groupby("sentiment_label").size().reindex(
                        ["positive", "neutral", "negative"]
                    )
                )
            st.subheader("Sentiment Score vs Rating")
            st.scatter_chart(sent, x="rating", y="sentiment_score", color="bank")

        # Show saved figures
        fig_path = FIGURES_DIR / "rating_distribution_by_bank.png"
        if fig_path.exists():
            st.image(str(fig_path), caption="Rating Distribution by Bank")
        fig_path2 = FIGURES_DIR / "sentiment_labels_by_bank.png"
        if fig_path2.exists():
            st.image(str(fig_path2), caption="Sentiment Labels by Bank")

    # Tab 2 — Keywords & Themes
    with tabs[1]:
        if "keywords" in data:
            kw = _filter(data["keywords"])
            st.subheader("Top TF-IDF Keywords")
            top_n = st.slider("Show top N", 5, 30, 15)
            for bank, sub in kw.groupby("bank"):
                if selected_bank != "All" and bank != selected_bank:
                    continue
                st.markdown(f"**{bank}**")
                top = sub.sort_values("score", ascending=False).head(top_n)
                st.bar_chart(top.set_index("term")["score"])
        if "themes" in data:
            themes = _filter(data["themes"])
            st.subheader("Theme Distribution")
            exploded = themes.assign(
                theme=themes["themes"].str.split(", ")
            ).explode("theme")
            st.bar_chart(exploded.groupby("theme").size().sort_values(ascending=False))

        # Show saved figures
        for fig in sorted(FIGURES_DIR.glob("top_keywords_*.png")):
            st.image(str(fig), caption=fig.stem.replace("_", " ").title())
        for fig in sorted(FIGURES_DIR.glob("wordcloud_*.png")):
            st.image(str(fig), caption=fig.stem.replace("_", " ").title())

    # Tab 3 — Emoji
    with tabs[2]:
        if "emoji_counts" in data:
            ec = _filter(data["emoji_counts"])
            st.subheader("Top Emojis")
            for bank, sub in ec.groupby("bank"):
                if selected_bank != "All" and bank != selected_bank:
                    continue
                st.markdown(f"**{bank}**")
                top = sub.sort_values("count", ascending=False).head(10)
                st.dataframe(top[["emoji", "count"]], hide_index=True)
        if "emoji_sentiment" in data:
            es = _filter(data["emoji_sentiment"])
            st.subheader("Emoji Sentiment")
            st.dataframe(es.head(20), hide_index=True)

    # Tab 4 — Raw Data
    with tabs[3]:
        if "clean" in data:
            raw = _filter(data["clean"])
            st.subheader(f"Reviews ({len(raw):,} rows)")
            st.dataframe(raw.head(200), hide_index=True)


if __name__ == "__main__":
    main()
