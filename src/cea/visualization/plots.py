"""Static plot generation (headless Agg backend).

Generates publication-quality PNGs saved under ``outputs/figures/``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless — must precede pyplot import

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from wordcloud import WordCloud  # noqa: E402

from src.cea.config import DATA_PROCESSED_DIR, FIGURES_DIR  # noqa: E402

logger = logging.getLogger(__name__)
sns.set_theme(style="whitegrid")


def _ensure_dir() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def plot_rating_distribution(df: pd.DataFrame) -> Path:
    """Grouped bar chart of ratings per bank."""
    _ensure_dir()
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.countplot(data=df, x="rating", hue="bank", ax=ax)
    ax.set_title("Rating Distribution by Bank", fontsize=14)
    ax.set_xlabel("Star Rating")
    ax.set_ylabel("Number of Reviews")
    fig.tight_layout()
    path = FIGURES_DIR / "rating_distribution_by_bank.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_sentiment_bars(df: pd.DataFrame) -> Path:
    """Sentiment-label counts per bank."""
    _ensure_dir()
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.countplot(data=df, x="sentiment_label", hue="bank", ax=ax,
                  order=["positive", "neutral", "negative"])
    ax.set_title("Sentiment Distribution by Bank (VADER)", fontsize=14)
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Count")
    fig.tight_layout()
    path = FIGURES_DIR / "sentiment_labels_by_bank.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_top_keywords(kw_df: pd.DataFrame, *, topn: int = 15) -> list[Path]:
    """Horizontal bar chart of top TF-IDF keywords per bank."""
    _ensure_dir()
    paths: list[Path] = []
    for bank, sub in kw_df.groupby("bank"):
        top = sub.sort_values("score", ascending=False).head(topn)
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.barplot(data=top, y="term", x="score", color="#4C72B0", ax=ax)
        ax.set_title(f"Top Keywords — {bank}", fontsize=14)
        ax.set_xlabel("Mean TF-IDF Score")
        ax.set_ylabel("")
        fig.tight_layout()
        slug = str(bank).replace(" ", "_").lower()
        path = FIGURES_DIR / f"top_keywords_{slug}.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        paths.append(path)
    return paths


def plot_wordclouds(df: pd.DataFrame) -> list[Path]:
    """Word cloud per bank."""
    _ensure_dir()
    paths: list[Path] = []
    for bank, sub in df.groupby("bank"):
        text = " ".join(sub["review"].dropna().astype(str))
        if not text.strip():
            continue
        wc = WordCloud(width=800, height=400, background_color="white").generate(text)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        ax.set_title(f"Word Cloud — {bank}", fontsize=14)
        fig.tight_layout()
        slug = str(bank).replace(" ", "_").lower()
        path = FIGURES_DIR / f"wordcloud_{slug}.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        paths.append(path)
    return paths


def plot_sentiment_by_rating(df: pd.DataFrame) -> Path:
    """Box-plot of VADER compound by star rating."""
    _ensure_dir()
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=df, x="rating", y="sentiment_score", hue="bank", ax=ax)
    ax.set_title("Sentiment Score vs. Rating", fontsize=14)
    ax.set_xlabel("Star Rating")
    ax.set_ylabel("VADER Compound Score")
    fig.tight_layout()
    path = FIGURES_DIR / "sentiment_by_rating.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_theme_distribution(df: pd.DataFrame) -> Path:
    """Stacked bar of theme prevalence per bank."""
    _ensure_dir()
    if "themes" not in df.columns:
        raise ValueError("DataFrame must contain a 'themes' column")

    # Explode multi-label themes
    exploded = df.assign(theme=df["themes"].str.split(", ")).explode("theme")
    ct = exploded.groupby(["bank", "theme"]).size().reset_index(name="count")

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=ct, y="theme", x="count", hue="bank", ax=ax)
    ax.set_title("Theme Prevalence by Bank", fontsize=14)
    ax.set_xlabel("# Reviews Mentioning Theme")
    ax.set_ylabel("")
    fig.tight_layout()
    path = FIGURES_DIR / "theme_distribution_by_bank.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def generate_all_plots() -> list[Path]:
    """Convenience runner: generates every plot from processed CSVs.

    Returns list of saved figure paths.
    """
    saved: list[Path] = []
    clean_path = DATA_PROCESSED_DIR / "reviews_clean.csv"
    sent_path = DATA_PROCESSED_DIR / "reviews_sentiment.csv"
    kw_path = DATA_PROCESSED_DIR / "keywords_by_bank.csv"
    themes_path = DATA_PROCESSED_DIR / "reviews_themes.csv"

    if clean_path.exists():
        df_clean = pd.read_csv(clean_path)
        saved.append(plot_rating_distribution(df_clean))
        saved.extend(plot_wordclouds(df_clean))

    if sent_path.exists():
        df_sent = pd.read_csv(sent_path)
        saved.append(plot_sentiment_bars(df_sent))
        saved.append(plot_sentiment_by_rating(df_sent))

    if kw_path.exists():
        kw = pd.read_csv(kw_path)
        saved.extend(plot_top_keywords(kw))

    if themes_path.exists():
        themes = pd.read_csv(themes_path)
        saved.append(plot_theme_distribution(themes))

    logger.info("Generated %d figures → %s", len(saved), FIGURES_DIR)
    return saved
