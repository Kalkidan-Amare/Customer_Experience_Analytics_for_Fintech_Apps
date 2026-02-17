"""ORM models for the bank_reviews database."""

from __future__ import annotations

from sqlalchemy import (
    Column,
    Date,
    Float,
    ForeignKey,
    Integer,
    String,
)
from sqlalchemy.orm import DeclarativeBase, relationship


class Base(DeclarativeBase):
    """Shared declarative base."""


class Bank(Base):
    """A banking institution whose app reviews we track."""

    __tablename__ = "banks"

    bank_id: int = Column(Integer, primary_key=True, autoincrement=True)  # type: ignore[assignment]
    bank_name: str = Column(String(255), nullable=False, unique=True)  # type: ignore[assignment]
    app_name: str | None = Column(String(255), nullable=True)  # type: ignore[assignment]

    reviews = relationship("Review", back_populates="bank", cascade="all, delete-orphan")

    def __repr__(self) -> str:
        return f"<Bank(bank_id={self.bank_id}, bank_name={self.bank_name!r})>"


class Review(Base):
    """A single user review scraped from the Play Store."""

    __tablename__ = "reviews"

    review_id: int = Column(Integer, primary_key=True, autoincrement=True)  # type: ignore[assignment]
    bank_id: int = Column(Integer, ForeignKey("banks.bank_id"), nullable=False)  # type: ignore[assignment]
    review_text: str = Column(String, nullable=False)  # type: ignore[assignment]
    rating: int | None = Column(Integer, nullable=True)  # type: ignore[assignment]
    review_date = Column(Date, nullable=True)
    sentiment_label: str | None = Column(String(32), nullable=True)  # type: ignore[assignment]
    sentiment_score: float | None = Column(Float, nullable=True)  # type: ignore[assignment]
    theme: str | None = Column(String(255), nullable=True)  # type: ignore[assignment]
    source: str | None = Column(String(64), nullable=True)  # type: ignore[assignment]

    bank = relationship("Bank", back_populates="reviews")

    def __repr__(self) -> str:
        return f"<Review(review_id={self.review_id}, rating={self.rating})>"
