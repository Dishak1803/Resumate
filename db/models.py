"""SQLAlchemy ORM tables for ResuMate: scans, claims, answers, rewrites, company_cache."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from db.database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Scan(Base):
    __tablename__ = "scans"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    company: Mapped[str] = mapped_column(String(200), nullable=False)
    role: Mapped[str] = mapped_column(String(200), nullable=False)
    city: Mapped[str] = mapped_column(String(200), nullable=False)
    jd_text: Mapped[str] = mapped_column(Text, nullable=False)
    resume_text: Mapped[str] = mapped_column(Text, nullable=False)
    language: Mapped[str] = mapped_column(String(32), default="en", nullable=False)
    entities_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False)
    skill_coverage: Mapped[float] = mapped_column(Float, nullable=False)
    semantic_similarity: Mapped[float] = mapped_column(Float, nullable=False)
    embedding_backend: Mapped[str] = mapped_column(String(100), default="none", nullable=False)
    matched_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    missing_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    requirement_matches_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    claims: Mapped[list["Claim"]] = relationship(
        back_populates="scan", cascade="all, delete-orphan", order_by="Claim.id"
    )


class Claim(Base):
    __tablename__ = "claims"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    scan_id: Mapped[int] = mapped_column(ForeignKey("scans.id", ondelete="CASCADE"), index=True)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="pending", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    scan: Mapped[Scan] = relationship(back_populates="claims")
    answers: Mapped[list["Answer"]] = relationship(
        back_populates="claim", cascade="all, delete-orphan", order_by="Answer.id"
    )
    rewrites: Mapped[list["Rewrite"]] = relationship(
        back_populates="claim", cascade="all, delete-orphan", order_by="Rewrite.id"
    )


class Answer(Base):
    __tablename__ = "answers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    claim_id: Mapped[int] = mapped_column(ForeignKey("claims.id", ondelete="CASCADE"), index=True)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    skipped: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    specificity: Mapped[int | None] = mapped_column(Integer, nullable=True)
    ownership: Mapped[int | None] = mapped_column(Integer, nullable=True)
    result: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total: Mapped[int | None] = mapped_column(Integer, nullable=True)
    is_vague: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    claim: Mapped[Claim] = relationship(back_populates="answers")


class Rewrite(Base):
    __tablename__ = "rewrites"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    claim_id: Mapped[int] = mapped_column(ForeignKey("claims.id", ondelete="CASCADE"), index=True)
    original: Mapped[str] = mapped_column(Text, nullable=False)
    rewritten: Mapped[str | None] = mapped_column(Text, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    accepted: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    claim: Mapped[Claim] = relationship(back_populates="rewrites")


class CompanyCache(Base):
    __tablename__ = "company_cache"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    company_key: Mapped[str] = mapped_column(String(200), index=True, nullable=False)
    role_key: Mapped[str] = mapped_column(String(200), index=True, nullable=False)
    city_key: Mapped[str] = mapped_column(String(200), index=True, nullable=False)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
