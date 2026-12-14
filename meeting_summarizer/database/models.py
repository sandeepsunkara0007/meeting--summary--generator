"""SQLAlchemy ORM models for relational persistence.

Meetings are stored relationally (one row per meeting) with child tables for
topics, decisions and action items. ChromaDB stores transcript chunk vectors
separately; the meeting ``id`` links the two layers so every vector can be
traced back to its source meeting.
"""
from __future__ import annotations

import datetime as dt

from sqlalchemy import Boolean, Date, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utcnow() -> dt.datetime:
    # Naive UTC: SQLite has no native timezone type, so we standardise on naive
    # UTC datetimes to avoid aware/naive mismatches when round-tripping.
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)


class Base(DeclarativeBase):
    pass


class MeetingRecord(Base):
    __tablename__ = "meetings"

    id: Mapped[str] = mapped_column(String(12), primary_key=True)
    title: Mapped[str] = mapped_column(String(255), default="Untitled meeting")
    date: Mapped[dt.date | None] = mapped_column(Date, nullable=True)
    transcript: Mapped[str] = mapped_column(Text)
    summary_markdown: Mapped[str | None] = mapped_column(Text, nullable=True)
    participants: Mapped[str] = mapped_column(Text, default="")  # newline-joined names
    use_history: Mapped[bool] = mapped_column(Boolean, default=True)
    model: Mapped[str | None] = mapped_column(String(100), nullable=True)
    warnings: Mapped[str] = mapped_column(Text, default="[]")  # JSON list of strings
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow,
                                                    onupdate=_utcnow)

    topics: Mapped[list["TopicRecord"]] = relationship(back_populates="meeting",
                                                       cascade="all, delete-orphan",
                                                       order_by="TopicRecord.id")
    decisions: Mapped[list["DecisionRecord"]] = relationship(back_populates="meeting",
                                                             cascade="all, delete-orphan",
                                                             order_by="DecisionRecord.id")
    action_items: Mapped[list["ActionItemRecord"]] = relationship(back_populates="meeting",
                                                                  cascade="all, delete-orphan",
                                                                  order_by="ActionItemRecord.id")


class TopicRecord(Base):
    __tablename__ = "topics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    meeting_id: Mapped[str] = mapped_column(ForeignKey("meetings.id"), index=True)
    title: Mapped[str] = mapped_column(String(255))
    summary: Mapped[str] = mapped_column(Text)
    evidence: Mapped[str] = mapped_column(Text)
    grounded: Mapped[bool] = mapped_column(Boolean, default=True)
    origin: Mapped[str] = mapped_column(String(10), default="ai")

    meeting: Mapped["MeetingRecord"] = relationship(back_populates="topics")


class DecisionRecord(Base):
    __tablename__ = "decisions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    meeting_id: Mapped[str] = mapped_column(ForeignKey("meetings.id"), index=True)
    decision: Mapped[str] = mapped_column(Text)
    rationale: Mapped[str | None] = mapped_column(Text, nullable=True)
    evidence: Mapped[str] = mapped_column(Text)
    grounded: Mapped[bool] = mapped_column(Boolean, default=True)
    origin: Mapped[str] = mapped_column(String(10), default="ai")

    meeting: Mapped["MeetingRecord"] = relationship(back_populates="decisions")


class ActionItemRecord(Base):
    __tablename__ = "action_items"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    meeting_id: Mapped[str] = mapped_column(ForeignKey("meetings.id"), index=True)
    task: Mapped[str] = mapped_column(Text)
    owner: Mapped[str | None] = mapped_column(String(120), nullable=True)
    due_date: Mapped[str | None] = mapped_column(String(120), nullable=True)
    due_date_iso: Mapped[str | None] = mapped_column(String(10), nullable=True)
    evidence: Mapped[str] = mapped_column(Text)
    grounded: Mapped[bool] = mapped_column(Boolean, default=True)
    origin: Mapped[str] = mapped_column(String(10), default="ai")
    status: Mapped[str] = mapped_column(String(20), default="pending")
    original_meeting_id: Mapped[str | None] = mapped_column(String(12), nullable=True)
    is_carried: Mapped[bool] = mapped_column(Boolean, default=False)
    last_updated: Mapped[dt.datetime | None] = mapped_column(DateTime, nullable=True)

    meeting: Mapped["MeetingRecord"] = relationship(back_populates="action_items")


class SummaryVersion(Base):
    __tablename__ = "summary_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    meeting_id: Mapped[str] = mapped_column(ForeignKey("meetings.id", ondelete="CASCADE"), index=True)
    version: Mapped[int] = mapped_column(Integer)
    kind: Mapped[str] = mapped_column(String(20))  # original | edited | regenerated
    section: Mapped[str | None] = mapped_column(String(20), nullable=True)
    model: Mapped[str | None] = mapped_column(String(100), nullable=True)
    prompt_version: Mapped[str | None] = mapped_column(String(20), nullable=True)
    changes: Mapped[str] = mapped_column(Text, default="[]")  # JSON list of change descriptions
    snapshot: Mapped[str] = mapped_column(Text)  # JSON of the meeting sections
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=_utcnow)
