"""SQLite database models and session management using SQLAlchemy."""

from datetime import datetime, timezone
from typing import Generator

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase, Session, relationship, sessionmaker

from app.config import get_settings


def utcnow() -> datetime:
    """Return current UTC timestamp."""
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Base class for SQLAlchemy ORM models."""


class Frame(Base):
    """Represents an ingested fleet camera frame and its image/telemetry metadata."""

    __tablename__ = "frames"

    id = Column(Integer, primary_key=True, index=True)
    frame_id = Column(String, unique=True, index=True, nullable=False)
    filename = Column(String, nullable=False)
    file_path = Column(String, nullable=False)
    brightness = Column(Float, nullable=False, default=0.0)
    blur_score = Column(Float, nullable=False, default=0.0)
    time_of_day = Column(String, index=True, nullable=False, default="day")
    is_blurry = Column(Boolean, nullable=False, default=False)
    speed_kmh = Column(Float, nullable=True)
    decel_ms2 = Column(Float, nullable=True)
    steering_deg = Column(Float, nullable=True)
    yaw_rate_dps = Column(Float, nullable=True)
    ped_min_dist_m = Column(Float, nullable=True)
    hard_case_score = Column(Float, nullable=False, default=0.0)
    ingested_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    labels = relationship("Label", back_populates="frame", cascade="all, delete-orphan")


class Label(Base):
    """Stores VLM auto-labels or human-corrected labels for a frame."""

    __tablename__ = "labels"

    id = Column(Integer, primary_key=True, index=True)
    frame_id = Column(
        String, ForeignKey("frames.frame_id"), unique=True, index=True, nullable=False
    )
    objects_json = Column(Text, nullable=False, default="[]")
    weather = Column(String, nullable=False, default="clear")
    ego_state = Column(String, nullable=False, default="unknown")
    hazard = Column(String, nullable=True, default="none")
    confidence = Column(Float, nullable=False, default=0.0)
    raw_response = Column(Text, nullable=True)
    is_approved = Column(Boolean, nullable=False, default=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at = Column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )

    frame = relationship("Frame", back_populates="labels")
    review_items = relationship(
        "ReviewItem", back_populates="label", cascade="all, delete-orphan"
    )


class ReviewItem(Base):
    """Represents a frame flagged by telemetry QA for human review."""

    __tablename__ = "review_items"

    id = Column(Integer, primary_key=True, index=True)
    frame_id = Column(String, ForeignKey("frames.frame_id"), index=True, nullable=False)
    label_id = Column(Integer, ForeignKey("labels.id"), nullable=False)
    flag_reasons_json = Column(Text, nullable=False, default="[]")
    status = Column(String, index=True, nullable=False, default="pending")
    reviewer_notes = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    resolved_at = Column(DateTime(timezone=True), nullable=True)

    label = relationship("Label", back_populates="review_items")


class Dataset(Base):
    """Represents a curated, deduplicated, versioned training dataset export."""

    __tablename__ = "datasets"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, unique=True, index=True, nullable=False)
    version = Column(Integer, nullable=False, default=1)
    description = Column(Text, nullable=False, default="")
    frame_ids_json = Column(Text, nullable=False, default="[]")
    frame_count = Column(Integer, nullable=False, default=0)
    duplicates_removed = Column(Integer, nullable=False, default=0)
    export_path = Column(String, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)


class RobustnessResult(Base):
    """Stores YOLO detection retention metrics for synthetic augmentations."""

    __tablename__ = "robustness_results"

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(String, index=True, nullable=False)
    dataset_name = Column(String, index=True, nullable=False)
    frame_id = Column(String, index=True, nullable=False)
    variation = Column(String, index=True, nullable=False)
    orig_counts_json = Column(Text, nullable=False, default="{}")
    var_counts_json = Column(Text, nullable=False, default="{}")
    orig_total = Column(Integer, nullable=False, default=0)
    var_total = Column(Integer, nullable=False, default=0)
    retention = Column(Float, nullable=False, default=1.0)
    is_weak_spot = Column(Boolean, nullable=False, default=False)
    variant_image_path = Column(String, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)


_settings = get_settings()
_sqlite_url = f"sqlite:///{_settings.db_path.as_posix()}"

engine = create_engine(
    _sqlite_url,
    connect_args={"check_same_thread": False},
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db() -> None:
    """Create all database tables if they do not exist."""
    Base.metadata.create_all(bind=engine)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
