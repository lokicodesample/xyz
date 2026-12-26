"""Relational ORM models for prediction auditing, feedback, and model registry."""

from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.orm import relationship

from app.database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class ModelRegistry(Base):
    """Tracks trained model versions deployed into production."""

    __tablename__ = "model_registry"

    id = Column(Integer, primary_key=True, index=True)
    model_name = Column(String(100), nullable=False, index=True)
    version = Column(String(50), nullable=False, unique=True)
    architecture = Column(String(100), nullable=False)
    num_classes = Column(Integer, nullable=False)
    test_accuracy = Column(Float, nullable=True)
    test_macro_f1 = Column(Float, nullable=True)
    artifact_path = Column(String(255), nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    predictions = relationship("PredictionLog", back_populates="model")


class PredictionLog(Base):
    """Stores every real-time or batch image inference request for auditing & drift monitoring."""

    __tablename__ = "prediction_logs"

    id = Column(Integer, primary_key=True, index=True)
    request_id = Column(String(64), nullable=False, unique=True, index=True)
    model_id = Column(Integer, ForeignKey("model_registry.id", ondelete="SET NULL"), nullable=True)

    filename = Column(String(255), nullable=False)
    image_width = Column(Integer, nullable=True)
    image_height = Column(Integer, nullable=True)
    file_size_bytes = Column(Integer, nullable=True)

    predicted_class = Column(String(100), nullable=False, index=True)
    land_use_category = Column(String(50), nullable=False, index=True)
    confidence = Column(Float, nullable=False, index=True)
    top_k_probabilities = Column(JSON, nullable=False)

    needs_review = Column(Boolean, default=False, nullable=False, index=True)
    latency_ms = Column(Float, nullable=False)
    source = Column(String(30), default="single_api", nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False, index=True)

    model = relationship("ModelRegistry", back_populates="predictions")
    feedback_items = relationship(
        "FeedbackLog",
        back_populates="prediction",
        cascade="all, delete-orphan",
    )


class FeedbackLog(Base):
    """Human-in-the-loop ground-truth corrections submitted by domain experts."""

    __tablename__ = "feedback_logs"

    id = Column(Integer, primary_key=True, index=True)
    prediction_id = Column(
        Integer,
        ForeignKey("prediction_logs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    actual_class = Column(String(100), nullable=False, index=True)
    is_correct = Column(Boolean, nullable=False, index=True)
    reviewer_name = Column(String(100), default="anonymous", nullable=False)
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    prediction = relationship("PredictionLog", back_populates="feedback_items")


class VideoAnalysisLog(Base):
    """Stores frame-by-frame satellite / drone video flyover analyses."""

    __tablename__ = "video_analysis_logs"

    id = Column(Integer, primary_key=True, index=True)
    request_id = Column(String(64), nullable=False, unique=True, index=True)
    model_id = Column(Integer, ForeignKey("model_registry.id", ondelete="SET NULL"), nullable=True)

    filename = Column(String(255), nullable=False)
    duration_sec = Column(Float, nullable=False)
    fps = Column(Float, nullable=False)
    width = Column(Integer, nullable=True)
    height = Column(Integer, nullable=True)
    frames_sampled = Column(Integer, nullable=False)

    dominant_class = Column(String(100), nullable=False, index=True)
    dominant_category = Column(String(50), nullable=False, index=True)
    avg_confidence = Column(Float, nullable=False)
    class_breakdown = Column(JSON, nullable=False)
    transitions = Column(JSON, nullable=False)
    timeline = Column(JSON, nullable=False)
    total_latency_ms = Column(Float, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False, index=True)
