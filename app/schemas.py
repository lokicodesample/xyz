"""Pydantic v2 request and response schemas for GeoVision AI."""

from datetime import datetime
from typing import Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


class ClassProbability(BaseModel):
    label: str
    probability: float = Field(..., ge=0.0, le=1.0)
    category: str


class PredictionResponse(BaseModel):
    id: int
    request_id: str
    filename: str
    predicted_class: str
    land_use_category: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    needs_review: bool
    top_k: List[ClassProbability]
    latency_ms: float
    model_version: str
    gradcam_image_base64: Optional[str] = None
    created_at: datetime


class BatchPredictionResponse(BaseModel):
    count: int
    total_latency_ms: float
    results: List[PredictionResponse]


class FeedbackCreate(BaseModel):
    actual_class: str = Field(..., min_length=2, max_length=100)
    reviewer_name: str = Field(default="anonymous", max_length=100)
    notes: Optional[str] = Field(default=None, max_length=500)


class FeedbackResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    prediction_id: int
    actual_class: str
    is_correct: bool
    reviewer_name: str
    notes: Optional[str]
    created_at: datetime


class PredictionRecordOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    request_id: str
    filename: str
    image_width: Optional[int]
    image_height: Optional[int]
    predicted_class: str
    land_use_category: str
    confidence: float
    top_k_probabilities: List[Dict]
    needs_review: bool
    latency_ms: float
    source: str
    created_at: datetime


class PredictionListResponse(BaseModel):
    total: int
    skip: int
    limit: int
    items: List[PredictionRecordOut]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
    architecture: str
    device: str
    database_connected: bool
    database_backend: str


class StatsResponse(BaseModel):
    total_predictions: int
    total_videos_analyzed: int = 0
    flagged_for_review: int
    avg_confidence: float
    avg_latency_ms: float
    class_distribution: Dict[str, int]
    category_distribution: Dict[str, int]
    feedback_count: int
    live_accuracy: Optional[float] = None


class VideoFramePrediction(BaseModel):
    frame_index: int
    timestamp_sec: float
    predicted_class: str
    land_use_category: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    entropy: float = Field(..., ge=0.0, le=1.0)
    needs_review: bool
    thumbnail_base64: Optional[str] = None
    gradcam_base64: Optional[str] = None


class TerrainTransition(BaseModel):
    timestamp_sec: float
    from_class: str
    to_class: str


class VideoPredictionResponse(BaseModel):
    id: int
    request_id: str
    filename: str
    duration_sec: float
    fps: float
    width: int
    height: int
    frames_sampled: int
    dominant_class: str
    dominant_category: str
    avg_confidence: float
    ood_warning: bool
    class_breakdown: Dict[str, float]
    transitions: List[TerrainTransition]
    timeline: List[VideoFramePrediction]
    total_latency_ms: float
    model_version: str
    annotated_video_url: Optional[str] = None
    created_at: datetime


class VideoRecordOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    request_id: str
    filename: str
    duration_sec: float
    fps: float
    frames_sampled: int
    dominant_class: str
    dominant_category: str
    avg_confidence: float
    class_breakdown: Dict[str, float]
    transitions: List[Dict]
    total_latency_ms: float
    created_at: datetime


class VideoListResponse(BaseModel):
    total: int
    skip: int
    limit: int
    items: List[VideoRecordOut]
