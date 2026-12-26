"""FastAPI production server for GeoVision AI (Real-time inference + DB + Web UI)."""

import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from PIL import UnidentifiedImageError
from sqlalchemy import func, text
from sqlalchemy.orm import Session

from app.config import BASE_DIR, get_settings
from app.database import SessionLocal, get_db, init_db
from app.model_service import GeoVisionModelService
from app.models import FeedbackLog, ModelRegistry, PredictionLog, VideoAnalysisLog
from app.schemas import (
    BatchPredictionResponse,
    ClassProbability,
    FeedbackCreate,
    FeedbackResponse,
    HealthResponse,
    PredictionListResponse,
    PredictionResponse,
    StatsResponse,
    TerrainTransition,
    VideoFramePrediction,
    VideoListResponse,
    VideoPredictionResponse,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("geovision.api")

settings = get_settings()
model_service = GeoVisionModelService(settings)
active_model_db_id: Optional[int] = None


def _register_model_in_db() -> Optional[int]:
    """Ensure the loaded model checkpoint is registered in model_registry table."""
    if not model_service.is_loaded:
        return None
    db = SessionLocal()
    try:
        version = model_service.version
        existing = db.query(ModelRegistry).filter(ModelRegistry.version == version).first()
        if existing:
            return existing.id

        record = ModelRegistry(
            model_name="geovision-eurosat",
            version=version,
            architecture=model_service.architecture,
            num_classes=len(model_service.class_names),
            test_accuracy=model_service.metadata.get("test_accuracy"),
            test_macro_f1=model_service.metadata.get("test_macro_f1"),
            artifact_path=settings.model_path,
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        return record.id
    finally:
        db.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global active_model_db_id
    logger.info("Initializing database tables...")
    init_db()
    logger.info("Loading GeoVision PyTorch model...")
    model_service.load()
    active_model_db_id = _register_model_in_db()
    yield
    model_service.close()
    logger.info("GeoVision AI shutdown complete.")


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "End-to-end Computer Vision API for Satellite Land-Use Classification "
        "with ResNet-18 Transfer Learning, Grad-CAM Explainability, and SQL Database Auditing."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _validate_image_upload(file: UploadFile, data: bytes) -> None:
    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(data) == 0:
        raise HTTPException(status_code=400, detail=f"Uploaded file '{file.filename}' is empty.")
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File '{file.filename}' exceeds max size of {settings.max_upload_mb} MB.",
        )
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported content type '{file.content_type}'. Upload a PNG/JPEG/WEBP image.",
        )


def _persist_prediction(
    db: Session,
    filename: str,
    file_size: int,
    result: dict,
    source: str,
) -> PredictionLog:
    row = PredictionLog(
        request_id=uuid.uuid4().hex,
        model_id=active_model_db_id,
        filename=filename or "uploaded_image",
        image_width=result["image_width"],
        image_height=result["image_height"],
        file_size_bytes=file_size,
        predicted_class=result["predicted_class"],
        land_use_category=result["land_use_category"],
        confidence=result["confidence"],
        top_k_probabilities=result["top_k"],
        needs_review=result["needs_review"],
        latency_ms=result["latency_ms"],
        source=source,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def serve_ui():
    """Serve the interactive classroom demo dashboard."""
    ui_path = BASE_DIR / "frontend" / "index.html"
    if not ui_path.exists():
        return HTMLResponse("<h1>GeoVision AI API is running. Visit <a href='/docs'>/docs</a></h1>")
    return FileResponse(ui_path)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(db: Session = Depends(get_db)):
    db_ok = True
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        db_ok = False
    backend = settings.database_url.split("://", 1)[0]
    return HealthResponse(
        status="healthy" if (model_service.is_loaded and db_ok) else "degraded",
        model_loaded=model_service.is_loaded,
        model_version=model_service.version,
        architecture=model_service.architecture,
        device=str(model_service.device),
        database_connected=db_ok,
        database_backend=backend,
    )


@app.get("/model/info", tags=["System"])
def model_info():
    if not model_service.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model artifacts not found. Run notebooks/01_geovision_end_to_end.ipynb first.",
        )
    return {
        "loaded": True,
        "device": str(model_service.device),
        "metadata": model_service.metadata,
        "classes": model_service.class_names,
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
async def predict(
    file: UploadFile = File(..., description="Satellite RGB image (PNG, JPG, WEBP)"),
    top_k: int = Query(default=5, ge=1, le=10),
    include_gradcam: bool = Query(default=True, description="Return Grad-CAM heatmap overlay as base64 PNG"),
    db: Session = Depends(get_db),
):
    if not model_service.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Train & export via notebooks/01_geovision_end_to_end.ipynb.",
        )
    image_bytes = await file.read()
    _validate_image_upload(file, image_bytes)

    try:
        result = model_service.predict_image(
            image_bytes=image_bytes,
            top_k=top_k,
            include_gradcam=include_gradcam,
        )
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Could not decode uploaded file as a valid image.")

    row = _persist_prediction(db, file.filename or "image.png", len(image_bytes), result, source="single_api")

    return PredictionResponse(
        id=row.id,
        request_id=row.request_id,
        filename=row.filename,
        predicted_class=row.predicted_class,
        land_use_category=row.land_use_category,
        confidence=row.confidence,
        needs_review=row.needs_review,
        top_k=[ClassProbability(**item) for item in result["top_k"]],
        latency_ms=row.latency_ms,
        model_version=result["model_version"],
        gradcam_image_base64=result["gradcam_image_base64"],
        created_at=row.created_at,
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Inference"])
async def predict_batch(
    files: List[UploadFile] = File(...),
    top_k: int = Query(default=3, ge=1, le=10),
    include_gradcam: bool = Query(default=False),
    db: Session = Depends(get_db),
):
    if not model_service.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    if len(files) > settings.max_batch_size:
        raise HTTPException(
            status_code=400,
            detail=f"Batch size {len(files)} exceeds limit of {settings.max_batch_size}.",
        )

    t0 = time.perf_counter()
    responses: List[PredictionResponse] = []

    for f in files:
        image_bytes = await f.read()
        _validate_image_upload(f, image_bytes)
        try:
            result = model_service.predict_image(image_bytes, top_k=top_k, include_gradcam=include_gradcam)
        except UnidentifiedImageError:
            raise HTTPException(status_code=400, detail=f"Invalid image file: {f.filename}")
        row = _persist_prediction(db, f.filename or "batch_image.png", len(image_bytes), result, source="batch_api")
        responses.append(
            PredictionResponse(
                id=row.id,
                request_id=row.request_id,
                filename=row.filename,
                predicted_class=row.predicted_class,
                land_use_category=row.land_use_category,
                confidence=row.confidence,
                needs_review=row.needs_review,
                top_k=[ClassProbability(**item) for item in result["top_k"]],
                latency_ms=row.latency_ms,
                model_version=result["model_version"],
                gradcam_image_base64=result["gradcam_image_base64"],
                created_at=row.created_at,
            )
        )

    return BatchPredictionResponse(
        count=len(responses),
        total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        results=responses,
    )


@app.get("/predictions", response_model=PredictionListResponse, tags=["Database History"])
def list_predictions(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=200),
    predicted_class: Optional[str] = Query(default=None),
    needs_review: Optional[bool] = Query(default=None),
    db: Session = Depends(get_db),
):
    query = db.query(PredictionLog)
    if predicted_class:
        query = query.filter(PredictionLog.predicted_class == predicted_class)
    if needs_review is not None:
        query = query.filter(PredictionLog.needs_review == needs_review)

    total = query.count()
    items = query.order_by(PredictionLog.created_at.desc()).offset(skip).limit(limit).all()
    return PredictionListResponse(total=total, skip=skip, limit=limit, items=items)


@app.post("/predictions/{prediction_id}/feedback", response_model=FeedbackResponse, tags=["Human-in-the-Loop"])
def submit_feedback(
    prediction_id: int,
    payload: FeedbackCreate,
    db: Session = Depends(get_db),
):
    pred = db.query(PredictionLog).filter(PredictionLog.id == prediction_id).first()
    if not pred:
        raise HTTPException(status_code=404, detail=f"Prediction ID {prediction_id} not found.")

    is_correct = payload.actual_class.strip().lower() == pred.predicted_class.strip().lower()
    fb = FeedbackLog(
        prediction_id=pred.id,
        actual_class=payload.actual_class.strip(),
        is_correct=is_correct,
        reviewer_name=payload.reviewer_name.strip() or "anonymous",
        notes=payload.notes,
    )
    db.add(fb)
    db.commit()
    db.refresh(fb)
    return fb


@app.delete("/predictions/{prediction_id}", status_code=204, tags=["Database History"])
def delete_prediction(prediction_id: int, db: Session = Depends(get_db)):
    pred = db.query(PredictionLog).filter(PredictionLog.id == prediction_id).first()
    if not pred:
        raise HTTPException(status_code=404, detail=f"Prediction ID {prediction_id} not found.")
    db.delete(pred)
    db.commit()
    return None


@app.post("/predict/video", response_model=VideoPredictionResponse, tags=["Video Inference"])
async def predict_video(
    file: UploadFile = File(..., description="Aerial / drone video file (MP4, AVI, MOV, WEBM)"),
    sample_every_sec: float = Query(default=1.0, ge=0.2, le=10.0, description="Sample 1 frame every N seconds"),
    max_frames: int = Query(default=24, ge=1, le=60, description="Maximum frames to classify"),
    include_gradcam: bool = Query(default=True, description="Include Grad-CAM overlay per sampled frame"),
    db: Session = Depends(get_db),
):
    if not model_service.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Train & export via notebooks/01_geovision_end_to_end.ipynb.",
        )

    max_video_bytes = 100 * 1024 * 1024  # 100 MB classroom safety limit
    video_bytes = await file.read()
    if len(video_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded video file is empty.")
    if len(video_bytes) > max_video_bytes:
        raise HTTPException(status_code=413, detail="Video exceeds max size of 100 MB.")

    try:
        result = model_service.predict_video(
            video_bytes=video_bytes,
            filename=file.filename or "flyover.mp4",
            sample_every_sec=sample_every_sec,
            max_frames=max_frames,
            include_gradcam=include_gradcam,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    # Strip heavy base64 images before persisting summary timeline in SQL DB
    timeline_for_db = [
        {k: v for k, v in item.items() if k not in ("thumbnail_base64", "gradcam_base64")}
        for item in result["timeline"]
    ]

    row = VideoAnalysisLog(
        request_id=uuid.uuid4().hex,
        model_id=active_model_db_id,
        filename=file.filename or "flyover.mp4",
        duration_sec=result["duration_sec"],
        fps=result["fps"],
        width=result["width"],
        height=result["height"],
        frames_sampled=result["frames_sampled"],
        dominant_class=result["dominant_class"],
        dominant_category=result["dominant_category"],
        avg_confidence=result["avg_confidence"],
        class_breakdown=result["class_breakdown"],
        transitions=result["transitions"],
        timeline=timeline_for_db,
        total_latency_ms=result["total_latency_ms"],
    )
    db.add(row)
    db.commit()
    db.refresh(row)

    # Render playable side-by-side annotated MP4 with live HUD + Grad-CAM
    annotated_url: Optional[str] = None
    try:
        out_mp4 = BASE_DIR / "data" / "annotated_videos" / f"annotated_{row.id}.mp4"
        model_service.annotate_video(
            video_bytes=video_bytes,
            output_path=out_mp4,
            filename=file.filename or "flyover.mp4",
            infer_every_n_frames=5,
            include_gradcam=include_gradcam,
        )
        annotated_url = f"/videos/{row.id}/annotated"
    except Exception as exc:
        logger.warning("Annotated MP4 export skipped for video #%s: %s", row.id, exc)

    return VideoPredictionResponse(
        id=row.id,
        request_id=row.request_id,
        filename=row.filename,
        duration_sec=result["duration_sec"],
        fps=result["fps"],
        width=result["width"],
        height=result["height"],
        frames_sampled=result["frames_sampled"],
        dominant_class=result["dominant_class"],
        dominant_category=result["dominant_category"],
        avg_confidence=result["avg_confidence"],
        ood_warning=result["ood_warning"],
        class_breakdown=result["class_breakdown"],
        transitions=[TerrainTransition(**t) for t in result["transitions"]],
        timeline=[VideoFramePrediction(**f) for f in result["timeline"]],
        total_latency_ms=result["total_latency_ms"],
        model_version=result["model_version"],
        annotated_video_url=annotated_url,
        created_at=row.created_at,
    )


@app.get("/videos/{video_id}/annotated", tags=["Video Inference"])
def download_annotated_video(video_id: int):
    """Download the rendered annotated MP4 video with live HUD & Grad-CAM."""
    mp4_path = BASE_DIR / "data" / "annotated_videos" / f"annotated_{video_id}.mp4"
    if not mp4_path.exists():
        raise HTTPException(status_code=404, detail=f"Annotated video for ID {video_id} not found.")
    return FileResponse(
        mp4_path,
        media_type="video/mp4",
        filename=f"geovision_annotated_{video_id}.mp4",
    )


@app.get("/videos", response_model=VideoListResponse, tags=["Database History"])
def list_videos(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
):
    query = db.query(VideoAnalysisLog)
    total = query.count()
    items = query.order_by(VideoAnalysisLog.created_at.desc()).offset(skip).limit(limit).all()
    return VideoListResponse(total=total, skip=skip, limit=limit, items=items)


@app.get("/stats", response_model=StatsResponse, tags=["Analytics"])
def get_stats(db: Session = Depends(get_db)):
    total = db.query(func.count(PredictionLog.id)).scalar() or 0
    total_videos = db.query(func.count(VideoAnalysisLog.id)).scalar() or 0
    flagged = db.query(func.count(PredictionLog.id)).filter(PredictionLog.needs_review.is_(True)).scalar() or 0
    avg_conf = db.query(func.avg(PredictionLog.confidence)).scalar() or 0.0
    avg_lat = db.query(func.avg(PredictionLog.latency_ms)).scalar() or 0.0

    class_rows = (
        db.query(PredictionLog.predicted_class, func.count(PredictionLog.id))
        .group_by(PredictionLog.predicted_class)
        .all()
    )
    cat_rows = (
        db.query(PredictionLog.land_use_category, func.count(PredictionLog.id))
        .group_by(PredictionLog.land_use_category)
        .all()
    )

    fb_total = db.query(func.count(FeedbackLog.id)).scalar() or 0
    fb_correct = db.query(func.count(FeedbackLog.id)).filter(FeedbackLog.is_correct.is_(True)).scalar() or 0
    live_acc = round(fb_correct / fb_total, 4) if fb_total > 0 else None

    return StatsResponse(
        total_predictions=total,
        total_videos_analyzed=total_videos,
        flagged_for_review=flagged,
        avg_confidence=round(float(avg_conf), 4),
        avg_latency_ms=round(float(avg_lat), 2),
        class_distribution={k: v for k, v in class_rows},
        category_distribution={k: v for k, v in cat_rows},
        feedback_count=fb_total,
        live_accuracy=live_acc,
    )
