"""Inspect the GeoVision SQL database directly from the terminal."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
from app.database import SessionLocal, init_db
from app.models import FeedbackLog, ModelRegistry, PredictionLog, VideoAnalysisLog


def main() -> None:
    init_db()
    db = SessionLocal()
    try:
        models_rows = db.query(ModelRegistry).all()
        print("=== MODEL REGISTRY ===")
        if not models_rows:
            print("  (empty)")
        for m in models_rows:
            print(f"  [{m.id}] {m.model_name} v{m.version} | {m.architecture} | acc={m.test_accuracy} | f1={m.test_macro_f1}")

        preds = db.query(PredictionLog).order_by(PredictionLog.created_at.desc()).limit(25).all()
        print(f"\n=== PREDICTION LOGS (showing {len(preds)} latest) ===")
        if preds:
            df = pd.DataFrame([
                {
                    "id": p.id,
                    "file": p.filename,
                    "class": p.predicted_class,
                    "category": p.land_use_category,
                    "conf": round(p.confidence, 4),
                    "review": p.needs_review,
                    "latency_ms": p.latency_ms,
                    "source": p.source,
                }
                for p in preds
            ])
            print(df.to_string(index=False))
        else:
            print("  (no predictions yet)")

        fbs = db.query(FeedbackLog).order_by(FeedbackLog.created_at.desc()).limit(10).all()
        print(f"\n=== HUMAN FEEDBACK ({len(fbs)} latest) ===")
        for f in fbs:
            print(f"  [pred={f.prediction_id}] actual={f.actual_class} correct={f.is_correct} by={f.reviewer_name}")

        vids = db.query(VideoAnalysisLog).order_by(VideoAnalysisLog.created_at.desc()).limit(10).all()
        print(f"\n=== VIDEO FLYOVER ANALYSES ({len(vids)} latest) ===")
        for v in vids:
            print(f"  [#{v.id}] {v.filename} | {v.duration_sec}s | {v.frames_sampled} frames | dom={v.dominant_class} ({v.avg_confidence*100:.1f}%) | transitions={len(v.transitions)}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
