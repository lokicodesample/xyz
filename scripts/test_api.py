"""End-to-end API client demonstrating real-time calls, feedback, and DB persistence."""

import argparse
from pathlib import Path
import requests


def main() -> None:
    parser = argparse.ArgumentParser(description="Test GeoVision AI FastAPI endpoints")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="API base URL")
    parser.add_argument("--image", default="", help="Path to an image file to classify")
    args = parser.parse_args()

    base = args.url.rstrip("/")

    print("1) Checking /health ...")
    r = requests.get(f"{base}/health", timeout=10)
    print("   Status:", r.status_code, r.json())

    # Pick provided image or first exported sample image
    img_path = Path(args.image) if args.image else None
    if img_path is None or not img_path.exists():
        sample_dir = Path(__file__).resolve().parent.parent / "data" / "sample_images"
        candidates = sorted(sample_dir.glob("*.png"))
        if not candidates:
            print("No sample image found. Run scripts/download_dataset.py or pass --image <path>.")
            return
        img_path = candidates[0]

    print(f"\n2) Calling POST /predict with {img_path.name} ...")
    with img_path.open("rb") as f:
        r = requests.post(
            f"{base}/predict",
            files={"file": (img_path.name, f, "image/png")},
            params={"top_k": 5, "include_gradcam": True},
            timeout=30,
        )
    r.raise_for_status()
    data = r.json()
    pred_id = data["id"]
    print(f"   DB Record ID : {pred_id}")
    print(f"   Prediction   : {data['predicted_class']} ({data['land_use_category']})")
    print(f"   Confidence   : {data['confidence']:.4f} | Needs Review: {data['needs_review']}")
    print(f"   Latency      : {data['latency_ms']} ms")
    print(f"   Grad-CAM PNG : {'received' if data.get('gradcam_image_base64') else 'none'}")
    print("   Top-5:")
    for item in data["top_k"]:
        print(f"     - {item['label']:22s} {item['probability']*100:6.2f}%")

    print(f"\n3) Submitting human feedback for prediction ID {pred_id} ...")
    fb_resp = requests.post(
        f"{base}/predictions/{pred_id}/feedback",
        json={
            "actual_class": data["predicted_class"],
            "reviewer_name": "kct_demo_student",
            "notes": "Verified from sample dataset",
        },
        timeout=10,
    )
    print("   Feedback:", fb_resp.status_code, fb_resp.json())

    print("\n4) Fetching /predictions (latest 5 from DB) ...")
    hist = requests.get(f"{base}/predictions", params={"limit": 5}, timeout=10).json()
    print(f"   Total logged predictions in DB: {hist['total']}")

    print("\n5) Fetching live /stats analytics ...")
    stats = requests.get(f"{base}/stats", timeout=10).json()
    print("  ", stats)


if __name__ == "__main__":
    main()
