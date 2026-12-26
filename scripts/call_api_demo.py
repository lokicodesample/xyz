"""
Simple, Student-Friendly API Client Demo for GeoVision AI
=========================================================
Shows how ANY external Python program calls your live FastAPI server to:
  1) Upload an IMAGE  -> POST /predict
  2) Upload a VIDEO   -> POST /predict/video (+ download annotated MP4)

Make sure the server is running in Terminal #1 first:
    uvicorn app.main:app --reload --port 8000

Then run this in Terminal #2:
    python scripts/call_api_demo.py
"""

from pathlib import Path
import requests

API_URL = "http://127.0.0.1:8000"   # Change to server IP or cloud URL later!
ROOT = Path(__file__).resolve().parent.parent


def test_image_api(image_path: Path) -> None:
    print(f"\n=== 1. Uploading IMAGE: {image_path.name} ===")
    with image_path.open("rb") as f:
        response = requests.post(
            f"{API_URL}/predict",
            files={"file": (image_path.name, f, "image/png")},
            params={"top_k": 3, "include_gradcam": True},
            timeout=30,
        )
    response.raise_for_status()
    data = response.json()

    print(f"  DB Record ID : #{data['id']}")
    print(f"  Prediction   : {data['predicted_class']} ({data['land_use_category']})")
    print(f"  Confidence   : {data['confidence'] * 100:.2f}%")
    print(f"  Latency      : {data['latency_ms']} ms")
    print("  Top 3:")
    for item in data["top_k"]:
        print(f"    - {item['label']:22s} {item['probability'] * 100:6.2f}%")


def test_video_api(video_path: Path) -> None:
    print(f"\n=== 2. Uploading VIDEO: {video_path.name} ===")
    with video_path.open("rb") as f:
        response = requests.post(
            f"{API_URL}/predict/video",
            files={"file": (video_path.name, f, "video/mp4")},
            params={"sample_every_sec": 1.0, "max_frames": 12, "include_gradcam": True},
            timeout=120,
        )
    response.raise_for_status()
    data = response.json()

    print(f"  DB Record ID     : #{data['id']}")
    print(f"  Duration         : {data['duration_sec']}s ({data['frames_sampled']} frames analyzed)")
    print(f"  Dominant Terrain : {data['dominant_class']} ({data['dominant_category']})")
    print(f"  Avg Confidence   : {data['avg_confidence'] * 100:.2f}%")
    print(f"  OOD Warning      : {data['ood_warning']}")
    print("  Class Breakdown  :", data["class_breakdown"])
    print("  Transitions      :")
    for t in data["transitions"]:
        print(f"    - {t['timestamp_sec']:4.1f}s : {t['from_class']} -> {t['to_class']}")

    # Download the annotated MP4 video returned by the server
    if data.get("annotated_video_url"):
        mp4_url = f"{API_URL}{data['annotated_video_url']}"
        save_to = ROOT / "data" / f"api_output_{data['id']}.mp4"
        mp4_bytes = requests.get(mp4_url, timeout=60).content
        save_to.write_bytes(mp4_bytes)
        print(f"  Annotated MP4    : Saved to {save_to}")


if __name__ == "__main__":
    # 1. Replace with ANY image path on your laptop
    IMAGE_FILE = ROOT / "data" / "sample_images" / "Forest.png"

    # 2. Replace with ANY video path on your laptop
    VIDEO_FILE = ROOT / "data" / "sample_flyover.mp4"

    if IMAGE_FILE.exists():
        test_image_api(IMAGE_FILE)
    else:
        print(f"Image not found: {IMAGE_FILE}")

    if VIDEO_FILE.exists():
        test_video_api(VIDEO_FILE)
    else:
        print(f"Video not found: {VIDEO_FILE}")

    print("\n=== 3. Checking Live SQL Database Stats ===")
    stats = requests.get(f"{API_URL}/stats", timeout=10).json()
    print(f"  Total Images Logged : {stats['total_predictions']}")
    print(f"  Total Videos Logged : {stats['total_videos_analyzed']}")
    print(f"  Avg Confidence      : {stats['avg_confidence'] * 100:.2f}%")
