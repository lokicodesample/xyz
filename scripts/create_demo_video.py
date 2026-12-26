"""
Generate a realistic multi-terrain satellite flyover demo video (MP4)
directly from exported EuroSAT sample images in data/sample_images/.

Useful when you want a guaranteed classroom demo video showing terrain
transitions (e.g., Forest -> River -> Highway -> Residential -> SeaLake)!
"""

from pathlib import Path
import cv2
import numpy as np


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    sample_dir = root / "data" / "sample_images"
    out_path = root / "data" / "sample_flyover.mp4"

    preferred_order = [
        "Forest.png",
        "AnnualCrop.png",
        "River.png",
        "Highway.png",
        "Residential.png",
        "SeaLake.png",
    ]

    files = [sample_dir / name for name in preferred_order if (sample_dir / name).exists()]
    if len(files) < 2:
        files = sorted(sample_dir.glob("*.png"))[:6]
    if not files:
        print(f"No sample PNGs found in {sample_dir}. Run the notebook or scripts/download_dataset.py first.")
        return

    frame_size = 256
    fps = 10
    frames_per_scene = 20  # 2 seconds per terrain scene

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (frame_size, frame_size))

    # Build scenes with gentle zoom/pan motion to simulate a satellite/drone flyover
    scenes = []
    for f in files:
        img = cv2.imread(str(f))
        if img is not None:
            scenes.append((f.stem, cv2.resize(img, (frame_size + 48, frame_size + 48))))

    for i, (label, canvas) in enumerate(scenes):
        for step in range(frames_per_scene):
            offset = int((step / max(1, frames_per_scene - 1)) * 40)
            crop = canvas[offset:offset + frame_size, offset:offset + frame_size]
            # Subtle cross-fade into next scene during last 4 frames
            if i < len(scenes) - 1 and step >= frames_per_scene - 4:
                alpha = (step - (frames_per_scene - 4) + 1) / 5.0
                next_crop = scenes[i + 1][1][0:frame_size, 0:frame_size]
                crop = cv2.addWeighted(crop, 1.0 - alpha, next_crop, alpha, 0)
            writer.write(crop)

    writer.release()
    duration = (len(scenes) * frames_per_scene) / fps
    print(f"Created demo flyover video: {out_path} ({duration:.1f}s, {len(scenes)} scenes)")
    print("Scenes:", [s[0] for s in scenes])
    print("\nUpload this file in the 'Video / Flyover Analysis' tab at http://127.0.0.1:8000 !")


if __name__ == "__main__":
    main()
