"""CLI script to download EuroSAT dataset and export sample images for API testing."""

from pathlib import Path
from torchvision import datasets


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    sample_dir = data_dir / "sample_images"
    data_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)

    print("Downloading EuroSAT dataset via torchvision (~90 MB)...")
    dataset = datasets.EuroSAT(root=str(data_dir), download=True)
    print(f"Downloaded {len(dataset)} images across {len(dataset.classes)} classes:")
    print(dataset.classes)

    # Export 1 clean sample PNG per class for quick Swagger / UI / API testing
    saved = set()
    for idx in range(len(dataset)):
        img, label = dataset[idx]
        cls_name = dataset.classes[label]
        if cls_name not in saved:
            out_path = sample_dir / f"{cls_name}.png"
            img.save(out_path)
            saved.add(cls_name)
        if len(saved) == len(dataset.classes):
            break

    print(f"Saved {len(saved)} sample images to: {sample_dir}")


if __name__ == "__main__":
    main()
