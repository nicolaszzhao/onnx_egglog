"""Download MLPerf Inference v6.0 small models for benchmarking.

Models:
  - ResNet50 v1.5 (image classification, opset 11)
  - BERT-Large (SQuAD v1.1 QA, fp32)
  - YOLO v11n (object detection, exported from Ultralytics)
"""

from __future__ import annotations

import hashlib
import os
import sys
import urllib.request
from pathlib import Path

MODEL_DIR = Path(__file__).parent / "models"

# --- ResNet50 ---
RESNET50_URL = "https://zenodo.org/record/4735647/files/resnet50_v1.onnx"
RESNET50_PATH = MODEL_DIR / "resnet50_v1.onnx"

# --- BERT-Large ---
BERT_URL = "https://zenodo.org/record/3733910/files/model.onnx?download=1"
BERT_PATH = MODEL_DIR / "bert_large_squad.onnx"


def _download(url: str, dest: Path, desc: str) -> None:
    """Download a file with progress reporting."""
    if dest.exists():
        size_mb = dest.stat().st_size / (1024 * 1024)
        print(f"  [skip] {desc} already exists ({size_mb:.1f} MB)")
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  Downloading {desc} ...")
    print(f"    URL: {url}")

    # Download with progress
    def _reporthook(block_num: int, block_size: int, total_size: int) -> None:
        downloaded = block_num * block_size
        if total_size > 0:
            pct = min(100, downloaded * 100 // total_size)
            mb = downloaded / (1024 * 1024)
            total_mb = total_size / (1024 * 1024)
            print(f"\r    {mb:.1f}/{total_mb:.1f} MB ({pct}%)", end="", flush=True)

    try:
        urllib.request.urlretrieve(url, str(dest), reporthook=_reporthook)
        print()  # newline after progress
        size_mb = dest.stat().st_size / (1024 * 1024)
        print(f"    Saved: {dest} ({size_mb:.1f} MB)")
    except Exception as e:
        print(f"\n    ERROR: {e}")
        if dest.exists():
            dest.unlink()
        raise


def _export_yolo() -> None:
    """Export YOLO v11n from Ultralytics PyTorch → ONNX."""
    yolo_path = MODEL_DIR / "yolo11n.onnx"
    if yolo_path.exists():
        size_mb = yolo_path.stat().st_size / (1024 * 1024)
        print(f"  [skip] YOLO v11n already exists ({size_mb:.1f} MB)")
        return

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print("  Exporting YOLO v11n from Ultralytics ...")

    try:
        from ultralytics import YOLO

        model = YOLO("yolo11n.pt")  # downloads weights automatically
        model.export(format="onnx", imgsz=640, opset=17)
        # Ultralytics exports to the same directory as the .pt file
        # Move it to our models directory
        exported = Path("yolo11n.onnx")
        if exported.exists():
            exported.rename(yolo_path)
        else:
            # Try the default ultralytics export location
            from pathlib import Path as P
            candidates = list(P(".").glob("**/yolo11n.onnx"))
            if candidates:
                candidates[0].rename(yolo_path)
            else:
                raise FileNotFoundError("Could not find exported yolo11n.onnx")

        size_mb = yolo_path.stat().st_size / (1024 * 1024)
        print(f"    Saved: {yolo_path} ({size_mb:.1f} MB)")

    except ImportError:
        print("    ERROR: ultralytics not installed. Run: pixi install")
        raise


def main() -> None:
    print("=" * 60)
    print("MLPerf Inference v6.0 — Model Download")
    print("=" * 60)

    print(f"\nModel directory: {MODEL_DIR.resolve()}\n")

    print("[1/3] ResNet50 v1.5 (opset 11)")
    _download(RESNET50_URL, RESNET50_PATH, "ResNet50 v1.5")

    print("\n[2/3] BERT-Large SQuAD v1.1 (fp32)")
    _download(BERT_URL, BERT_PATH, "BERT-Large SQuAD")

    print("\n[3/3] YOLO v11n (Ultralytics export)")
    _export_yolo()

    # Verify all models exist
    print("\n" + "=" * 60)
    print("Verification")
    print("=" * 60)
    all_ok = True
    for name, path in [
        ("ResNet50", RESNET50_PATH),
        ("BERT-Large", BERT_PATH),
        ("YOLO v11n", MODEL_DIR / "yolo11n.onnx"),
    ]:
        if path.exists():
            size_mb = path.stat().st_size / (1024 * 1024)
            print(f"  [OK] {name}: {path.name} ({size_mb:.1f} MB)")
        else:
            print(f"  [MISSING] {name}: {path}")
            all_ok = False

    if all_ok:
        print("\nAll models downloaded successfully!")
    else:
        print("\nSome models are missing. Re-run to retry.")
        sys.exit(1)


if __name__ == "__main__":
    main()
