"""Download MLPerf Inference v6.0 small models and recent LLMs for benchmarking.

Models:
  - ResNet50 v1.5 (image classification, opset 11)
  - BERT-Large (SQuAD v1.1 QA, fp32)
  - GPT-2 Small (decoder-only transformer, exported from HuggingFace Transformers)
  - YOLO v11n (object detection, exported from Ultralytics)
  - SmolLM2-135M (HuggingFace, 2024, Llama architecture: RoPE + RMSNorm + SwiGLU)
  - Qwen2.5-0.5B (Alibaba, 2024, Qwen architecture: RoPE + RMSNorm + SwiGLU + GQA)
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


def _export_gpt2() -> None:
    """Export GPT-2 Small from HuggingFace Transformers -> ONNX.

    Architecture: Standard transformer decoder (learned positional embeddings,
    LayerNorm, GELU, Multi-Head Attention). 12 layers, 768 hidden dim, 12 heads.
    """
    gpt2_path = MODEL_DIR / "gpt2_small.onnx"
    if gpt2_path.exists():
        size_mb = gpt2_path.stat().st_size / (1024 * 1024)
        print(f"  [skip] GPT-2 Small already exists ({size_mb:.1f} MB)")
        return

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print("  Exporting GPT-2 Small from HuggingFace Transformers ...")

    try:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM

        config = AutoConfig.from_pretrained("openai-community/gpt2")
        config.use_cache = False  # Export without KV cache
        model = AutoModelForCausalLM.from_pretrained(
            "openai-community/gpt2", config=config
        )
        model.eval()

        dummy_input = torch.randint(0, 50257, (1, 64))
        with torch.no_grad():
            torch.onnx.export(
                model,
                (dummy_input,),
                str(gpt2_path),
                input_names=["input_ids"],
                output_names=["logits"],
                dynamic_axes={
                    "input_ids": {0: "batch_size", 1: "sequence_length"},
                    "logits": {0: "batch_size", 1: "sequence_length"},
                },
                opset_version=17,
                do_constant_folding=True,
            )

        size_mb = gpt2_path.stat().st_size / (1024 * 1024)
        print(f"    Saved: {gpt2_path} ({size_mb:.1f} MB)")

    except ImportError as e:
        print(f"    ERROR: {e}. Requires torch and transformers.")
        raise


def _export_smollm2() -> None:
    """Download SmolLM2-135M pre-exported ONNX model from HuggingFace Hub.

    Architecture: Llama-based (RoPE + RMSNorm + SwiGLU activation).
    This is architecturally distinct from GPT-2 which uses learned positional
    embeddings, LayerNorm, and GELU activation.

    Uses the MHA (Multi-Head Attention) variant for ONNX compatibility.
    Source: onnx-community/SmolLM2-135M-Instruct-ONNX-MHA
    """
    smollm_path = MODEL_DIR / "smollm2_135m.onnx"
    if smollm_path.exists():
        size_mb = smollm_path.stat().st_size / (1024 * 1024)
        print(f"  [skip] SmolLM2-135M already exists ({size_mb:.1f} MB)")
        return

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print("  Downloading SmolLM2-135M ONNX from HuggingFace Hub ...")

    try:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id="onnx-community/SmolLM2-135M-Instruct-ONNX-MHA",
            filename="onnx/model.onnx",
            local_dir=str(MODEL_DIR / "_smollm2_tmp"),
        )
        # Move to standard location
        import shutil
        shutil.move(downloaded, str(smollm_path))
        # Clean temp dir
        tmp_dir = MODEL_DIR / "_smollm2_tmp"
        if tmp_dir.exists():
            shutil.rmtree(str(tmp_dir))

        size_mb = smollm_path.stat().st_size / (1024 * 1024)
        print(f"    Saved: {smollm_path} ({size_mb:.1f} MB)")

    except Exception as e:
        print(f"    ERROR: {e}")
        raise


def _export_qwen25() -> None:
    """Download Qwen2.5-0.5B pre-exported ONNX model from HuggingFace Hub.

    Architecture: Qwen2 (RoPE + RMSNorm + SwiGLU + Grouped Query Attention).
    This uses a distinct architecture from GPT-2: rotary position embeddings
    instead of learned, RMSNorm instead of LayerNorm, SwiGLU instead of GELU,
    and grouped query attention instead of multi-head attention.

    Source: onnx-community/Qwen2.5-0.5B
    """
    qwen_path = MODEL_DIR / "qwen25_05b.onnx"
    if qwen_path.exists():
        size_mb = qwen_path.stat().st_size / (1024 * 1024)
        print(f"  [skip] Qwen2.5-0.5B already exists ({size_mb:.1f} MB)")
        return

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print("  Downloading Qwen2.5-0.5B ONNX from HuggingFace Hub ...")

    try:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id="onnx-community/Qwen2.5-0.5B",
            filename="onnx/model.onnx",
            local_dir=str(MODEL_DIR / "_qwen25_tmp"),
        )
        # Move to standard location
        import shutil
        shutil.move(downloaded, str(qwen_path))
        # Clean temp dir
        tmp_dir = MODEL_DIR / "_qwen25_tmp"
        if tmp_dir.exists():
            shutil.rmtree(str(tmp_dir))

        size_mb = qwen_path.stat().st_size / (1024 * 1024)
        print(f"    Saved: {qwen_path} ({size_mb:.1f} MB)")

    except Exception as e:
        print(f"    ERROR: {e}")
        raise


def main() -> None:
    print("=" * 60)
    print("MLPerf Inference v6.0 + Recent LLMs — Model Download")
    print("=" * 60)

    print(f"\nModel directory: {MODEL_DIR.resolve()}\n")

    print("[1/6] ResNet50 v1.5 (opset 11)")
    _download(RESNET50_URL, RESNET50_PATH, "ResNet50 v1.5")

    print("\n[2/6] BERT-Large SQuAD v1.1 (fp32)")
    _download(BERT_URL, BERT_PATH, "BERT-Large SQuAD")

    print("\n[3/6] GPT-2 Small (HuggingFace Transformers export)")
    _export_gpt2()

    print("\n[4/6] YOLO v11n (Ultralytics export)")
    _export_yolo()

    print("\n[5/6] SmolLM2-135M (HuggingFace, Llama architecture)")
    _export_smollm2()

    print("\n[6/6] Qwen2.5-0.5B (Alibaba, Qwen architecture)")
    _export_qwen25()

    # Verify all models exist
    print("\n" + "=" * 60)
    print("Verification")
    print("=" * 60)
    all_ok = True
    for name, path in [
        ("ResNet50", RESNET50_PATH),
        ("BERT-Large", BERT_PATH),
        ("GPT-2 Small", MODEL_DIR / "gpt2_small.onnx"),
        ("YOLO v11n", MODEL_DIR / "yolo11n.onnx"),
        ("SmolLM2-135M", MODEL_DIR / "smollm2_135m.onnx"),
        ("Qwen2.5-0.5B", MODEL_DIR / "qwen25_05b.onnx"),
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
