#!/usr/bin/env python3
"""
validate_env.py — sanity-check the local environment before running detection.

On macOS Apple Silicon this verifies:
  - Python, PyTorch, Ultralytics installed
  - MPS (Metal) backend available
  - ffmpeg on PATH
  - Input video reachable and has expected shape

Run:
    python scripts/validate_env.py --config config.yaml
"""

from __future__ import annotations

import argparse
import importlib
import shutil
import sys
from pathlib import Path


def check_import(module: str, min_version: str | None = None) -> tuple[bool, str]:
    try:
        m = importlib.import_module(module)
    except ImportError as e:
        return False, f"{module}: NOT INSTALLED ({e})"
    v = getattr(m, "__version__", "unknown")
    return True, f"{module}: {v}"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    args = p.parse_args()

    ok = True

    print("Python:", sys.version.split()[0])

    for mod in ["cv2", "numpy", "yaml", "tqdm", "torch", "torchvision", "ultralytics"]:
        passed, msg = check_import(mod)
        print(("OK  " if passed else "FAIL"), msg)
        ok &= passed

    # PyTorch device
    try:
        import torch
        if torch.backends.mps.is_available():
            print("OK   torch device: MPS (Apple Silicon GPU) available")
        elif torch.cuda.is_available():
            print("OK   torch device: CUDA available")
        else:
            print("WARN torch device: CPU only (will be slow for full match)")
    except Exception as e:  # noqa: BLE001
        print(f"FAIL torch device check: {e}")
        ok = False

    # ffmpeg on PATH
    if shutil.which("ffmpeg"):
        print(f"OK   ffmpeg: {shutil.which('ffmpeg')}")
    else:
        print("FAIL ffmpeg: not found on PATH")
        ok = False

    # Config + input video
    try:
        import yaml
        with open(args.config) as f:
            cfg = yaml.safe_load(f)
        video = Path(cfg["source"]["video"])
        if video.exists():
            import cv2
            cap = cv2.VideoCapture(str(video))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            print(f"OK   source video: {video} ({w}x{h} @ {fps:.2f}fps, {n} frames)")
            if cfg["source"]["layout"] == "dual" and (w != h):
                print(f"WARN dual layout expected square frame but got {w}x{h}")
        else:
            print(f"FAIL source video not found: {video}")
            ok = False
    except Exception as e:  # noqa: BLE001
        print(f"FAIL config check: {e}")
        ok = False

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
