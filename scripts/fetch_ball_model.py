#!/usr/bin/env python3
"""
fetch_ball_model.py — pull a soccer-ball-aware YOLO weight.

Right now it fetches `Adit-jain/soccana` from HuggingFace (YOLOv11n trained
with SAHI at 1280, classes: 0=player, 1=ball, 2=referee). If the direct
filename lookup fails, the script falls back to listing the repo and
grabbing the first .pt file it finds.

Usage
-----
    pip install huggingface_hub   # one-time
    python scripts/fetch_ball_model.py
    # or pick a different repo:
    python scripts/fetch_ball_model.py --repo Adit-jain/soccana --dest data/models/soccana.pt
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--repo", default="Adit-jain/soccana",
                   help="HuggingFace repo id (default: Adit-jain/soccana)")
    p.add_argument("--filename", default=None,
                   help="explicit filename within the repo. If omitted, "
                        "tries 'best.pt' first and then searches for any .pt "
                        "file.")
    p.add_argument("--dest", type=Path,
                   default=Path("data/models/soccana_yolov11.pt"),
                   help="where to copy the weight file locally")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError:
        sys.exit("huggingface_hub not installed — pip install huggingface_hub")

    args.dest.parent.mkdir(parents=True, exist_ok=True)

    # Candidate filenames in priority order. First try the user's --filename
    # (if given), then the common defaults, then enumerate the repo.
    candidates: list[str] = []
    if args.filename:
        candidates.append(args.filename)
    else:
        candidates += [
            # Confirmed working path (as of April 2026) for Adit-jain/soccana
            "Model/weights/best.pt",
            # Other common paths seen in YOLO training output
            "best.pt",
            "weights/best.pt",
            "Models/Trained/yolov11_sahi_1280/Model/weights/best.pt",
        ]

    # Enumerate repo files as a fallback — pick the first .pt that isn't
    # an optimizer state (best.pt / last.pt are usable; optimizer.pt is not).
    api = HfApi()
    try:
        files = api.list_repo_files(args.repo)
        print(f"repo {args.repo} has {len(files)} files")
    except Exception as e:
        print(f"could not list repo files (continuing): {e}")
        files = []
    pt_files = [f for f in files if f.endswith(".pt")
                and "optimizer" not in f.lower()]
    # Prefer files with "best" in the name
    pt_files.sort(key=lambda f: (0 if "best" in f.lower() else 1, len(f)))
    for f in pt_files:
        if f not in candidates:
            candidates.append(f)

    # Try each candidate
    src = None
    for fn in candidates:
        try:
            print(f"trying {args.repo}:{fn} ...")
            src = hf_hub_download(repo_id=args.repo, filename=fn)
            print(f"  got → {src}")
            break
        except Exception as e:
            msg = str(e).splitlines()[0][:120]
            print(f"  failed: {msg}")

    if src is None:
        print(f"\nAll candidate filenames failed for repo {args.repo}.")
        print("Available .pt files in the repo (from listing above):")
        for f in pt_files:
            print(f"  - {f}")
        print("\nRetry with: python scripts/fetch_ball_model.py --filename <path>")
        return 1

    shutil.copy(src, args.dest)
    size_mb = args.dest.stat().st_size / 1e6
    print(f"\nWrote {args.dest}  ({size_mb:.1f} MB)")
    if size_mb < 1:
        print("WARNING: file is tiny — probably not a real YOLO weight. "
              "Delete it and try a different filename.")
        return 1
    print("\nNext: try it out —")
    print(f"  python scripts/ball_detect.py --backend yolo \\")
    print(f"    --yolo-weights {args.dest} \\")
    print(f"    --yolo-ball-class 1 --yolo-imgsz 1280 --yolo-conf 0.10 \\")
    print(f"    --left data/clips/full_match_left_und.mp4 \\")
    print(f"    --right data/clips/full_match_right_und.mp4 \\")
    print(f"    --start-sec 180 --end-sec 240 \\")
    print(f"    --output data/detections/ball.jsonl \\")
    print(f"    --overlay-dir data/outputs/ball_soccana_debug --overlay-every 10")
    return 0


if __name__ == "__main__":
    sys.exit(main())
