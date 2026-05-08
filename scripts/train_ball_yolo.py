#!/usr/bin/env python3
"""
train_ball_yolo.py — fine-tune YOLO for ball detection.

Thin wrapper around `ultralytics.YOLO.train()` with hyperparameters tuned
for small-object soccer-ball detection on per-lens 4K frames.

Why these defaults
------------------
* `imgsz=1920` — our ball is 4-8 px in a 3840×2160 frame. Standard
  `imgsz=640` downscales 6×, leaving the ball at <1.5 px, well below the
  detector's ~4-pixel minimum receptive field. 1920 keeps it at 2-4 px
  which is the lower bound of reliable detection. Higher (2560) recovers
  more far-pitch balls at the cost of training time; bump if you have
  RAM headroom on the M5 Max.
* `batch=8` — fits in ~24 GB VRAM at imgsz=1920. Reduce to 4 if OOM.
* `epochs=80` with `patience=30` — transfer learning from yolo11m COCO
  weights usually plateaus by epoch 50-60 on a ~300-sample dataset; 80
  with early-stop gives room for slow-converging runs without wasting
  compute on flat plateaus.
* `mosaic=1.0, mixup=0.1, close_mosaic=10` — strong augmentations
  for the first 70 epochs help generalization from a small dataset,
  then clean training for the last 10 to fine-polish.
* `device='mps'` — Apple Silicon. Override to "cuda" / "cpu" as needed.
* Start from `yolo26m.pt` — this matches your repo's player-detection
  choice (config.yaml `detection.model`). YOLO26's ProgLoss + STAL are
  explicitly designed for small-object recall, which is exactly our
  ball-at-4-8-px problem. Transfer from the COCO-pretrained weights
  already includes a "sports ball" head, so fine-tuning specializes
  rather than learning from scratch.

  Alternatives: pass `--weights yolo11m.pt` to A/B against the older
  family, or `--weights yolo26l.pt` for a bigger / more accurate
  backbone if training time + VRAM allow.

Usage
-----
  python scripts/train_ball_yolo.py --data data/ball_dataset/data.yaml
  python scripts/train_ball_yolo.py --data ... --epochs 120 --imgsz 2560
  python scripts/train_ball_yolo.py --data ... --resume runs/ball/v1/weights/last.pt

Output
------
  runs/ball_finetune/<name>/weights/best.pt   ← point ball_detect.py here
  runs/ball_finetune/<name>/results.png       ← training curves
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--data", type=Path, required=True,
                   help="path to data.yaml from label_ball_frames.py")
    p.add_argument("--weights", type=str, default="yolo26m.pt",
                   help="starting weights. yolo26m.pt (ProgLoss+STAL, "
                        "small-object-friendly) is the recommended default "
                        "and matches config.yaml's detection.model. "
                        "yolo11m.pt / yolo26l.pt are valid alternatives.")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--imgsz",  type=int, default=1920)
    p.add_argument("--batch",  type=int, default=8)
    p.add_argument("--device", default="mps",
                   help="mps | cuda | cpu")
    p.add_argument("--lr0", type=float, default=0.01)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--mosaic",  type=float, default=1.0)
    p.add_argument("--mixup",   type=float, default=0.1)
    p.add_argument("--close-mosaic", type=int, default=10)
    p.add_argument("--project", default="runs/ball_finetune")
    p.add_argument("--name",    default="v1")
    p.add_argument("--resume",  default=None,
                   help="path to last.pt to resume; ignores --weights if set")
    p.add_argument("--dry-run", action="store_true",
                   help="print the train call without executing")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if not args.data.exists():
        sys.exit(f"data.yaml not found: {args.data}")

    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("ultralytics not installed — pip install ultralytics")

    if args.resume:
        print(f"Resuming from {args.resume}")
        model = YOLO(args.resume)
        train_kwargs = dict(resume=True)
    else:
        print(f"Starting from {args.weights}")
        model = YOLO(args.weights)
        train_kwargs = dict(
            data=str(args.data),
            epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
            device=args.device, lr0=args.lr0, patience=args.patience,
            mosaic=args.mosaic, mixup=args.mixup,
            close_mosaic=args.close_mosaic,
            project=args.project, name=args.name,
            exist_ok=True,
            # Small-object-friendly augmentations
            degrees=5.0,    # rotate ±5° — balls unaffected by rotation
            translate=0.1,
            scale=0.5,      # zoom in/out — helps far-pitch recall
            shear=2.0,
            perspective=0.0,
            flipud=0.0,     # no vertical flip (pitch has up/down asymmetry)
            fliplr=0.5,
            # Loss weights — ball is a small object; boost box-regression.
            box=7.5, cls=0.5, dfl=1.5,
        )

    print("Train kwargs:")
    for k, v in train_kwargs.items():
        print(f"  {k:<16s} {v}")

    if args.dry_run:
        print("[dry-run] not calling model.train()")
        return 0

    results = model.train(**train_kwargs)
    # Ultralytics saves best.pt under project/name/weights automatically.
    final = Path(args.project) / args.name / "weights" / "best.pt"
    print(f"\nTraining complete.")
    if final.exists():
        print(f"best weights: {final}")
        print(f"\nEvaluate on your match:")
        print(f"  python scripts/ball_detect.py --backend yolo \\\n"
              f"      --yolo-weights {final} --yolo-ball-class 0 \\\n"
              f"      --yolo-imgsz 2048 --yolo-conf 0.1 \\\n"
              f"      --left data/clips/full_match_left_und.mp4 \\\n"
              f"      --right data/clips/full_match_right_und.mp4 \\\n"
              f"      --start-sec 180 --end-sec 240 \\\n"
              f"      --output data/detections/ball.jsonl")
    else:
        print(f"(expected {final} but it's missing — check ultralytics output)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
