#!/usr/bin/env python3
"""
ball_detect.py — unified ball-detection entry point.

Dispatches between the motion-based detector and any Ultralytics YOLO
weight, or runs BOTH and unions the candidates (with per-frame dedup).
Why you want multi-backend:

  * Motion detector excels at FAR-PITCH small balls (4-8 px) and fast
    motion signatures, but misses the ball when it's stationary (dead-ball
    pre-kick) because MOG2 absorbs non-moving pixels into the background.
  * A soccer-specialized YOLO (Roboflow, SoccerNet, or fine-tuned) handles
    stationary and close-range balls well but tends to miss small far-pitch
    balls because of the receptive-field problem at downscaled inference.

Unioning the two recovers both regimes. Per-frame dedup collapses hits
that land within --merge-dist-px; the higher-confidence one wins and its
source is set to "motion+yolo".

Usage examples
--------------
  # Motion only (what we've been running)
  python scripts/ball_detect.py --backend motion

  # YOLO only with a downloaded Roboflow soccer-ball model
  python scripts/ball_detect.py --backend yolo \\
      --yolo-weights data/models/soccer_ball_roboflow.pt \\
      --yolo-ball-class 0

  # Both, for A/B and for recall — this is the eventual best
  python scripts/ball_detect.py --backend both \\
      --yolo-weights data/models/soccer_ball_roboflow.pt \\
      --yolo-ball-class 0

  # Fine-tuned weight from train_ball_yolo.py
  python scripts/ball_detect.py --backend both \\
      --yolo-weights runs/detect/ball_finetune/weights/best.pt \\
      --yolo-ball-class 0
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import ball_detect_motion as bdm  # noqa: E402
import ball_detect_yolo   as bdy  # noqa: E402


def merge_same_frame(candidates: list[dict],
                     merge_dist_px: float,
                     ) -> list[dict]:
    """Collapse candidates that land within `merge_dist_px` on the same
    (frame, camera). Higher confidence wins; source becomes "motion+yolo"
    when the two sources both hit the same point, letting you see recall
    agreement at a glance in ball.jsonl.
    """
    # Bucket by (frame, camera)
    buckets: dict[tuple[int, str], list[dict]] = {}
    for c in candidates:
        buckets.setdefault((c["frame"], c["camera"]), []).append(c)

    out: list[dict] = []
    for key, group in buckets.items():
        group.sort(key=lambda r: -r["confidence"])
        keepers: list[dict] = []
        for c in group:
            cx = (c["bbox"][0] + c["bbox"][2]) / 2.0
            cy = (c["bbox"][1] + c["bbox"][3]) / 2.0
            merged = False
            for k in keepers:
                kx = (k["bbox"][0] + k["bbox"][2]) / 2.0
                ky = (k["bbox"][1] + k["bbox"][3]) / 2.0
                if (cx - kx) ** 2 + (cy - ky) ** 2 < merge_dist_px ** 2:
                    # Same ball: mark agreement in the source field.
                    if k["source"] != c["source"] and "+" not in k["source"]:
                        k["source"] = "+".join(sorted({k["source"], c["source"]}))
                    merged = True
                    break
            if not merged:
                keepers.append(c)
        out.extend(keepers)
    out.sort(key=lambda r: (r["frame"], r["camera"], -r["confidence"]))
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--backend", choices=["motion", "yolo", "both"],
                   default="motion",
                   help="which detector(s) to run. `both` unions them.")
    p.add_argument("--left",  type=Path,
                   default=Path("data/clips/full_match_left_und.mp4"))
    p.add_argument("--right", type=Path,
                   default=Path("data/clips/full_match_right_und.mp4"))
    p.add_argument("--output", type=Path,
                   default=Path("data/detections/ball.jsonl"))
    p.add_argument("--fps-sample", type=int, default=5)
    p.add_argument("--start-sec", type=float, default=0.0)
    p.add_argument("--end-sec",   type=float, default=None)

    # YOLO-specific
    p.add_argument("--yolo-weights",    type=Path, default=None)
    p.add_argument("--yolo-ball-class", type=int,  default=32)
    p.add_argument("--yolo-imgsz",      type=int,  default=2048)
    p.add_argument("--yolo-conf",       type=float, default=0.05)
    p.add_argument("--yolo-device",     default=None)
    p.add_argument("--yolo-min-bbox-px", type=float, default=3.0)
    p.add_argument("--yolo-max-bbox-px", type=float, default=40.0,
                   help="reject ball detections larger than this — kills "
                        "scoreboard/logo FP when using a broadcast-trained "
                        "model against our 4-25 px per-lens 4K balls.")

    # Motion-specific
    _d = bdm.DetectConfig()
    p.add_argument("--motion-min-area",      type=int,   default=_d.min_area)
    p.add_argument("--motion-max-area",      type=int,   default=_d.max_area)
    p.add_argument("--motion-min-brightness",type=int,   default=_d.min_brightness)
    p.add_argument("--motion-diff-thresh",   type=int,   default=_d.diff_thresh)
    p.add_argument("--motion-min-confidence",type=float, default=_d.min_confidence)
    p.add_argument("--motion-max-per-frame", type=int,   default=_d.max_per_frame)
    p.add_argument("--motion-warmup-frames", type=int,   default=_d.warmup_frames)
    p.add_argument("--motion-player-reject-area", type=int,
                   default=_d.player_reject_area)
    p.add_argument("--motion-min-isolation-px",   type=int,
                   default=_d.min_isolation_px)

    # Union merge
    p.add_argument("--merge-dist-px", type=float, default=25.0,
                   help="candidates within this many px on the same "
                        "(frame, camera) are merged (both backend).")

    # Overlay
    p.add_argument("--overlay-dir",   type=Path, default=None)
    p.add_argument("--overlay-every", type=int,  default=30)
    return p.parse_args()


def run_motion(args, out_f) -> int:
    cfg = bdm.DetectConfig(
        min_area=args.motion_min_area, max_area=args.motion_max_area,
        min_brightness=args.motion_min_brightness,
        diff_thresh=args.motion_diff_thresh,
        min_confidence=args.motion_min_confidence,
        max_per_frame=args.motion_max_per_frame,
        warmup_frames=args.motion_warmup_frames,
        player_reject_area=args.motion_player_reject_area,
        min_isolation_px=args.motion_min_isolation_px,
    )
    n = 0
    n += bdm.run_one_lens(args.left,  "top", cfg,
                          args.fps_sample, args.start_sec, args.end_sec,
                          out_f,
                          overlay_dir=args.overlay_dir,
                          overlay_every=args.overlay_every)
    n += bdm.run_one_lens(args.right, "bot", cfg,
                          args.fps_sample, args.start_sec, args.end_sec,
                          out_f,
                          overlay_dir=args.overlay_dir,
                          overlay_every=args.overlay_every)
    return n


def run_yolo(args, out_f) -> int:
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("--backend yolo requires ultralytics (pip install ultralytics)")
    if args.yolo_weights is None or not args.yolo_weights.exists():
        sys.exit(f"--backend yolo requires --yolo-weights (got {args.yolo_weights})")
    cfg = bdy.YoloConfig(
        weights=args.yolo_weights, ball_class=args.yolo_ball_class,
        imgsz=args.yolo_imgsz, conf=args.yolo_conf,
        device=args.yolo_device, fps_sample=args.fps_sample,
        min_bbox_px=args.yolo_min_bbox_px, max_bbox_px=args.yolo_max_bbox_px,
    )
    model = YOLO(str(args.yolo_weights))
    n = 0
    n += bdy.run_one_lens(model, args.left,  "top", cfg,
                          args.start_sec, args.end_sec, out_f,
                          overlay_dir=args.overlay_dir,
                          overlay_every=args.overlay_every,
                          source_tag="yolo")
    n += bdy.run_one_lens(model, args.right, "bot", cfg,
                          args.start_sec, args.end_sec, out_f,
                          overlay_dir=args.overlay_dir,
                          overlay_every=args.overlay_every,
                          source_tag="yolo")
    return n


def main() -> int:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    if args.backend in ("motion", "yolo"):
        # Single backend: write straight through, no merge step needed.
        with open(args.output, "w") as out_f:
            if args.backend == "motion":
                n = run_motion(args, out_f)
            else:
                n = run_yolo(args, out_f)
        print(f"DONE ({args.backend}): {n} candidates in {time.time()-t0:.1f}s "
              f"→ {args.output}")
        return 0

    # Both: stream into a tmp buffer, dedup, write to output
    # Use two in-memory lists (clip is seconds, not hours — OK to buffer).
    all_cands: list[dict] = []

    class _ListFile:
        def __init__(self, buf: list[dict]) -> None:
            self.buf = buf
        def write(self, line: str) -> None:
            line = line.strip()
            if line:
                self.buf.append(json.loads(line))
    buf = _ListFile(all_cands)

    print("running motion backend ...")
    n_m = run_motion(args, buf)
    print(f"  motion: {n_m} candidates")
    print("running yolo backend ...")
    n_y = run_yolo(args, buf)
    print(f"  yolo  : {n_y} candidates")

    merged = merge_same_frame(all_cands, args.merge_dist_px)
    sources: dict[str, int] = {}
    for c in merged:
        sources[c["source"]] = sources.get(c["source"], 0) + 1
    print(f"merged: {len(all_cands)} → {len(merged)} candidates")
    print(f"  by source: {sources}")

    with open(args.output, "w") as out_f:
        for c in merged:
            out_f.write(json.dumps(c) + "\n")
    print(f"DONE (both): {len(merged)} candidates in {time.time()-t0:.1f}s "
          f"→ {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
