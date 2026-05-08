#!/usr/bin/env python3
"""
ball_detect_yolo.py — YOLO backend for ball detection.

Independent of detect_track.py's player-tracking path so we can iterate on
ball-specific weights + hyperparameters without touching player inference.

Accepts any Ultralytics-compatible .pt weight. Use cases:

  * COCO-trained yolo11m.pt     → class 32 ("sports ball")  — baseline
  * Roboflow soccer-ball .pt    → class 0 (single-class ball model)
  * Your fine-tuned .pt         → class 0 (after train_ball_yolo.py)

The big two knobs for far-pitch small-ball recall:

  * --imgsz: keep large (2048 or 2560) so the 4-8 px ball isn't downsampled
    below the detector's receptive field. The default 1280 is wrong for this
    task.
  * --conf : typical ball-specific models hit mid-0.3 confidence on true
    balls; 0.05 is a safe floor that Kalman gating cleans up downstream.

Output: same ball.jsonl schema as ball_detect_motion so ball_track_pitch
consumes it identically.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2

try:
    from tqdm import tqdm
    HAVE_TQDM = True
except ImportError:
    HAVE_TQDM = False


@dataclass
class YoloConfig:
    weights: Path
    ball_class: int = 32     # COCO sports ball. Use 0 for single-class models.
    imgsz: int = 2048        # 4K scaled by ~1.9; keeps small balls >2-3 px.
    conf: float = 0.05       # low floor; Kalman gates downstream.
    device: str | None = None  # "mps" / "cuda" / "cpu" / None=auto
    fps_sample: int = 5
    # Bbox-size sanity gate in pixels (applied to ball-class detections).
    # At Veo per-lens 4K, a real ball is 4-25 px across. Anything larger is
    # almost always a scoreboard / logo / goalpost / linesman-hat false
    # positive (broadcast-trained models fire on those because they weren't
    # trained on our tiny far-pitch balls).
    min_bbox_px: float = 3.0
    max_bbox_px: float = 40.0


def iterate_frames(video: Path, fps_sample: int,
                   start_sec: float, end_sec: float | None,
                   ) -> Iterable[tuple[int, "np.ndarray", float]]:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if start_sec > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000.0)
    idx = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            t = idx / fps
            if end_sec is not None and t > end_sec:
                return
            if t >= start_sec and idx % fps_sample == 0:
                yield idx, frame, t
            idx += 1
    finally:
        cap.release()


def run_one_lens(model, video: Path, camera_name: str, cfg: YoloConfig,
                 start_sec: float, end_sec: float | None,
                 out_f,
                 overlay_dir: Path | None = None,
                 overlay_every: int = 0,
                 source_tag: str = "yolo",
                 all_classes: bool = False) -> int:
    """If all_classes=True, emit detections of every class (puts the class
    id in `source_tag`). Useful for diagnosing whether our --yolo-ball-class
    index matches what the model thinks is 'ball'."""
    n = 0
    total_hint = None
    if end_sec is not None:
        total_hint = max(1, int((end_sec - start_sec) * 30 / cfg.fps_sample))
    it = iterate_frames(video, cfg.fps_sample, start_sec, end_sec)
    if HAVE_TQDM:
        it = tqdm(it, total=total_hint, unit="fr", desc=camera_name,
                  dynamic_ncols=True)
    frames_since_overlay = 0
    for frame_idx, frame, t_sec in it:
        predict_kwargs = dict(
            imgsz=cfg.imgsz, conf=cfg.conf,
            verbose=False, device=cfg.device,
        )
        if not all_classes:
            predict_kwargs["classes"] = [cfg.ball_class]
        results = model.predict(frame, **predict_kwargs)
        r = results[0]
        if r.boxes is None or len(r.boxes) == 0:
            continue
        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        clss  = r.boxes.cls.cpu().numpy().astype(int) if r.boxes.cls is not None \
                else [cfg.ball_class] * len(boxes)
        frame_cands = []
        for bbox, conf, cl in zip(boxes, confs, clss):
            x1, y1, x2, y2 = [float(v) for v in bbox]
            # Size gate (only for ball class, and only when not --all-classes)
            if not all_classes and int(cl) == cfg.ball_class:
                w = x2 - x1; h = y2 - y1
                longer = max(w, h)
                if longer < cfg.min_bbox_px or longer > cfg.max_bbox_px:
                    continue
            rec = {
                "frame": int(frame_idx),
                "time_s": round(float(t_sec), 3),
                "camera": camera_name,
                "bbox": [round(x1, 3), round(y1, 3),
                         round(x2, 3), round(y2, 3)],
                "frame_bbox": [round(x1, 3), round(y1, 3),
                               round(x2, 3), round(y2, 3)],
                "confidence": round(float(conf), 4),
                "source": f"{source_tag}_cls{int(cl)}" if all_classes else source_tag,
                "class_id": int(cl),
            }
            out_f.write(json.dumps(rec) + "\n")
            frame_cands.append(rec)
            n += 1

        frames_since_overlay += 1
        if (overlay_dir is not None and overlay_every > 0
                and frames_since_overlay >= overlay_every and frame_cands):
            overlay_dir.mkdir(parents=True, exist_ok=True)
            canvas = frame.copy()
            for c in frame_cands:
                x1, y1, x2, y2 = [int(v) for v in c["bbox"]]
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                cv2.circle(canvas, (cx, cy), 30, (0, 255, 255), 2)
                cv2.putText(canvas, f"{c['confidence']:.2f}",
                            (x1, max(y1 - 5, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            fn = overlay_dir / f"{camera_name}_f{frame_idx:06d}.jpg"
            cv2.imwrite(str(fn), canvas, [cv2.IMWRITE_JPEG_QUALITY, 85])
            frames_since_overlay = 0
    return n


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--left",  type=Path,
                   default=Path("data/clips/full_match_left_und.mp4"))
    p.add_argument("--right", type=Path,
                   default=Path("data/clips/full_match_right_und.mp4"))
    p.add_argument("--output", type=Path,
                   default=Path("data/detections/ball.jsonl"))
    p.add_argument("--append", action="store_true",
                   help="append to output instead of overwriting")
    p.add_argument("--weights", type=Path, required=True,
                   help="YOLO weights .pt (COCO yolo11m.pt, Roboflow soccer, "
                        "or fine-tuned output from train_ball_yolo.py).")
    p.add_argument("--ball-class", type=int, default=32,
                   help="COCO=32 (sports ball); single-class custom=0")
    p.add_argument("--imgsz", type=int, default=2048)
    p.add_argument("--conf",  type=float, default=0.05)
    p.add_argument("--device", default=None,
                   help="mps|cuda|cpu. Default: ultralytics auto-pick.")
    p.add_argument("--fps-sample", type=int, default=5)
    p.add_argument("--min-bbox-px", type=float, default=3.0,
                   help="reject ball-class detections smaller than this "
                        "(default 3px; ignored with --all-classes)")
    p.add_argument("--max-bbox-px", type=float, default=40.0,
                   help="reject ball-class detections larger than this "
                        "(default 40px — kills scoreboard/logo false "
                        "positives when the model is trained on broadcast "
                        "footage where ball is 30-80+px). Ignored with "
                        "--all-classes.")
    p.add_argument("--start-sec", type=float, default=0.0)
    p.add_argument("--end-sec",   type=float, default=None)
    p.add_argument("--source-tag", default="yolo",
                   help="`source` field in ball.jsonl output (helps A/B).")
    p.add_argument("--overlay-dir",   type=Path, default=None)
    p.add_argument("--overlay-every", type=int,  default=30)
    p.add_argument("--all-classes",   action="store_true",
                   help="Diagnostic: don't filter by --yolo-ball-class; "
                        "emit every class so you can see which class_id is "
                        "actually the ball in this model's output.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("ultralytics not installed — pip install ultralytics")

    if not args.weights.exists():
        sys.exit(f"weights not found: {args.weights}")

    cfg = YoloConfig(
        weights=args.weights, ball_class=args.ball_class,
        imgsz=args.imgsz, conf=args.conf, device=args.device,
        fps_sample=args.fps_sample,
        min_bbox_px=args.min_bbox_px, max_bbox_px=args.max_bbox_px,
    )
    print(f"ball_detect_yolo.py")
    print(f"  weights : {cfg.weights}  (ball_class={cfg.ball_class})")
    print(f"  imgsz   : {cfg.imgsz}   conf ≥ {cfg.conf}")
    print(f"  device  : {cfg.device or 'auto'}")
    print(f"  fps_sample={cfg.fps_sample}   "
          f"window={args.start_sec:.1f}..{args.end_sec}")

    model = YOLO(str(args.weights))
    if args.all_classes and hasattr(model, "names"):
        print(f"  model classes: {model.names}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.append else "w"
    t0 = time.time()
    with open(args.output, mode) as out_f:
        n_top = run_one_lens(model, args.left, "top", cfg,
                             args.start_sec, args.end_sec, out_f,
                             overlay_dir=args.overlay_dir,
                             overlay_every=args.overlay_every,
                             source_tag=args.source_tag,
                             all_classes=args.all_classes)
        print(f"  top: {n_top} candidates")
        n_bot = run_one_lens(model, args.right, "bot", cfg,
                             args.start_sec, args.end_sec, out_f,
                             overlay_dir=args.overlay_dir,
                             overlay_every=args.overlay_every,
                             source_tag=args.source_tag,
                             all_classes=args.all_classes)
        print(f"  bot: {n_bot} candidates")
    print(f"DONE: {n_top + n_bot} candidates in {time.time()-t0:.1f}s → {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
