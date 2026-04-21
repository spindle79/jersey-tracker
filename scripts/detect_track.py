#!/usr/bin/env python3
"""
detect_track.py — player detection + tracking on a Veo dual-camera match video.

For each frame of the input video, this script:
  1. Splits the frame into top/bottom halves (the two camera feeds).
  2. Runs YOLO11 person detection on each half.
  3. Runs ByteTrack to assign persistent track IDs per camera.
  4. Writes one JSONL record per detection to the output file.
  5. Optionally renders an annotated preview video showing boxes + track IDs.

The two cameras are tracked independently (separate YOLO instances keep separate
tracker state). Bridging tracks across cameras (re-ID at midfield) will happen
in a later stage.

Usage:
    python scripts/detect_track.py --config config.yaml
    python scripts/detect_track.py --config config.yaml --preview   # also render annotated mp4
    python scripts/detect_track.py --input path/to/video.mp4 --layout dual --preview
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
import yaml
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

@dataclass
class Config:
    video_path: Path
    layout: str                 # "dual" or "single"
    model_name: str
    conf_threshold: float
    imgsz: int
    fps_sample: int
    tracker_cfg: str
    detections_path: Path
    preview_path: Path
    # Optional time-slice bounds. Used by the parallel orchestrator to process
    # a subrange of the source video. None/0 means "full video".
    start_sec: float = 0.0
    end_sec: float | None = None

    @classmethod
    def from_file(cls, path: Path, overrides: dict | None = None) -> "Config":
        with open(path) as f:
            raw = yaml.safe_load(f)
        o = overrides or {}
        return cls(
            video_path=Path(o.get("input") or raw["source"]["video"]),
            layout=o.get("layout") or raw["source"]["layout"],
            model_name=raw["detection"]["model"],
            conf_threshold=float(raw["detection"]["confidence_threshold"]),
            imgsz=int(raw["detection"]["imgsz"]),
            fps_sample=int(raw["detection"]["fps_sample"]),
            tracker_cfg=raw["tracking"]["tracker_cfg"],
            detections_path=Path(o.get("detections_output") or raw["output"]["detections_jsonl"]),
            preview_path=Path(raw["output"]["preview_video"]),
            start_sec=float(o.get("start_sec") or 0.0),
            end_sec=(float(o["end_sec"]) if o.get("end_sec") is not None else None),
        )


# ---------------------------------------------------------------------------
# Frame iterator
# ---------------------------------------------------------------------------

def iterate_frames(
    video_path: Path,
    sample_every: int = 1,
    start_sec: float = 0.0,
    end_sec: float | None = None,
) -> Iterator[tuple[int, np.ndarray, float]]:
    """Yield (frame_index, bgr_frame, timestamp_seconds) for every `sample_every`-th frame.

    `start_sec` / `end_sec` bound the yielded frames to a time window in the
    source video. The sampling offset is always measured against the global
    frame index, so two chunks processing overlapping time ranges will emit
    detections for the *same* global frame indices — a requirement for
    IoU-based track stitching at merge time.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if start_sec > 0:
        # POS_MSEC seek lands on the nearest keyframe <= requested time, so
        # the actual first-read frame may be a bit before start_sec. That's
        # fine — we filter against start_sec/end_sec on the read side below.
        cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000.0)
    # After the seek, CAP_PROP_POS_FRAMES is the index of the NEXT frame
    # cap.read() will return. Use that as our counter's starting value.
    idx = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            t_sec = idx / fps
            if end_sec is not None and t_sec > end_sec:
                return
            # Two-layer filter: skip frames that landed before start_sec due
            # to keyframe-alignment, AND use global-index sampling so chunks
            # with overlap produce the same sampled frames in the overlap zone.
            if t_sec >= start_sec and idx % sample_every == 0:
                yield idx, frame, t_sec
            idx += 1
    finally:
        cap.release()


def split_dual(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a 2048x2048 dual-camera frame into (top, bottom) halves."""
    h = frame.shape[0] // 2
    return frame[:h], frame[h:]


# ---------------------------------------------------------------------------
# Detection + tracking loop
# ---------------------------------------------------------------------------

# Draw parameters
TRACK_COLORS = [
    (0, 255, 0),    (255, 0, 0),    (0, 0, 255),    (255, 255, 0),
    (0, 255, 255),  (255, 0, 255),  (255, 128, 0),  (128, 0, 255),
    (255, 0, 128),  (0, 128, 255),
]


def color_for_track(track_id: int) -> tuple[int, int, int]:
    return TRACK_COLORS[int(track_id) % len(TRACK_COLORS)]


def draw_detections(
    canvas: np.ndarray,
    detections: list[dict],
    y_offset: int = 0,
    label_prefix: str = "",
) -> None:
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        y1 += y_offset
        y2 += y_offset
        color = color_for_track(det.get("track_id") or 0)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        tid = det.get("track_id")
        label = f"{label_prefix}#{tid}" if tid is not None else label_prefix
        if label:
            cv2.putText(canvas, label, (x1, max(y1 - 5, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def dry_run(cfg: Config, max_frames: int | None = None) -> None:
    """Iterate frames without running detection — validates I/O, layout, split."""
    if not cfg.video_path.exists():
        raise FileNotFoundError(f"Video not found: {cfg.video_path}")
    cap = cv2.VideoCapture(str(cfg.video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    print("[DRY RUN] environment + I/O check")
    print(f"  video : {cfg.video_path} ({width}x{height} @ {fps:.2f}fps, {total} frames)")
    print(f"  layout: {cfg.layout}")
    print(f"  sample: every {cfg.fps_sample} frames")

    n = 0
    first_shape = None
    for frame_idx, frame, t_sec in iterate_frames(cfg.video_path, sample_every=cfg.fps_sample):
        if first_shape is None:
            first_shape = frame.shape
            if cfg.layout == "dual":
                top, bot = split_dual(frame)
                print(f"  first frame: full={frame.shape}, top={top.shape}, bot={bot.shape}")
            else:
                print(f"  first frame: full={frame.shape}")
        n += 1
        if max_frames and n >= max_frames:
            break
    print(f"  processed {n} sampled frames — OK")


def run(cfg: Config, render_preview: bool = False, max_frames: int | None = None) -> None:
    # Heavy imports only once we're sure we have work to do
    from ultralytics import YOLO

    if not cfg.video_path.exists():
        raise FileNotFoundError(f"Video not found: {cfg.video_path}")

    # One detector per camera so each has its own tracker state
    model_paths = {
        "top": YOLO(cfg.model_name),
        "bot": YOLO(cfg.model_name),
    } if cfg.layout == "dual" else {"full": YOLO(cfg.model_name)}

    cap = cv2.VideoCapture(str(cfg.video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    # Compute the effective time window and total sampled frames for progress.
    window_start = cfg.start_sec
    window_end = cfg.end_sec if cfg.end_sec is not None else total_frames / fps
    window_frames = int(round((window_end - window_start) * fps))
    n_samples = max(1, window_frames // cfg.fps_sample)

    print(f"Input: {cfg.video_path}")
    print(f"  {width}x{height} @ {fps:.2f}fps, {total_frames} frames")
    print(f"  layout={cfg.layout}, model={cfg.model_name}, imgsz={cfg.imgsz}")
    print(f"  detecting every {cfg.fps_sample} frames (~{fps/cfg.fps_sample:.1f} fps effective)")
    if cfg.start_sec > 0 or cfg.end_sec is not None:
        end_str = f"{cfg.end_sec:.1f}s" if cfg.end_sec is not None else "end"
        print(f"  time window: {cfg.start_sec:.1f}s → {end_str} ({window_frames} frames, ~{n_samples} samples)")
    print(f"  detections → {cfg.detections_path}")

    cfg.detections_path.parent.mkdir(parents=True, exist_ok=True)
    preview_writer = None
    if render_preview:
        cfg.preview_path.parent.mkdir(parents=True, exist_ok=True)
        # Prefer h.264 (avc1) for native QuickTime/macOS playback + ~5x smaller
        # file size. Fall back to mp4v if the OpenCV build lacks h.264 encoding.
        fourcc = cv2.VideoWriter_fourcc(*"avc1")
        preview_writer = cv2.VideoWriter(
            str(cfg.preview_path), fourcc,
            fps / cfg.fps_sample, (width, height),
        )
        if not preview_writer.isOpened():
            print("[detect_track] avc1 writer failed to open, falling back to mp4v")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            preview_writer = cv2.VideoWriter(
                str(cfg.preview_path), fourcc,
                fps / cfg.fps_sample, (width, height),
            )
        if not preview_writer.isOpened():
            raise RuntimeError(f"Could not open preview writer: {cfg.preview_path}")

    # COCO class 0 is "person"
    person_class_id = 0

    detections_jsonl = open(cfg.detections_path, "w")
    start = time.time()
    n_detections = 0

    try:
        n_processed = 0
        for frame_idx, frame, t_sec in tqdm(
            iterate_frames(
                cfg.video_path,
                sample_every=cfg.fps_sample,
                start_sec=cfg.start_sec,
                end_sec=cfg.end_sec,
            ),
            total=min(n_samples, max_frames) if max_frames else n_samples,
            unit="frame",
        ):
            if max_frames and n_processed >= max_frames:
                break
            n_processed += 1
            if cfg.layout == "dual":
                top, bot = split_dual(frame)
                halves = {"top": (top, 0), "bot": (bot, top.shape[0])}
            else:
                halves = {"full": (frame, 0)}

            frame_detections: list[dict] = []

            for cam_name, (img, y_off) in halves.items():
                result = model_paths[cam_name].track(
                    img,
                    imgsz=cfg.imgsz,
                    conf=cfg.conf_threshold,
                    classes=[person_class_id],
                    persist=True,
                    tracker=cfg.tracker_cfg,
                    # NOTE: tried half=True for fp16 on MPS (~25-40% expected
                    # speedup) but it hung the first inference on this setup.
                    # Some MPS ops in YOLO26 don't have fp16 kernels and
                    # can't CPU-fallback cleanly. Keep fp32.
                    verbose=False,
                )[0]

                if result.boxes is None or len(result.boxes) == 0:
                    continue

                boxes = result.boxes.xyxy.cpu().numpy()
                confs = result.boxes.conf.cpu().numpy()
                tids = (
                    result.boxes.id.cpu().numpy().astype(int)
                    if result.boxes.id is not None else [None] * len(boxes)
                )

                for bbox, conf, tid in zip(boxes, confs, tids):
                    x1, y1, x2, y2 = [float(v) for v in bbox]
                    det = {
                        "frame": int(frame_idx),
                        "time_s": round(float(t_sec), 3),
                        "camera": cam_name,
                        "track_id": int(tid) if tid is not None else None,
                        # bbox is in camera-local coordinates
                        "bbox": [x1, y1, x2, y2],
                        # frame_bbox is in full-frame coordinates
                        "frame_bbox": [x1, y1 + y_off, x2, y2 + y_off],
                        "confidence": round(float(conf), 4),
                    }
                    detections_jsonl.write(json.dumps(det) + "\n")
                    frame_detections.append(det)
                    n_detections += 1

            if preview_writer is not None:
                canvas = frame.copy()
                # Re-draw detections in full-frame coords with per-camera prefix
                for det in frame_detections:
                    x1, y1, x2, y2 = [int(v) for v in det["frame_bbox"]]
                    color = color_for_track(det.get("track_id") or 0)
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
                    tid = det.get("track_id")
                    prefix = det["camera"][0].upper()  # "T" or "B"
                    label = f"{prefix}#{tid}" if tid is not None else prefix
                    cv2.putText(canvas, label, (x1, max(y1 - 5, 15)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                # Divider line between camera halves
                if cfg.layout == "dual":
                    cv2.line(canvas, (0, height // 2), (width, height // 2),
                             (200, 200, 200), 1)
                preview_writer.write(canvas)

    finally:
        detections_jsonl.close()
        if preview_writer is not None:
            preview_writer.release()

    elapsed = time.time() - start
    print(f"\nDone in {elapsed:.1f}s")
    print(f"  detections written : {n_detections}")
    print(f"  jsonl              : {cfg.detections_path}")
    if render_preview:
        print(f"  annotated preview  : {cfg.preview_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--config", type=Path, default=Path("config.yaml"),
                   help="path to YAML config (default: config.yaml)")
    p.add_argument("--input", type=Path,
                   help="override source.video from config")
    p.add_argument("--layout", choices=["dual", "single"],
                   help="override source.layout from config")
    p.add_argument("--model", type=str,
                   help="override detection.model (e.g. yolo11n.pt, yolo11m.pt)")
    p.add_argument("--imgsz", type=int,
                   help="override detection.imgsz")
    p.add_argument("--fps-sample", type=int, dest="fps_sample",
                   help="override detection.fps_sample (process every Nth frame)")
    p.add_argument("--max-frames", type=int, default=None,
                   help="stop after processing this many sampled frames (for quick tests)")
    p.add_argument("--start-sec", type=float, default=None,
                   help="start processing at this timestamp in seconds (for chunked parallel runs)")
    p.add_argument("--end-sec", type=float, default=None,
                   help="stop processing at this timestamp in seconds (for chunked parallel runs)")
    p.add_argument("--detections-output", type=Path, default=None,
                   help="override output.detections_jsonl (used by parallel orchestrator "
                        "so each chunk writes to its own file)")
    p.add_argument("--preview", action="store_true",
                   help="also render an annotated preview mp4")
    p.add_argument("--dry-run", action="store_true",
                   help="skip model loading; just iterate frames and verify I/O")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    overrides = {}
    if args.input:
        overrides["input"] = args.input
    if args.layout:
        overrides["layout"] = args.layout
    if args.start_sec is not None:
        overrides["start_sec"] = args.start_sec
    if args.end_sec is not None:
        overrides["end_sec"] = args.end_sec
    if args.detections_output is not None:
        overrides["detections_output"] = str(args.detections_output)
    cfg = Config.from_file(args.config, overrides=overrides)

    # Apply optional CLI-level overrides
    if args.model:
        cfg.model_name = args.model
    if args.imgsz:
        cfg.imgsz = args.imgsz
    if args.fps_sample:
        cfg.fps_sample = args.fps_sample

    if args.dry_run:
        dry_run(cfg, max_frames=args.max_frames)
    else:
        run(cfg, render_preview=args.preview, max_frames=args.max_frames)
    return 0


if __name__ == "__main__":
    sys.exit(main())
