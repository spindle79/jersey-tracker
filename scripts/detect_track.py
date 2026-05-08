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
    layout: str                 # "dual" | "single" | "per_lens"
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
    # Ball detection knobs (populated only when --with-ball is passed;
    # otherwise these stay at their defaults and ball writing is inert).
    with_ball: bool = False
    ball_class_id: int = 32
    ball_conf_threshold: float = 0.15
    ball_path: Path = Path("data/detections/ball.jsonl")
    # Per-lens 4K layout: two separate video files, one per physical lens.
    # video_path above is the LEFT lens; video_path_right is the RIGHT lens.
    # Detections from the left file are tagged camera="top", right → "bot",
    # matching the existing stacked-layout convention downstream so project_to_pitch
    # and the homography lookups work unchanged.
    video_path_right: Path | None = None

    @classmethod
    def from_file(cls, path: Path, overrides: dict | None = None) -> "Config":
        with open(path) as f:
            raw = yaml.safe_load(f)
        o = overrides or {}
        ball_cfg = raw.get("ball_detection") or {}
        source = raw.get("source", {})
        # Primary video: explicit override > config.source.video_left > config.source.video
        primary_video = (
            o.get("input")
            or source.get("video_left")
            or source["video"]
        )
        right_video = (
            o.get("input_right")
            or source.get("video_right")
        )
        return cls(
            video_path=Path(primary_video),
            layout=o.get("layout") or source["layout"],
            model_name=raw["detection"]["model"],
            conf_threshold=float(raw["detection"]["confidence_threshold"]),
            imgsz=int(raw["detection"]["imgsz"]),
            fps_sample=int(raw["detection"]["fps_sample"]),
            tracker_cfg=raw["tracking"]["tracker_cfg"],
            detections_path=Path(o.get("detections_output") or raw["output"]["detections_jsonl"]),
            preview_path=Path(raw["output"]["preview_video"]),
            start_sec=float(o.get("start_sec") or 0.0),
            end_sec=(float(o["end_sec"]) if o.get("end_sec") is not None else None),
            with_ball=bool(o.get("with_ball") or False),
            ball_class_id=int(ball_cfg.get("class_id", 32)),
            ball_conf_threshold=float(ball_cfg.get("confidence_threshold", 0.15)),
            ball_path=Path(
                o.get("ball_output")
                or raw.get("output", {}).get("ball_jsonl", "data/detections/ball.jsonl")
            ),
            video_path_right=Path(right_video) if right_video else None,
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


def iterate_frames_per_lens(
    video_left: Path,
    video_right: Path,
    sample_every: int = 1,
    start_sec: float = 0.0,
    end_sec: float | None = None,
) -> Iterator[tuple[int, np.ndarray, np.ndarray, float]]:
    """Yield (frame_index, left_bgr, right_bgr, t_s) for the per-lens layout.

    Two independent VideoCapture streams, read in lockstep. Frame indices are
    driven by the LEFT lens; if the right lens falls behind (different key-
    frame cadence after seek) we advance it until indices match. In the Veo
    export the two lenses are frame-locked (same sensor, same clock) so in
    practice they stay aligned without correction — the re-sync is defensive.
    """
    cap_L = cv2.VideoCapture(str(video_left))
    cap_R = cv2.VideoCapture(str(video_right))
    if not cap_L.isOpened():
        raise RuntimeError(f"Could not open {video_left}")
    if not cap_R.isOpened():
        raise RuntimeError(f"Could not open {video_right}")

    fps_L = cap_L.get(cv2.CAP_PROP_FPS) or 30.0
    fps_R = cap_R.get(cv2.CAP_PROP_FPS) or 30.0
    if abs(fps_L - fps_R) > 0.01:
        print(f"[per_lens] WARN: fps mismatch L={fps_L:.3f} R={fps_R:.3f}; using L")
    fps = fps_L

    if start_sec > 0:
        cap_L.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000.0)
        cap_R.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000.0)
    idx_L = int(round(cap_L.get(cv2.CAP_PROP_POS_FRAMES)))
    idx_R = int(round(cap_R.get(cv2.CAP_PROP_POS_FRAMES)))
    idx = max(idx_L, idx_R)
    try:
        while True:
            ok_L, f_L = cap_L.read()
            ok_R, f_R = cap_R.read()
            if not (ok_L and ok_R):
                return
            t = idx / fps
            if end_sec is not None and t > end_sec:
                return
            if t >= start_sec and idx % sample_every == 0:
                yield idx, f_L, f_R, t
            idx += 1
    finally:
        cap_L.release()
        cap_R.release()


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
    if cfg.layout == "per_lens":
        rp = cfg.video_path_right
        print(f"  right : {rp}  (per_lens)")
    print(f"  layout: {cfg.layout}")
    print(f"  sample: every {cfg.fps_sample} frames")

    n = 0
    first_shape = None
    if cfg.layout == "per_lens":
        if cfg.video_path_right is None or not cfg.video_path_right.exists():
            raise FileNotFoundError(
                f"per_lens requires video_path_right; got {cfg.video_path_right}"
            )
        for frame_idx, f_L, f_R, t_sec in iterate_frames_per_lens(
            cfg.video_path, cfg.video_path_right, sample_every=cfg.fps_sample
        ):
            if first_shape is None:
                first_shape = (f_L.shape, f_R.shape)
                print(f"  first frame: L={f_L.shape}, R={f_R.shape}")
            n += 1
            if max_frames and n >= max_frames:
                break
    else:
        for frame_idx, frame, t_sec in iterate_frames(
            cfg.video_path, sample_every=cfg.fps_sample
        ):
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
    if cfg.layout in ("dual", "per_lens"):
        model_paths = {
            "top": YOLO(cfg.model_name),
            "bot": YOLO(cfg.model_name),
        }
    else:
        model_paths = {"full": YOLO(cfg.model_name)}

    # Probe dimensions against the LEFT/primary video.  For per_lens we
    # also sanity-check the right lens.
    cap = cv2.VideoCapture(str(cfg.video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if cfg.layout == "per_lens":
        if cfg.video_path_right is None or not cfg.video_path_right.exists():
            raise RuntimeError(
                "per_lens layout requires video_path_right "
                "(set source.video_right in config.yaml or pass --input-right)"
            )
        cap_r = cv2.VideoCapture(str(cfg.video_path_right))
        wr = int(cap_r.get(cv2.CAP_PROP_FRAME_WIDTH))
        hr = int(cap_r.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap_r.release()
        if (wr, hr) != (width, height):
            print(f"[per_lens] WARN: right lens dims {wr}x{hr} differ from left {width}x{height}")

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
        # For per_lens the preview is the two lenses stacked vertically (L over R)
        # so a single mp4 shows both detectors' output. For stacked dual / single
        # we keep the source frame size.
        if cfg.layout == "per_lens":
            prev_w, prev_h = width, height * 2
        else:
            prev_w, prev_h = width, height
        # Prefer h.264 (avc1) for native QuickTime/macOS playback + ~5x smaller
        # file size. Fall back to mp4v if the OpenCV build lacks h.264 encoding.
        fourcc = cv2.VideoWriter_fourcc(*"avc1")
        preview_writer = cv2.VideoWriter(
            str(cfg.preview_path), fourcc,
            fps / cfg.fps_sample, (prev_w, prev_h),
        )
        if not preview_writer.isOpened():
            print("[detect_track] avc1 writer failed to open, falling back to mp4v")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            preview_writer = cv2.VideoWriter(
                str(cfg.preview_path), fourcc,
                fps / cfg.fps_sample, (prev_w, prev_h),
            )
        if not preview_writer.isOpened():
            raise RuntimeError(f"Could not open preview writer: {cfg.preview_path}")

    # COCO class 0 is "person"
    person_class_id = 0
    # Build the YOLO `classes=` filter once. When --with-ball is set we ask
    # the single .track() call to return both person + sports-ball boxes, then
    # split the results by class on the way out. ByteTrack state is shared
    # across classes, which is fine — track IDs are unique per detection
    # regardless of class, and we only persist IDs for person boxes.
    yolo_classes = [person_class_id]
    if cfg.with_ball:
        yolo_classes.append(cfg.ball_class_id)
        # YOLO applies a single confidence threshold across all classes. Use
        # the lower of person/ball thresholds and let per-class filtering
        # happen downstream — otherwise we'd throw away real ball detections
        # that fall below the person threshold.
        yolo_conf = min(cfg.conf_threshold, cfg.ball_conf_threshold)
    else:
        yolo_conf = cfg.conf_threshold

    detections_jsonl = open(cfg.detections_path, "w")
    ball_jsonl = None
    if cfg.with_ball:
        cfg.ball_path.parent.mkdir(parents=True, exist_ok=True)
        ball_jsonl = open(cfg.ball_path, "w")
    start = time.time()
    n_detections = 0
    n_ball_detections = 0

    try:
        n_processed = 0
        # Per-lens: zip two decoders in lockstep. Everything downstream reads
        # the same `halves` dict as the stacked-dual path below.
        if cfg.layout == "per_lens":
            frame_iter: Iterator = iterate_frames_per_lens(
                cfg.video_path, cfg.video_path_right,
                sample_every=cfg.fps_sample,
                start_sec=cfg.start_sec, end_sec=cfg.end_sec,
            )
            # Synthesize a `frame` (unused outside preview) by concat when needed.
        else:
            frame_iter = iterate_frames(
                cfg.video_path,
                sample_every=cfg.fps_sample,
                start_sec=cfg.start_sec,
                end_sec=cfg.end_sec,
            )

        for item in tqdm(
            frame_iter,
            total=min(n_samples, max_frames) if max_frames else n_samples,
            unit="frame",
        ):
            if cfg.layout == "per_lens":
                frame_idx, frame_L, frame_R, t_sec = item
                # For preview we stack left-above-right so both lenses are visible
                # in one mp4 — not the stitched pano, just a debug strip.
                frame = np.concatenate([frame_L, frame_R], axis=0) if render_preview else None
                halves = {"top": (frame_L, 0), "bot": (frame_R, 0)}
            else:
                frame_idx, frame, t_sec = item
                if cfg.layout == "dual":
                    top, bot = split_dual(frame)
                    halves = {"top": (top, 0), "bot": (bot, top.shape[0])}
                else:
                    halves = {"full": (frame, 0)}

            if max_frames and n_processed >= max_frames:
                break
            n_processed += 1

            frame_detections: list[dict] = []
            frame_ball_detections: list[dict] = []

            for cam_name, (img, y_off) in halves.items():
                result = model_paths[cam_name].track(
                    img,
                    imgsz=cfg.imgsz,
                    conf=yolo_conf,
                    classes=yolo_classes,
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
                clss = (
                    result.boxes.cls.cpu().numpy().astype(int)
                    if result.boxes.cls is not None
                    else np.full(len(boxes), person_class_id, dtype=int)
                )
                tids = (
                    result.boxes.id.cpu().numpy().astype(int)
                    if result.boxes.id is not None else [None] * len(boxes)
                )

                for bbox, conf, cls, tid in zip(boxes, confs, clss, tids):
                    x1, y1, x2, y2 = [float(v) for v in bbox]

                    if cls == person_class_id:
                        # Re-apply the person-specific confidence threshold
                        # in case yolo_conf was lowered to admit balls.
                        if float(conf) < cfg.conf_threshold:
                            continue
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
                    elif cfg.with_ball and cls == cfg.ball_class_id:
                        if float(conf) < cfg.ball_conf_threshold:
                            continue
                        ball_det = {
                            "frame": int(frame_idx),
                            "time_s": round(float(t_sec), 3),
                            "camera": cam_name,
                            "bbox": [x1, y1, x2, y2],
                            "frame_bbox": [x1, y1 + y_off, x2, y2 + y_off],
                            "confidence": round(float(conf), 4),
                            "source": "yolo26",
                        }
                        ball_jsonl.write(json.dumps(ball_det) + "\n")
                        frame_ball_detections.append(ball_det)
                        n_ball_detections += 1
                    # else: ignore — YOLO shouldn't return other classes since
                    # we passed classes=, but defensive check doesn't hurt.

            if preview_writer is not None:
                canvas = frame.copy()
                # For per_lens the frame_bbox is camera-local (no stacking offset)
                # but the preview canvas concatenates left-over-right, so we need
                # to add the lens height to "bot" detections when drawing.
                preview_y_off = {"top": 0, "bot": height, "full": 0} \
                    if cfg.layout == "per_lens" \
                    else {"top": 0, "bot": 0, "full": 0}
                # Re-draw detections in full-frame coords with per-camera prefix
                for det in frame_detections:
                    extra = preview_y_off.get(det["camera"], 0)
                    x1, y1, x2, y2 = [int(v) for v in det["frame_bbox"]]
                    y1 += extra; y2 += extra
                    color = color_for_track(det.get("track_id") or 0)
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
                    tid = det.get("track_id")
                    prefix = det["camera"][0].upper()  # "T" or "B"
                    label = f"{prefix}#{tid}" if tid is not None else prefix
                    cv2.putText(canvas, label, (x1, max(y1 - 5, 15)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                # Ball: distinct yellow circle + label so it's obvious in preview.
                for ball in frame_ball_detections:
                    extra = preview_y_off.get(ball["camera"], 0)
                    x1, y1, x2, y2 = [int(v) for v in ball["frame_bbox"]]
                    y1 += extra; y2 += extra
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    r = max(8, (x2 - x1) // 2 + 4)
                    cv2.circle(canvas, (cx, cy), r, (0, 255, 255), 2)
                    cv2.putText(canvas, "ball", (x1, max(y1 - 5, 15)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                # Divider line between camera halves (stacked dual or per_lens preview)
                if cfg.layout in ("dual", "per_lens"):
                    div_y = height // 2 if cfg.layout == "dual" else height
                    div_w = width
                    cv2.line(canvas, (0, div_y), (div_w, div_y),
                             (200, 200, 200), 1)
                preview_writer.write(canvas)

    finally:
        detections_jsonl.close()
        if ball_jsonl is not None:
            ball_jsonl.close()
        if preview_writer is not None:
            preview_writer.release()

    elapsed = time.time() - start
    print(f"\nDone in {elapsed:.1f}s")
    print(f"  detections written : {n_detections}")
    print(f"  jsonl              : {cfg.detections_path}")
    if cfg.with_ball:
        print(f"  ball detections    : {n_ball_detections}")
        print(f"  ball jsonl         : {cfg.ball_path}")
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
                   help="override source.video from config "
                        "(or source.video_left in per_lens layout)")
    p.add_argument("--input-right", type=Path, dest="input_right",
                   help="RIGHT-lens video; required when --layout=per_lens")
    p.add_argument("--layout", choices=["dual", "single", "per_lens"],
                   help="override source.layout from config. "
                        "`per_lens` = two 4K lens mp4s read in parallel.")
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
    p.add_argument("--with-ball", action="store_true", dest="with_ball",
                   help="also detect COCO class 32 (sports ball); writes a separate "
                        "ball.jsonl alongside detections.jsonl (Stage B)")
    p.add_argument("--ball-output", type=Path, default=None,
                   help="override output.ball_jsonl (used when --with-ball is set "
                        "and each chunk needs its own ball file)")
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
    if args.input_right:
        overrides["input_right"] = args.input_right
    if args.layout:
        overrides["layout"] = args.layout
    if args.start_sec is not None:
        overrides["start_sec"] = args.start_sec
    if args.end_sec is not None:
        overrides["end_sec"] = args.end_sec
    if args.detections_output is not None:
        overrides["detections_output"] = str(args.detections_output)
    if args.with_ball:
        overrides["with_ball"] = True
    if args.ball_output is not None:
        overrides["ball_output"] = str(args.ball_output)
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
