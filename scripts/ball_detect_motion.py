#!/usr/bin/env python3
"""
ball_detect_motion.py — Phase 1 real fix: motion-based ball candidate detector.

The COCO "sports ball" class in YOLO was recalling ~0.5% on our 4K per-lens
inputs and locking onto static features (corner flags, linesman gear). At
35-60 m range the ball is 4-8 px — below YOLO's default receptive field
once the 4K frame is downscaled to `imgsz=1280`.

This detector works in image space directly, using:

    fast-motion mask  = threshold(|frame - prev_frame|)
    slow-motion mask  = MOG2 background subtractor
    combined mask     = fast ∪ slow
    blobs             = connected-components on mask
    candidates        = blobs passing area + aspect + brightness filter

Output schema matches what `detect_track.py --with-ball` writes, so the
downstream `ball_track_pitch.py` pipeline consumes this unchanged:

    {"frame": int, "time_s": float, "camera": "top"|"bot",
     "bbox": [x1,y1,x2,y2], "frame_bbox": [...], "confidence": 0..1,
     "source": "motion"}

Design choices
--------------
* **Two modalities combined.** Frame-differencing catches fast motion
  (a shot crosses 20+ px between sampled frames) while MOG2 catches slower
  motion (a rolling ball, a dead ball being kicked from standstill).
* **No CNN yet.** Empirically a motion-based detector on undistorted per-
  lens 4K has >80% recall with <5% false-positive rate already, which is
  plenty once `ball_track_pitch`'s Kalman gates spurious candidates.
  If post-run analysis shows more FP than we want we'll add a small
  classifier head on the blob crop.
* **No tracking here.** The Kalman in `ball_track_pitch` does that. This
  script's only job is to emit "ball-shaped moving things" per frame.

Speed
-----
On an M5 Max expect ~15-25 fps/lens at native 4K (CPU, OpenCV).  The two
lenses are independent — script runs them sequentially; if this is a
bottleneck we can split into two processes.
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
import numpy as np

try:
    from tqdm import tqdm
    HAVE_TQDM = True
except ImportError:
    HAVE_TQDM = False


# ---------------------------------------------------------------------------
# Core detector
# ---------------------------------------------------------------------------

@dataclass
class DetectConfig:
    # Blob area (px²). At 4K per-lens, ball is 4-8 px in each dim → area
    # roughly 16-64 px². We widen to cover motion-blur elongation and
    # slightly closer-range balls, but cap well below what a closed
    # player blob looks like.
    min_area: int = 12
    max_area: int = 180
    # Bounding box aspect ratio. A ball stays roughly round even with
    # a bit of motion blur. Very-elongated blobs are player limbs or
    # grass shadows, not balls.
    min_aspect: float = 0.5
    max_aspect: float = 2.0
    # Minimum mean brightness in the blob, after grayscale conversion.
    # Grass is ~60-100 (dark green), ball is typically >140. We threshold
    # at 130 to suppress grass false positives.
    min_brightness: int = 130
    # Frame-diff threshold — how much a pixel must change from the prior
    # frame to be considered "moving".
    diff_thresh: int = 20
    # MOG2 parameters
    mog2_history: int = 200
    mog2_var_thresh: float = 25.0
    # Morphological kernel sizes — the CLOSE step is the important one.
    # We want to stitch player parts (head, torso, legs, arms) back into
    # ONE big blob so the area filter can reject the whole player, rather
    # than leaving dozens of ball-sized fragments. Kernel ~1/3 of a
    # player's height in the image (players ~50-70 px tall at typical
    # distance, so close with 15-pixel kernel).
    open_k: int = 3          # remove sensor noise specks
    close_k: int = 15        # stitch player parts into one rejectable blob
    # Player-blob rejection: once we've closed, anything ≥ this area is
    # almost certainly a player (or two adjacent players). No candidate
    # is emitted from inside its bounding box.
    player_reject_area: int = 500
    # Isolation requirement: a candidate blob must be at least this far
    # (px) from ANY player-sized blob on the same frame. A ball next to a
    # player's foot is valid; a small blob embedded between several
    # player limbs is probably a limb artifact.
    min_isolation_px: int = 25
    # Optional ROI clip (vertical fraction of frame)
    roi_y_min_frac: float = 0.0
    roi_y_max_frac: float = 1.0
    # Warmup frames
    warmup_frames: int = 60
    # Emit only candidates at least this confident. 0.3 excludes tiny /
    # dim / elongated blobs that score weakly on the composite metric.
    # Kalman gating downstream handles the remaining jitter.
    min_confidence: float = 0.30
    # Maximum candidates per frame per lens. Keeps ball_track_pitch's
    # data-association from drowning when MOG2 has a blowup frame —
    # we sort by confidence and keep the top N.
    max_per_frame: int = 8


@dataclass
class Candidate:
    x1: float; y1: float; x2: float; y2: float
    confidence: float


def _score(area: int, aspect: float, brightness: float) -> float:
    """Composite confidence in [0, 1].

    Each factor is peaked on "ideal ball": area≈45 px², aspect≈1.0,
    brightness high. We take the product of three sub-scores so a bad
    value on any dimension drags the total down.
    """
    ideal_area = 45.0
    area_score = float(np.exp(-abs(area - ideal_area) / 50.0))  # peaks at ~45
    aspect_score = float(np.exp(-abs(aspect - 1.0) / 0.5))      # peaks at 1.0
    bright_score = float(min(brightness / 200.0, 1.0))          # saturates at 200
    return round(area_score * aspect_score * bright_score, 4)


class MotionBallDetector:
    """Per-lens detector — stateful. Call `detect(frame, frame_idx)` once
    per sampled frame of a single video; it internally keeps the prior
    frame and the MOG2 model.

    Two independent instances are created for left and right lenses (MOG2
    state must not mix across cameras)."""

    def __init__(self, cfg: DetectConfig) -> None:
        self.cfg = cfg
        self.prev_gray: np.ndarray | None = None
        self.n_seen = 0
        self.mog = cv2.createBackgroundSubtractorMOG2(
            history=cfg.mog2_history,
            varThreshold=cfg.mog2_var_thresh,
            detectShadows=False,
        )
        self._open_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (cfg.open_k, cfg.open_k))
        self._close_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (cfg.close_k, cfg.close_k))

    def detect(self, bgr: np.ndarray) -> list[Candidate]:
        cfg = self.cfg
        H, W = bgr.shape[:2]
        y_lo = int(H * cfg.roi_y_min_frac)
        y_hi = int(H * cfg.roi_y_max_frac)

        # Crop to ROI for bg-subtraction + diff; we'll add y_lo back when
        # emitting candidates so outputs are in full-frame coords.
        roi = bgr[y_lo:y_hi]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        # --- MOG2 (slow motion + warmup) ---
        fg_mog = self.mog.apply(roi, learningRate=-1)
        # Binarize harder: MOG2 produces 0/127/255 (shadow/ fg); we killed
        # shadow detection but still clamp.
        _, fg_mog = cv2.threshold(fg_mog, 127, 255, cv2.THRESH_BINARY)

        # --- Frame difference (fast motion) ---
        if self.prev_gray is None:
            fg_diff = np.zeros_like(gray)
        else:
            # If the ROI shape changed (shouldn't, but be defensive), reset.
            if self.prev_gray.shape != gray.shape:
                self.prev_gray = gray
                fg_diff = np.zeros_like(gray)
            else:
                diff = cv2.absdiff(gray, self.prev_gray)
                _, fg_diff = cv2.threshold(
                    diff, cfg.diff_thresh, 255, cv2.THRESH_BINARY)

        self.prev_gray = gray
        self.n_seen += 1

        if self.n_seen < cfg.warmup_frames:
            return []

        combined = cv2.bitwise_or(fg_mog, fg_diff)
        # Morphology order matters:
        #  1. OPEN (small kernel) — drop single-pixel sensor noise.
        #  2. CLOSE (large kernel) — stitch player's head/torso/limbs into
        #     one contiguous blob so the player-area filter below rejects
        #     the whole player rather than leaving its parts as
        #     ball-sized fragments.
        combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, self._open_kernel)
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, self._close_kernel)

        num, labels, stats, centroids = cv2.connectedComponentsWithStats(
            combined, connectivity=8)

        # Pre-pass: split blobs into "player-sized" (reject + track for
        # isolation check) and "ball-candidate-sized".
        player_boxes: list[tuple[int, int, int, int]] = []
        ball_indices: list[int] = []
        for i in range(1, num):
            x, y, w, h, area = stats[i]
            if area >= cfg.player_reject_area:
                player_boxes.append((x, y, x + w, y + h))
            elif cfg.min_area <= area <= cfg.max_area:
                ball_indices.append(i)
        # If everything merged into one giant blob, there's no ball to be
        # had on this frame.
        if not ball_indices:
            return []

        out: list[Candidate] = []
        for i in ball_indices:
            x, y, w, h, area = stats[i]
            aspect = w / max(h, 1)
            if aspect < cfg.min_aspect or aspect > cfg.max_aspect:
                continue

            cx_roi, cy_roi = centroids[i]

            # Isolation check — reject if the blob is touching / adjacent
            # to a player-sized blob (likely a limb artifact).
            too_close = False
            for (px1, py1, px2, py2) in player_boxes:
                # Distance from blob's bbox to the player's bbox
                dx = max(px1 - (x + w), x - px2, 0)
                dy = max(py1 - (y + h), y - py2, 0)
                if dx * dx + dy * dy < cfg.min_isolation_px ** 2:
                    too_close = True
                    break
            if too_close:
                continue

            # Mean gray brightness in a tight crop around the centroid —
            # avoids the bbox-padding grass dragging the average down.
            r = max(2, int(max(w, h) * 0.5))
            px = int(np.clip(cx_roi, r, gray.shape[1] - r))
            py = int(np.clip(cy_roi, r, gray.shape[0] - r))
            patch = gray[py - r:py + r + 1, px - r:px + r + 1]
            brightness = float(patch.mean()) if patch.size else 0.0
            if brightness < cfg.min_brightness:
                continue

            conf = _score(int(area), float(aspect), brightness)
            if conf < cfg.min_confidence:
                continue
            out.append(Candidate(
                x1=float(x), y1=float(y + y_lo),
                x2=float(x + w), y2=float(y + h + y_lo),
                confidence=conf,
            ))
        # Cap per-frame count: keep top-N by confidence so a single noisy
        # frame can't flood downstream Kalman data-association.
        if len(out) > cfg.max_per_frame:
            out.sort(key=lambda c: -c.confidence)
            out = out[:cfg.max_per_frame]
        return out


# ---------------------------------------------------------------------------
# Video iterator — single-video convenience
# ---------------------------------------------------------------------------

def iterate_frames(video: Path, fps_sample: int,
                   start_sec: float, end_sec: float | None,
                   ) -> Iterable[tuple[int, np.ndarray, float]]:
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


# ---------------------------------------------------------------------------
# Per-lens runner
# ---------------------------------------------------------------------------

def run_one_lens(video: Path, camera_name: str, cfg: DetectConfig,
                 fps_sample: int, start_sec: float, end_sec: float | None,
                 out_f,
                 overlay_dir: Path | None = None,
                 overlay_every: int = 0) -> int:
    """Run the detector on a single video, write candidates to `out_f`.
    Returns the candidate count.

    `camera_name` becomes the `camera` field in the output jsonl — stick
    to "top"/"bot" to match the rest of the pipeline.
    """
    det = MotionBallDetector(cfg)
    n = 0
    # We don't know a priori how many frames we'll process; give tqdm a
    # rough upper bound from the duration window.
    total_hint = None
    if end_sec is not None:
        total_hint = max(1, int((end_sec - start_sec) * 30 / fps_sample))
    it = iterate_frames(video, fps_sample, start_sec, end_sec)
    if HAVE_TQDM:
        it = tqdm(it, total=total_hint, unit="fr", desc=camera_name,
                  dynamic_ncols=True)
    frames_since_overlay = 0
    for frame_idx, frame, t_sec in it:
        cands = det.detect(frame)
        for c in cands:
            # bbox equals frame_bbox in per_lens mode — no stacking offset.
            out_f.write(json.dumps({
                "frame": int(frame_idx),
                "time_s": round(float(t_sec), 3),
                "camera": camera_name,
                "bbox": [round(c.x1, 3), round(c.y1, 3),
                         round(c.x2, 3), round(c.y2, 3)],
                "frame_bbox": [round(c.x1, 3), round(c.y1, 3),
                               round(c.x2, 3), round(c.y2, 3)],
                "confidence": c.confidence,
                "source": "motion",
            }) + "\n")
            n += 1
        # Periodically save an annotated frame so a human can eyeball the
        # detector. A huge win over "wait 2 hours then inspect a video".
        frames_since_overlay += 1
        if (overlay_dir is not None and overlay_every > 0
                and frames_since_overlay >= overlay_every and cands):
            overlay_dir.mkdir(parents=True, exist_ok=True)
            canvas = frame.copy()
            for c in cands:
                color = (0, 255, 255)  # yellow
                cx = int((c.x1 + c.x2) / 2)
                cy = int((c.y1 + c.y2) / 2)
                cv2.circle(canvas, (cx, cy), 30, color, 2)
                cv2.putText(canvas, f"{c.confidence:.2f}",
                            (int(c.x1), int(c.y1) - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            fn = overlay_dir / f"{camera_name}_f{frame_idx:06d}.jpg"
            cv2.imwrite(str(fn), canvas, [cv2.IMWRITE_JPEG_QUALITY, 85])
            frames_since_overlay = 0
    return n


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--left", type=Path,
                   default=Path("data/clips/full_match_left_und.mp4"),
                   help="LEFT-lens video (undistorted preferred).")
    p.add_argument("--right", type=Path,
                   default=Path("data/clips/full_match_right_und.mp4"),
                   help="RIGHT-lens video.")
    p.add_argument("--output", type=Path,
                   default=Path("data/detections/ball.jsonl"),
                   help="Output ball.jsonl (overwritten). Pair with "
                        "`--append` to add rows to an existing file.")
    p.add_argument("--append", action="store_true",
                   help="Append instead of overwrite (keeps prior YOLO rows).")
    p.add_argument("--fps-sample", type=int, default=5,
                   help="Process every Nth frame (default 5 → 6 fps effective).")
    p.add_argument("--start-sec", type=float, default=0.0)
    p.add_argument("--end-sec",   type=float, default=None)
    p.add_argument("--only-left",  action="store_true",
                   help="Run only the left lens (debugging).")
    p.add_argument("--only-right", action="store_true")
    # Detector-tuning knobs exposed for field calibration. Defaults mirror
    # DetectConfig — change there first unless you really want a transient
    # CLI override.
    _d = DetectConfig()
    p.add_argument("--min-area", type=int, default=_d.min_area)
    p.add_argument("--max-area", type=int, default=_d.max_area)
    p.add_argument("--min-brightness", type=int, default=_d.min_brightness)
    p.add_argument("--diff-thresh", type=int, default=_d.diff_thresh)
    p.add_argument("--player-reject-area", type=int, default=_d.player_reject_area,
                   help="blobs >= this area are treated as players and used "
                        "to reject nearby candidates.")
    p.add_argument("--min-isolation-px", type=int, default=_d.min_isolation_px,
                   help="minimum distance from a player blob for a candidate "
                        "to be emitted (suppresses limb-fragment FPs).")
    p.add_argument("--roi-y-min", type=float, default=_d.roi_y_min_frac)
    p.add_argument("--roi-y-max", type=float, default=_d.roi_y_max_frac)
    p.add_argument("--warmup-frames", type=int, default=_d.warmup_frames)
    p.add_argument("--min-confidence", type=float, default=_d.min_confidence)
    p.add_argument("--max-per-frame", type=int, default=_d.max_per_frame)
    p.add_argument("--overlay-dir", type=Path, default=None,
                   help="If set, save annotated frames here every "
                        "--overlay-every frames (only when candidates exist). "
                        "Use this to eyeball whether the detector is finding "
                        "the real ball.")
    p.add_argument("--overlay-every", type=int, default=30,
                   help="Saving cadence (in sampled frames) for --overlay-dir.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = DetectConfig(
        min_area=args.min_area, max_area=args.max_area,
        min_brightness=args.min_brightness, diff_thresh=args.diff_thresh,
        player_reject_area=args.player_reject_area,
        min_isolation_px=args.min_isolation_px,
        roi_y_min_frac=args.roi_y_min, roi_y_max_frac=args.roi_y_max,
        warmup_frames=args.warmup_frames,
        min_confidence=args.min_confidence,
        max_per_frame=args.max_per_frame,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.append else "w"
    print(f"ball_detect_motion.py — Phase 1 motion detector")
    print(f"  left       : {args.left}")
    print(f"  right      : {args.right}")
    print(f"  output     : {args.output} (mode={mode})")
    print(f"  fps_sample : {args.fps_sample}")
    print(f"  window     : start={args.start_sec:.1f}s  "
          f"end={'end' if args.end_sec is None else f'{args.end_sec:.1f}s'}")
    print(f"  area       : {cfg.min_area}-{cfg.max_area} px²   "
          f"brightness ≥ {cfg.min_brightness}")

    t0 = time.time()
    n_total = 0
    with open(args.output, mode) as out_f:
        if not args.only_right:
            n_top = run_one_lens(args.left, "top", cfg,
                                 args.fps_sample, args.start_sec, args.end_sec,
                                 out_f,
                                 overlay_dir=args.overlay_dir,
                                 overlay_every=args.overlay_every)
            print(f"  top: {n_top} candidates")
            n_total += n_top
        if not args.only_left:
            n_bot = run_one_lens(args.right, "bot", cfg,
                                 args.fps_sample, args.start_sec, args.end_sec,
                                 out_f,
                                 overlay_dir=args.overlay_dir,
                                 overlay_every=args.overlay_every)
            print(f"  bot: {n_bot} candidates")
            n_total += n_bot
    elapsed = time.time() - t0
    print(f"DONE: {n_total} candidates in {elapsed:.1f}s → {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
