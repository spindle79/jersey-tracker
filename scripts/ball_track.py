#!/usr/bin/env python3
"""
ball_track.py — Kalman-smoothed ball track (Stage B.5 of gameplay analysis).

Reads sparse per-frame ball detections from `data/detections/ball.jsonl`
(produced by `detect_track.py --with-ball`) and emits a dense per-sampled-frame
track `data/detections/ball_smoothed.jsonl`. On frames where the detector
missed the ball, the filter predicts a position from the previous state;
on frames with a detection, the position is corrected toward the measurement.

Works in full-frame image coordinates (the same `frame_bbox` the detector
emits). That way the downstream `project_to_pitch.py` stage can reuse the
homography without having to know anything about which camera half produced
the observation — each record also carries the `camera` field it came from.

Mismatch between the two camera halves is handled by resetting the filter
whenever the `camera` field changes: the top and bot halves are separate
image planes, so it would be meaningless to extrapolate pixel velocity from
one into the other. The filter uses pixel-space velocity on purpose — we
stay in image space until projection.

Not a perfect multi-hypothesis tracker. Real failure mode:
  - During fast plays the ball can jump many pixels between samples. If
    `fps_sample` is 5 and the ball moves ~30 m in a 0.17s window, that's
    180 m/s, which we clip via a gating distance on measurement. Spurious
    duplicate balls (which YOLO sometimes emits) then fail the gate and
    get ignored. Good enough for v0; revisit if ball IDs start flipping
    across players.

Usage:
    python scripts/ball_track.py --config config.yaml
    python scripts/ball_track.py --input data/detections/ball.jsonl \\
        --output data/detections/ball_smoothed.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import yaml


# ---------------------------------------------------------------------------
# Kalman filter — constant-velocity model in pixel space
# ---------------------------------------------------------------------------

@dataclass
class KalmanCV2D:
    """Constant-velocity Kalman filter on a 2D (x, y) observation.

    State vector: [x, y, vx, vy]. Observation: [x, y].

    Self-contained — no scipy or filterpy. 15 lines of math beats a dep.
    """

    x: np.ndarray          # state, shape (4,)
    P: np.ndarray          # covariance, shape (4, 4)
    dt: float              # seconds between samples (from fps / fps_sample)
    q: float               # process noise scalar (px^2 per frame)
    r: float               # measurement noise scalar (px^2)
    initialized: bool = False

    @classmethod
    def uninit(cls, dt: float, q: float = 25.0, r: float = 9.0) -> "KalmanCV2D":
        return cls(
            x=np.zeros(4, dtype=np.float64),
            P=np.eye(4, dtype=np.float64) * 1e3,
            dt=dt, q=q, r=r, initialized=False,
        )

    def start(self, z: np.ndarray) -> None:
        """Seed filter from the first measurement."""
        self.x = np.array([z[0], z[1], 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([self.r, self.r, 100.0, 100.0]).astype(np.float64)
        self.initialized = True

    def _F(self) -> np.ndarray:
        dt = self.dt
        return np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ], dtype=np.float64)

    def _Q(self) -> np.ndarray:
        # Discretized white-noise acceleration; scalar scale q.
        dt, q = self.dt, self.q
        return q * np.array([
            [dt**4/4, 0, dt**3/2, 0],
            [0, dt**4/4, 0, dt**3/2],
            [dt**3/2, 0, dt**2, 0],
            [0, dt**3/2, 0, dt**2],
        ], dtype=np.float64)

    def predict(self) -> None:
        F = self._F()
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self._Q()

    def update(self, z: np.ndarray) -> None:
        H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float64)
        R = np.eye(2) * self.r
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(4)
        self.P = (I - K @ H) @ self.P

    @property
    def xy(self) -> tuple[float, float]:
        return float(self.x[0]), float(self.x[1])

    @property
    def speed_px_per_s(self) -> float:
        vx, vy = self.x[2], self.x[3]
        return float(np.sqrt(vx * vx + vy * vy))


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def load_ball_detections(path: Path) -> list[dict]:
    out: list[dict] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def detections_by_frame(dets: list[dict]) -> dict[int, list[dict]]:
    """Bucket detections by frame index, sorted ascending."""
    by_frame: dict[int, list[dict]] = {}
    for d in dets:
        by_frame.setdefault(int(d["frame"]), []).append(d)
    return by_frame


def bbox_center(bbox: list[float]) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


# ---------------------------------------------------------------------------
# Smoothing pass
# ---------------------------------------------------------------------------

@dataclass
class SmoothConfig:
    # Seconds between sampled frames — dt for the Kalman step.
    dt_s: float
    # Maximum allowed distance (pixels) between prediction and measurement
    # for data-association. Anything farther is ignored as a likely false
    # positive. ~150px at 2048×1024 covers realistic single-step motion.
    gate_px: float = 150.0
    # Emit a smoothed output up to this many missed-frame steps after the last
    # detection. Past this, we drop back to "no ball" and wait for a fresh
    # detection to re-initialize the filter.
    max_coast_frames: int = 10
    # Process noise scalar — higher = trust model less, follow measurements
    # more aggressively. 25 (px² per step) is a reasonable starting point for
    # a small fast-moving object.
    q: float = 25.0
    # Measurement noise — covers YOLO center-jitter on small balls.
    r: float = 9.0


def smooth_ball_stream(
    detections: list[dict],
    cfg: SmoothConfig,
) -> list[dict]:
    """Return a list of smoothed per-sampled-frame ball records.

    Output schema mirrors the downstream expectation in GAMEPLAY_ANALYSIS.md:
      { frame, time_s, camera, frame_bbox_center: [x, y], speed_px_s,
        confidence, observed: bool, coast_frames: int }

    `observed=True` means there was a raw YOLO detection this frame (possibly
    corrected toward the filter). `observed=False` means the position is
    pure Kalman prediction.
    """
    if not detections:
        return []

    # Sort detections by frame; bucket per-frame in case multiple ball boxes
    # landed on the same frame (occasional YOLO double-detection).
    by_frame = detections_by_frame(detections)
    frames_sorted = sorted(by_frame.keys())
    first_frame = frames_sorted[0]
    last_frame = frames_sorted[-1]

    # We only emit records between the first and last *observed* frame; before
    # the first detection we have no prior; after the last, we'd be cosing
    # forever. Within-window we iterate every sampled frame because the
    # detection jsonl is already one-per-sampled-frame on the frames that had
    # a hit — so "sampled frames" in our domain are exactly the set of unique
    # frame indices we've ever seen a person OR ball on. We reconstruct that
    # set from the ball stream's frame step. If ball is missing on many
    # frames, we assume the sample step is constant, inferred from the
    # modal delta between adjacent observed frames.
    if len(frames_sorted) >= 2:
        # GCD of inter-detection gaps gives the underlying sample period
        # even if the ball was missed on half the sampled frames. If diffs
        # are all multiples of 5, the underlying sample step is 5.
        from math import gcd
        from functools import reduce
        diffs = np.diff(frames_sorted)
        frame_step = reduce(gcd, [int(d) for d in diffs], 0)
        if frame_step <= 0:
            frame_step = 1
    else:
        frame_step = 1

    kf = KalmanCV2D.uninit(dt=cfg.dt_s, q=cfg.q, r=cfg.r)
    current_camera: str | None = None
    coast = 0
    out: list[dict] = []

    def pick_measurement(frame_dets: list[dict]) -> dict:
        """If multiple detections this frame, pick the one closest to the
        filter's current prediction (or highest confidence if uninit)."""
        if len(frame_dets) == 1 or not kf.initialized:
            return max(frame_dets, key=lambda d: d.get("confidence", 0.0))
        px, py = kf.xy
        def dist(d):
            cx, cy = bbox_center(d["frame_bbox"])
            return (cx - px) ** 2 + (cy - py) ** 2
        return min(frame_dets, key=dist)

    frame = first_frame
    while frame <= last_frame:
        frame_dets = by_frame.get(frame, [])

        if frame_dets:
            det = pick_measurement(frame_dets)
            z = np.array(bbox_center(det["frame_bbox"]), dtype=np.float64)

            if not kf.initialized or current_camera != det["camera"]:
                # Camera changed or first measurement — reset.
                kf = KalmanCV2D.uninit(dt=cfg.dt_s, q=cfg.q, r=cfg.r)
                kf.start(z)
                current_camera = det["camera"]
                coast = 0
                emitted_conf = det["confidence"]
                observed = True
            else:
                kf.predict()
                # Gate check — drop obviously-wrong measurements.
                px, py = kf.xy
                if (px - z[0]) ** 2 + (py - z[1]) ** 2 > cfg.gate_px ** 2:
                    coast += 1
                    observed = False
                    emitted_conf = 0.0
                else:
                    kf.update(z)
                    coast = 0
                    observed = True
                    emitted_conf = det["confidence"]

            out.append({
                "frame": frame,
                "time_s": round(float(det["time_s"]), 3),
                "camera": current_camera,
                "xy": list(kf.xy),
                "speed_px_s": round(kf.speed_px_per_s, 2),
                "confidence": round(float(emitted_conf), 4),
                "observed": observed,
                "coast_frames": coast,
            })

        elif kf.initialized and coast < cfg.max_coast_frames:
            # No detection this frame — coast forward.
            kf.predict()
            coast += 1
            # time_s reconstruction: we don't have a detection on this frame
            # so we carry the last emitted time + dt*step.
            prev_t = out[-1]["time_s"] if out else 0.0
            out.append({
                "frame": frame,
                "time_s": round(prev_t + cfg.dt_s, 3),
                "camera": current_camera,
                "xy": list(kf.xy),
                "speed_px_s": round(kf.speed_px_per_s, 2),
                "confidence": 0.0,
                "observed": False,
                "coast_frames": coast,
            })

        elif kf.initialized and coast >= cfg.max_coast_frames:
            # Give up on this segment; we'll re-initialize on the next
            # real measurement.
            kf = KalmanCV2D.uninit(dt=cfg.dt_s, q=cfg.q, r=cfg.r)
            current_camera = None
            coast = 0

        frame += frame_step

    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def load_dt_from_config(config_path: Path) -> float:
    """Return seconds between sampled frames, inferred from config.

    fps_sample is frames-between-samples (e.g. 5 → every 5th frame of the
    source video). dt = fps_sample / source_fps. We don't know source_fps
    here without opening the video, but for our Veo clips fps=30 is stable.
    If the user's video is different, pass --dt explicitly or wire this to
    cv2.VideoCapture inside run.sh.
    """
    with open(config_path) as f:
        raw = yaml.safe_load(f)
    fps_source = 30.0
    fps_sample = int(raw["detection"]["fps_sample"])
    return fps_sample / fps_source


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    p.add_argument("--input", type=Path,
                   help="override output.ball_jsonl (the raw detections)")
    p.add_argument("--output", type=Path,
                   help="override output.ball_smoothed_jsonl")
    p.add_argument("--dt", type=float, default=None,
                   help="seconds between sampled frames. If omitted, inferred "
                        "from config.detection.fps_sample at 30fps source.")
    p.add_argument("--gate-px", type=float, default=150.0,
                   help="max pixel distance between prediction & measurement; "
                        "outside this the measurement is ignored (default 150)")
    p.add_argument("--max-coast", type=int, default=10,
                   help="maximum consecutive frames to predict without a real "
                        "detection (default 10 ≈ 1.7s at fps_sample=5)")
    p.add_argument("--dry-run", action="store_true",
                   help="print the resolved config and detection count, then exit")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    with open(args.config) as f:
        raw = yaml.safe_load(f)

    in_path = args.input or Path(
        raw.get("output", {}).get("ball_jsonl", "data/detections/ball.jsonl")
    )
    out_path = args.output or Path(
        raw.get("output", {}).get("ball_smoothed_jsonl",
                                  "data/detections/ball_smoothed.jsonl")
    )
    dt_s = args.dt if args.dt is not None else load_dt_from_config(args.config)

    print("ball_track.py — Stage B.5")
    print(f"  input  : {in_path.resolve()}")
    print(f"  output : {out_path.resolve()}")
    print(f"  dt     : {dt_s:.4f}s")
    print(f"  gate   : {args.gate_px:.0f} px")
    print(f"  coast  : {args.max_coast} frames max")

    if not in_path.exists():
        print(f"[ball_track] no input at {in_path} — did you run detect_track --with-ball?")
        if args.dry_run:
            return 0
        return 1

    detections = load_ball_detections(in_path)
    print(f"  loaded {len(detections)} raw ball detections")

    if args.dry_run:
        if detections:
            sample = detections[0]
            print(f"  first detection: frame={sample['frame']} t={sample['time_s']}s "
                  f"camera={sample['camera']} conf={sample['confidence']}")
        return 0

    cfg = SmoothConfig(
        dt_s=dt_s,
        gate_px=args.gate_px,
        max_coast_frames=args.max_coast,
    )
    smoothed = smooth_ball_stream(detections, cfg)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_obs = sum(1 for r in smoothed if r["observed"])
    n_coast = len(smoothed) - n_obs
    with open(out_path, "w") as f:
        for rec in smoothed:
            f.write(json.dumps(rec) + "\n")

    print(f"  wrote {len(smoothed)} smoothed records "
          f"({n_obs} observed, {n_coast} Kalman-predicted)")
    print(f"  → {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
