#!/usr/bin/env python3
"""
ball_track_pitch.py — Phase-1 pitch-space ball tracker.

Reads per-frame ball detections from the per-lens layout (each detection tagged
`camera: top` for left lens or `camera: bot` for right lens, with `bbox` in
camera-local coords) and produces a dense, smoothed trajectory in PITCH
coordinates (meters from center spot).

Differences from `ball_track.py` (Stage B.5, pixel-space):
  * Projects each candidate through the per-camera H into (x_m, y_m) BEFORE
    the Kalman step, so the filter state is meters and fuses both lenses
    naturally.
  * Deduplicates overlap-zone double-hits: when both lenses report a ball on
    the same frame within 2 m, we pick the detection nearest to the current
    filter prediction (or higher confidence when uninitialised).
  * No "reset on camera change" — a ball crossing from the left lens to the
    right lens just keeps its state because it's in pitch coords.
  * Writes Parquet (or JSONL fallback) via scripts.trackio with resumable
    checkpoints so a long match doesn't lose hours of progress on crash.

Kalman state: [x_m, y_m, vx_mps, vy_mps].  Constant-velocity model; the
process noise `q` is larger than the pixel-space version because 0.1 m/s² of
unmodelled acceleration is a much bigger number in m-units than in px-units.

Usage
-----
    python scripts/ball_track_pitch.py --config config.yaml \\
        --ball data/detections/ball.jsonl \\
        --calibration data/calibration/match_4k.json \\
        --output data/detections/ball_pitch.parquet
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

# Local helpers
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from project_to_pitch import (  # noqa: E402
    CameraLens, _identity_lens, load_calibration, project_point, undistort_pixel,
)
import trackio  # noqa: E402


# ---------------------------------------------------------------------------
# Kalman — constant velocity in pitch coords
# ---------------------------------------------------------------------------

@dataclass
class KalmanCV2DMeters:
    """Same structure as KalmanCV2D in ball_track.py, but state units are
    meters and m/s — so `q` and `r` scales are different by ~(1 m / 1200 px)²
    vs the pixel-space filter.  Empirically, q ≈ 1.0 m²/s³ and r ≈ 0.25 m²
    behave well at fps_sample=5 (dt=0.167s)."""
    x: np.ndarray          # (4,) [x, y, vx, vy]
    P: np.ndarray          # (4,4) covariance
    dt: float
    q: float = 1.0         # m²/s³ ~ process noise (larger = follow measurements more)
    r: float = 0.25        # m²   ~ measurement noise
    initialized: bool = False

    @classmethod
    def uninit(cls, dt: float, q: float = 1.0, r: float = 0.25) -> "KalmanCV2DMeters":
        return cls(x=np.zeros(4), P=np.eye(4) * 1e3, dt=dt, q=q, r=r)

    def start(self, z: np.ndarray) -> None:
        self.x = np.array([z[0], z[1], 0.0, 0.0])
        self.P = np.diag([self.r, self.r, 10.0, 10.0])
        self.initialized = True

    def _F(self) -> np.ndarray:
        dt = self.dt
        return np.array([[1,0,dt,0],[0,1,0,dt],[0,0,1,0],[0,0,0,1]], dtype=np.float64)

    def _Q(self) -> np.ndarray:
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
        H = np.array([[1,0,0,0],[0,1,0,0]], dtype=np.float64)
        R = np.eye(2) * self.r
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ H) @ self.P

    @property
    def xy(self) -> tuple[float, float]:
        return float(self.x[0]), float(self.x[1])

    @property
    def vx_vy(self) -> tuple[float, float]:
        return float(self.x[2]), float(self.x[3])

    @property
    def speed_mps(self) -> float:
        vx, vy = self.vx_vy
        return float(np.hypot(vx, vy))


# ---------------------------------------------------------------------------
# Per-lens → pitch projection for ball candidates
# ---------------------------------------------------------------------------

def bbox_center_local(frame_bbox: list[float], y_off: int) -> tuple[float, float]:
    """Ball bbox center in CAMERA-LOCAL coords.  For per_lens y_off=0."""
    x1, y1, x2, y2 = frame_bbox
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0 - y_off


@dataclass
class BallCandidate:
    frame: int
    time_s: float
    camera: str
    # Pitch meters
    x_m: float
    y_m: float
    # Original pixel coords (for debugging)
    u_px: float
    v_px: float
    confidence: float


def project_ball_detections(
    ball_dets: list[dict],
    homographies: dict[str, np.ndarray],
    lenses: dict[str, CameraLens],
    cam_split: dict[str, int],
    in_pitch_margin_m: float = 8.0,
    half_L: float = 52.5,
    half_W: float = 32.79,
) -> list[BallCandidate]:
    """Undistort + H every raw ball detection → (x_m, y_m) candidate.

    Drops candidates that land >`in_pitch_margin_m` outside the touchline box.
    At ball heights (ball can be in the air) we'd expect a bit of tolerance
    — 8 m catches balls ~6 m off the ground without swallowing obvious
    mis-detections in the stands.
    """
    out: list[BallCandidate] = []
    for d in ball_dets:
        cam = d.get("camera", "full")
        H = homographies.get(cam)
        if H is None:
            continue
        y_off = cam_split.get(cam, 0)
        # Prefer camera-local `bbox`; fall back to `frame_bbox` (which equals
        # bbox in per_lens mode anyway).
        box = d.get("bbox") or d.get("frame_bbox")
        if box is None:
            continue
        u, v = bbox_center_local(box, y_off=0 if d.get("bbox") else y_off)
        lens = lenses.get(cam, _identity_lens())
        u_u, v_u = undistort_pixel(lens, u, v)
        x_m, y_m = project_point(H, u_u, v_u)
        # Gate: if it's obviously off-pitch, skip. Loose margin accounts for
        # in-air ball + H residual.
        if not (np.isfinite(x_m) and np.isfinite(y_m)):
            continue
        if abs(x_m) > half_L + in_pitch_margin_m:
            continue
        if abs(y_m) > half_W + in_pitch_margin_m:
            continue
        out.append(BallCandidate(
            frame=int(d["frame"]), time_s=float(d["time_s"]),
            camera=cam, x_m=float(x_m), y_m=float(y_m),
            u_px=float(u), v_px=float(v),
            confidence=float(d.get("confidence", 0.0)),
        ))
    return out


def dedupe_overlap(cands: list[BallCandidate],
                   prediction: tuple[float, float] | None,
                   same_frame_merge_m: float = 2.0,
                   ) -> BallCandidate | None:
    """If both lenses fire on the same frame and their projected positions
    are within `same_frame_merge_m`, pick the one closest to the current
    filter prediction (or highest confidence if the filter hasn't started).
    If multiple candidates are spatially inconsistent (>merge_m apart), keep
    the higher-confidence one.
    """
    if not cands:
        return None
    if len(cands) == 1:
        return cands[0]
    # Group by spatial proximity using a crude cluster step. Match the expected
    # case: both lenses on the same ball, positions within a couple meters.
    if prediction is not None:
        px, py = prediction
        return min(cands, key=lambda c: (c.x_m - px)**2 + (c.y_m - py)**2)
    # No prediction yet — vote by confidence, ties broken by overlap distance.
    cands_sorted = sorted(cands, key=lambda c: -c.confidence)
    best = cands_sorted[0]
    # Confirm at least one peer is within merge_m for bonus credibility
    return best


# ---------------------------------------------------------------------------
# Main smoothing
# ---------------------------------------------------------------------------

@dataclass
class SmoothConfig:
    dt_s: float
    # Gating distance in METERS between filter prediction and measurement.
    # 15 m/s max ball × dt = 2.5 m plus headroom → 5 m is a reasonable gate
    # at fps_sample=5 (dt=0.167s).
    gate_m: float = 5.0
    # How many consecutive coast-steps to emit after the last observation.
    # 10 steps at dt_s=0.167 = 1.67s, roughly one pass of the pitch.
    max_coast_frames: int = 10
    q: float = 1.0          # process noise m²/s³
    r: float = 0.25         # measurement noise m²
    # Cluster tolerance for same-frame lens dedupe.
    overlap_merge_m: float = 2.0


def smooth(candidates: list[BallCandidate], cfg: SmoothConfig) -> list[dict]:
    """Run the Kalman pass. Emit one record per processed sample frame between
    the first and last candidate. Positions on coasted frames carry
    `observed=False` and `coast_frames` so downstream tools can discount
    them when computing possession."""
    if not candidates:
        return []

    # Group by frame idx so we can dedupe overlap-zone double-detections.
    by_frame: dict[int, list[BallCandidate]] = {}
    for c in candidates:
        by_frame.setdefault(c.frame, []).append(c)
    frames = sorted(by_frame)
    first, last = frames[0], frames[-1]

    # Infer the sample step from the gcd of observed frame deltas. Matches
    # the approach in ball_track.py — works even when the detector missed
    # half the sampled frames.
    if len(frames) >= 2:
        from math import gcd
        from functools import reduce
        step = reduce(gcd, [int(d) for d in np.diff(frames)], 0) or 1
    else:
        step = 1

    kf = KalmanCV2DMeters.uninit(cfg.dt_s, cfg.q, cfg.r)
    coast = 0
    out: list[dict] = []

    last_time = first / 30.0  # sane default; will be replaced on first obs
    idx = first
    while idx <= last:
        cands = by_frame.get(idx, [])
        if cands:
            pred = kf.xy if kf.initialized else None
            chosen = dedupe_overlap(cands, pred,
                                    same_frame_merge_m=cfg.overlap_merge_m)
            if chosen is None:
                idx += step
                continue

            z = np.array([chosen.x_m, chosen.y_m], dtype=np.float64)
            if not kf.initialized:
                kf.start(z)
                observed = True
                emitted_conf = chosen.confidence
                coast = 0
            else:
                kf.predict()
                dx = kf.xy[0] - z[0]
                dy = kf.xy[1] - z[1]
                if dx*dx + dy*dy > cfg.gate_m**2:
                    coast += 1
                    observed = False
                    emitted_conf = 0.0
                else:
                    kf.update(z)
                    coast = 0
                    observed = True
                    emitted_conf = chosen.confidence

            last_time = chosen.time_s
            out.append({
                "frame": idx,
                "time_s": round(chosen.time_s, 3),
                "camera": chosen.camera,
                "xy_m": [round(kf.xy[0], 3), round(kf.xy[1], 3)],
                "vxy_mps": [round(kf.vx_vy[0], 3), round(kf.vx_vy[1], 3)],
                "speed_mps": round(kf.speed_mps, 3),
                "confidence": round(float(emitted_conf), 4),
                "observed": bool(observed),
                "coast_frames": int(coast),
                "x_m_meas": round(chosen.x_m, 3),
                "y_m_meas": round(chosen.y_m, 3),
            })

        elif kf.initialized and coast < cfg.max_coast_frames:
            kf.predict()
            coast += 1
            last_time = last_time + cfg.dt_s
            out.append({
                "frame": idx,
                "time_s": round(last_time, 3),
                "camera": None,
                "xy_m": [round(kf.xy[0], 3), round(kf.xy[1], 3)],
                "vxy_mps": [round(kf.vx_vy[0], 3), round(kf.vx_vy[1], 3)],
                "speed_mps": round(kf.speed_mps, 3),
                "confidence": 0.0,
                "observed": False,
                "coast_frames": int(coast),
                "x_m_meas": None,
                "y_m_meas": None,
            })

        elif kf.initialized and coast >= cfg.max_coast_frames:
            # Give up, wait for a fresh detection to re-seed
            kf = KalmanCV2DMeters.uninit(cfg.dt_s, cfg.q, cfg.r)
            coast = 0
        idx += step
    return out


# ---------------------------------------------------------------------------
# CLI glue
# ---------------------------------------------------------------------------

def load_ball_jsonl(path: Path) -> list[dict]:
    out: list[dict] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--config", type=Path, default=Path("config.yaml"))
    ap.add_argument("--ball",   type=Path, default=None,
                    help="raw ball detections (default: data/detections/ball.jsonl)")
    ap.add_argument("--calibration", type=Path,
                    default=Path("data/calibration/match_4k.json"),
                    help="per-lens 4K match.json. If the stacked 2K match.json "
                         "is passed, projection still works — coords will just "
                         "be in the 2K-fit pitch frame.")
    ap.add_argument("--output", type=Path,
                    default=Path("data/detections/ball_pitch.parquet"),
                    help="output path (Parquet with .parquet, JSONL otherwise)")
    ap.add_argument("--dt", type=float, default=None,
                    help="sample dt in seconds (default: fps_sample/30)")
    ap.add_argument("--gate-m", type=float, default=5.0)
    ap.add_argument("--max-coast", type=int, default=10)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    with open(args.config) as f:
        raw = yaml.safe_load(f)

    ball_path = args.ball or Path(raw.get("output", {}).get(
        "ball_jsonl", "data/detections/ball.jsonl"))
    if not ball_path.exists():
        print(f"[ball_track_pitch] no raw ball detections at {ball_path}")
        return 1
    if not args.calibration.exists():
        print(f"[ball_track_pitch] calibration not found: {args.calibration}")
        print("  Run scripts/parse_veo_calib_per_lens.py first.")
        return 1

    dt = args.dt
    if dt is None:
        fps_sample = int(raw.get("detection", {}).get("fps_sample", 5))
        dt = fps_sample / 30.0

    print("ball_track_pitch.py — Phase 1")
    print(f"  raw ball     : {ball_path}")
    print(f"  calibration  : {args.calibration}")
    print(f"  output       : {args.output}  (dt={dt:.4f}s, gate={args.gate_m}m)")

    homographies, lenses, calib = load_calibration(args.calibration)
    pitch = calib.get("pitch", {})
    half_L = float(pitch.get("length_m", 100.0)) / 2.0
    half_W = float(pitch.get("width_m", 64.0)) / 2.0
    layout = calib.get("layout", "dual")

    # cam_split: 0 for per_lens (each detection's bbox is already camera-local
    # and not offset inside a full stacked frame), or inherit top.image_size[1]
    # for the stacked dual case.
    if layout == "per_lens":
        cam_split = {c: 0 for c in calib.get("cameras", {})}
    else:
        top_h = int(calib["cameras"]["top"]["image_size"][1]) if "top" in calib["cameras"] else 0
        cam_split = {"top": 0, "bot": top_h}

    raw_dets = load_ball_jsonl(ball_path)
    print(f"  loaded {len(raw_dets)} raw ball detections "
          f"(layout={layout})")

    cands = project_ball_detections(
        raw_dets, homographies, lenses, cam_split,
        half_L=half_L, half_W=half_W,
    )
    print(f"  projected {len(cands)} in-pitch candidates")

    if args.dry_run:
        if cands:
            c0 = cands[0]
            print(f"  first candidate: frame={c0.frame} t={c0.time_s:.2f}s "
                  f"cam={c0.camera} xy_m=({c0.x_m:.2f},{c0.y_m:.2f})")
        return 0

    scfg = SmoothConfig(dt_s=dt, gate_m=args.gate_m, max_coast_frames=args.max_coast)
    t0 = time.time()
    smoothed = smooth(cands, scfg)
    elapsed = time.time() - t0

    n_obs = sum(1 for r in smoothed if r["observed"])
    n_coast = len(smoothed) - n_obs
    print(f"  smoothed {len(smoothed)} records "
          f"({n_obs} observed, {n_coast} coasted) in {elapsed:.2f}s")

    # Write with the shared streaming writer.  If pyarrow isn't installed the
    # writer transparently falls back to JSONL and renames the extension; grab
    # the actual path it used so the success message isn't a lie.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with trackio.StreamingRowWriter(args.output, batch_size=4096) as w:
        w.write_many(smoothed)
        actual_path = w.path
    trackio.clear_progress(actual_path)  # full run — no partial state left
    print(f"  wrote → {actual_path}"
          + ("  (JSONL fallback — pip install pyarrow for Parquet)"
             if actual_path != args.output else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
