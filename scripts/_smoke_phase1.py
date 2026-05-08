#!/usr/bin/env python3
"""
_smoke_phase1.py — synthetic smoke test for ball_track_pitch + trackio
without needing torch/YOLO.

Builds a 100-frame synthetic ball trajectory across the pitch (ball kicked
from ~(-10, 0) toward (+20, 5) over ~3 s), back-projects each pitch position
through the LEFT-lens H+K+D to produce a realistic-looking ball detection
in camera-local pixels, then feeds it through ball_track_pitch's smooth().

Verifies:
  * per-lens 4K match.json loads cleanly
  * project_ball_detections() reverses back to the right pitch coords
  * Kalman tracks the trajectory with low residual
  * Parquet output via trackio is readable end-to-end
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import trackio  # noqa: E402
from ball_track_pitch import (  # noqa: E402
    SmoothConfig, project_ball_detections, smooth,
)
from project_to_pitch import load_calibration  # noqa: E402
from parse_veo_calib import _rational_distort  # noqa: E402


def pitch_to_lens_pixel(x_m: float, y_m: float, H: np.ndarray,
                         K: np.ndarray, D: np.ndarray) -> tuple[float, float]:
    """Simulate a YOLO detection on the RAW (distorted) lens frame.

    Steps:
      1. H^-1 gets pitch meters → undistorted pixel (in the P_undistorted = K frame)
      2. Convert back to normalized camera coord (x_n, y_n) = ((u-cx)/fx, (v-cy)/fy)
      3. Forward-distort via the rational model → (x_d, y_d)
      4. Re-project to pixel via K → (u_dist, v_dist)

    That's the pixel a detector running on the raw fisheye frame would output.
    Downstream, ball_track_pitch.undistort_pixel() reverses steps 2-4 and the
    homography reverses step 1 → we land back at (x_m, y_m).
    """
    Hinv = np.linalg.inv(H)
    p = Hinv @ np.array([x_m, y_m, 1.0])
    if abs(p[2]) < 1e-9:
        return float("nan"), float("nan")
    u_und = p[0] / p[2]
    v_und = p[1] / p[2]
    x_n = (u_und - K[0, 2]) / K[0, 0]
    y_n = (v_und - K[1, 2]) / K[1, 1]
    x_d, y_d = _rational_distort(x_n, y_n, D)
    u_dist = K[0, 0] * x_d + K[0, 2]
    v_dist = K[1, 1] * y_d + K[1, 2]
    return float(u_dist), float(v_dist)


def main():
    cal_path = Path("data/calibration/match_4k.json")
    if not cal_path.exists():
        sys.exit(f"ERROR: {cal_path} missing — run parse_veo_calib_per_lens.py")

    homs, lenses, calib = load_calibration(cal_path)
    H_L = homs["top"]   # left lens
    K_L = lenses["top"].K
    D_L = lenses["top"].D
    H_R = homs["bot"]   # right lens
    K_R = lenses["bot"].K
    D_R = lenses["bot"].D

    # Synthetic trajectory: ball kicked at 12 m/s from (-10, 0) toward (+20, 5)
    # over 3 s at fps_sample=5 → step dt=0.167s → 18 samples. Linear for
    # simplicity — realistic enough to exercise the filter.
    n_samples = 18
    dt_s = 5.0 / 30.0
    frame_step = 5
    xs = np.linspace(-10.0, 20.0, n_samples)
    ys = np.linspace(0.0, 5.0, n_samples)

    # Produce synthetic ball detections. Alternate between left and right
    # lens (simulating overlap hand-off). Inject a bit of measurement noise.
    rng = np.random.default_rng(0)
    dets: list[dict] = []
    for i, (x_m, y_m) in enumerate(zip(xs, ys)):
        for cam, K, D, H in (
            ("top", K_L, D_L, H_L),   # left lens
            ("bot", K_R, D_R, H_R),   # right lens
        ):
            u_und, v_und = pitch_to_lens_pixel(x_m, y_m, H, K, D)
            if not (0 <= u_und < 3840 and 0 <= v_und < 2160):
                continue
            # 2 px gaussian noise — realistic ball-center jitter
            u_und += rng.normal(0, 2.0)
            v_und += rng.normal(0, 2.0)
            # Create a 10 px ball bbox around the center in camera-local coords.
            box = [u_und - 5, v_und - 5, u_und + 5, v_und + 5]
            dets.append({
                "frame": i * frame_step,
                "time_s": round(i * dt_s, 3),
                "camera": cam,
                "bbox": box,
                "frame_bbox": box,   # per_lens: frame_bbox == bbox (no y_off)
                "confidence": 0.4 + rng.uniform(0, 0.1),
                "source": "synth",
            })
    print(f"  synthesized {len(dets)} detections across {n_samples} frames")

    cands = project_ball_detections(dets, homs, lenses,
                                     cam_split={c: 0 for c in homs},
                                     half_L=calib["pitch"]["length_m"]/2,
                                     half_W=calib["pitch"]["width_m"]/2)
    print(f"  back-projected {len(cands)} candidates (should ≈ {len(dets)})")

    cfg = SmoothConfig(dt_s=dt_s, gate_m=5.0)
    smoothed = smooth(cands, cfg)
    print(f"  smoothed {len(smoothed)} records, "
          f"{sum(r['observed'] for r in smoothed)} observed")

    # Compare filter output to ground truth.
    err = []
    for r in smoothed:
        # Ground truth at this frame idx:
        i = r["frame"] // frame_step
        if 0 <= i < n_samples:
            gx, gy = xs[i], ys[i]
            fx, fy = r["xy_m"]
            err.append(np.hypot(fx - gx, fy - gy))
    err = np.array(err)
    print(f"  tracker vs ground-truth: mean={err.mean():.3f} m  "
          f"max={err.max():.3f} m  (at 30m range this is fine)")

    # Round-trip through trackio → Parquet and back
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "smoke_ball.parquet"
        with trackio.StreamingRowWriter(out, batch_size=10) as w:
            w.write_many(smoothed)
        got = trackio.read_all(out)
        assert len(got) == len(smoothed), f"roundtrip size mismatch"
        assert got[0]["xy_m"] == smoothed[0]["xy_m"], "roundtrip content mismatch"
    print("  trackio parquet round-trip: OK")

    # Acceptance thresholds — fail the smoke if anything's grossly wrong
    assert err.mean() < 0.5, f"mean error too high: {err.mean():.3f} m"
    assert sum(r["observed"] for r in smoothed) >= n_samples * 0.8, \
        "too few observed records"
    print("PASS: phase-1 smoke test")


if __name__ == "__main__":
    main()
