#!/usr/bin/env python3
"""Quantify residual kink in each variant (A/B/C) from preview_undistort_split.

For each variant, trace painted pitch lines in the BOT half across y-bands
above and below the seam, and measure the angle break at y≈766."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from preview_undistort_manual import build_remap  # noqa: E402
from preview_undistort_split import (  # noqa: E402
    variant_whole,
    variant_split_cy_per_strip,
)


import os  # noqa: E402
Y_SEAM = float(os.environ.get("Y_SEAM", "610"))


def trace_line_peaks(img: np.ndarray, y_bands: list[tuple[int, int]],
                      n_xs: int = 40) -> list[np.ndarray]:
    """For each y-band, return array of (x, y_peak) where y_peak is the row
    whose HSV value is maximally 'white/yellow painted line'."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # White/yellow painted lines: high V, low S
    score = hsv[..., 2].astype(np.float32) - 0.7 * hsv[..., 1].astype(np.float32)
    H, W = score.shape
    results = []
    for y0, y1 in y_bands:
        y0c, y1c = max(0, y0), min(H, y1)
        band = score[y0c:y1c]
        xs = np.linspace(W * 0.15, W * 0.85, n_xs).astype(int)
        pts = []
        for x in xs:
            col = band[:, max(0, x - 3):x + 3].mean(axis=1)
            if col.size == 0:
                continue
            y_peak_local = int(np.argmax(col))
            if col[y_peak_local] < 120:  # weak peak
                continue
            pts.append((x, y_peak_local + y0c))
        results.append(np.array(pts, dtype=np.float64) if pts else np.empty((0, 2)))
    return results


def measure_kink(img: np.ndarray, y_seam: float = Y_SEAM) -> dict:
    """Find the single brightest horizontal painted line crossing y_seam and
    measure its angle on each side."""
    y_band_up = (int(y_seam) - 120, int(y_seam) - 20)
    y_band_lo = (int(y_seam) + 20, int(y_seam) + 120)
    pts_up, pts_lo = trace_line_peaks(img, [y_band_up, y_band_lo], n_xs=80)
    if pts_up.shape[0] < 6 or pts_lo.shape[0] < 6:
        return {"ok": False, "n_up": pts_up.shape[0], "n_lo": pts_lo.shape[0]}
    # Fit a line to each side: y = m*x + c
    m_up, c_up = np.polyfit(pts_up[:, 0], pts_up[:, 1], 1)
    m_lo, c_lo = np.polyfit(pts_lo[:, 0], pts_lo[:, 1], 1)
    # Angle in degrees
    ang_up = np.degrees(np.arctan(m_up))
    ang_lo = np.degrees(np.arctan(m_lo))
    # Position jump at seam
    y_at_seam_up = m_up * pts_up[:, 0].mean() + c_up
    # Evaluate both at a common x near image center
    x_common = (pts_up[:, 0].mean() + pts_lo[:, 0].mean()) / 2
    y_up_at_common = m_up * x_common + c_up
    y_lo_at_common = m_lo * x_common + c_lo
    return {
        "ok": True,
        "n_up": pts_up.shape[0],
        "n_lo": pts_lo.shape[0],
        "ang_up": ang_up,
        "ang_lo": ang_lo,
        "delta_angle": ang_lo - ang_up,
        "y_jump_at_center_x": y_lo_at_common - y_up_at_common,
    }


def main() -> int:
    calib_path = Path("data/calibration/match.json")
    video_path = Path("data/clips/test_clip_120s.mp4")
    with calib_path.open() as f:
        calib = json.load(f)
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(60.0 * fps))
    ok, frame = cap.read()
    cap.release()
    assert ok
    mid = frame.shape[0] // 2
    img = frame[mid:]  # BOT half — the one with the kink diagnostic
    K = np.array(calib["cameras"]["bot"]["lens"]["K"], dtype=np.float64)
    D = np.array(calib["cameras"]["bot"]["lens"]["D"], dtype=np.float64)

    variants = {
        "A_whole": variant_whole(img, K, D),
        "B_cy_strip_center": variant_split_cy_per_strip(
            img, K, D, Y_SEAM, cy_mode="center")[0],
        "C_cy_seam_edge": variant_split_cy_per_strip(
            img, K, D, Y_SEAM, cy_mode="seam")[0],
    }
    print(f"{'variant':25s} {'n_up':>5} {'n_lo':>5} "
          f"{'ang_up':>9} {'ang_lo':>9} {'Δangle':>10} {'y_jump':>9}")
    print("-" * 80)
    for name, und in variants.items():
        m = measure_kink(und)
        if not m["ok"]:
            print(f"{name:25s} FAIL (n_up={m['n_up']} n_lo={m['n_lo']})")
            continue
        print(f"{name:25s} {m['n_up']:5d} {m['n_lo']:5d} "
              f"{m['ang_up']:+8.3f}° {m['ang_lo']:+8.3f}° "
              f"{m['delta_angle']:+9.3f}° {m['y_jump_at_center_x']:+8.2f}px")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
