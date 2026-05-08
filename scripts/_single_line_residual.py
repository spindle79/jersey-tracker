#!/usr/bin/env python3
"""Trace ONE painted pitch line and plot its residual from straight-line fit.

The yellow sideline in the BOT half is a prominent straight world line.
Trace it pixel-by-pixel, fit a global line, and plot residual vs x and y.

If the distortion residual has a sharp seam (two-sensor stitch), residual
will show a step / sharp bend at a specific y.
If residual is a smooth bow, it's distributed radial-model residual.
If residual is roughly zero, the undistortion is already good for this line.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from preview_undistort_split import variant_whole  # noqa: E402


OUT_VIS = Path("data/outputs/single_line_residual.jpg")


def trace_yellow_sideline(und: np.ndarray,
                           y_search: tuple[int, int] = (780, 1020),
                           seed_x: int = 1024) -> np.ndarray:
    """Trace a contiguous yellow line by finding a seed y at seed_x, then
    walking left/right, constraining next-column y to be within ±6 px of
    previous."""
    hsv = cv2.cvtColor(und, cv2.COLOR_BGR2HSV)
    H, W = hsv.shape[:2]
    y0, y1 = max(0, y_search[0]), min(H, y_search[1])
    h_chan = hsv[:, :, 0].astype(np.int16)
    s_chan = hsv[:, :, 1].astype(np.int16)
    v_chan = hsv[:, :, 2].astype(np.int16)
    yellow_like = np.where(
        (h_chan >= 18) & (h_chan <= 35) & (s_chan > 150) & (v_chan > 150),
        s_chan.astype(np.int32) + v_chan.astype(np.int32),
        0
    ).astype(np.int32)
    yellow_like[:y0] = 0
    yellow_like[y1:] = 0

    def refine(x: int, y_hint: int, band: int = 5) -> float | None:
        y_lo = max(0, y_hint - band)
        y_hi = min(H, y_hint + band + 1)
        col = yellow_like[y_lo:y_hi, x]
        if col.sum() == 0:
            return None
        ys_local = np.arange(y_lo, y_hi, dtype=np.float64)
        return float((col * ys_local).sum() / col.sum())

    # Find seed: best y at seed_x within the search band
    seed_col = yellow_like[:, seed_x]
    if seed_col.max() < 200:
        # fall back: search a few nearby columns
        for dx in range(0, 200, 4):
            for x_try in (seed_x + dx, seed_x - dx):
                if 0 <= x_try < W and yellow_like[:, x_try].max() >= 200:
                    seed_x = x_try
                    seed_col = yellow_like[:, seed_x]
                    break
            else:
                continue
            break
    if seed_col.max() < 200:
        return np.empty((0, 2), dtype=np.float64)
    y_seed = int(np.argmax(seed_col))
    pts_dict = {seed_x: float(y_seed)}
    # Walk right
    y_prev = y_seed
    for x in range(seed_x + 1, W):
        y_ref = refine(x, int(round(y_prev)), band=6)
        if y_ref is None:
            # Allow a few-column gap
            if x - max(pts_dict.keys()) > 40:
                break
            continue
        pts_dict[x] = y_ref
        y_prev = y_ref
    # Walk left
    y_prev = y_seed
    for x in range(seed_x - 1, -1, -1):
        y_ref = refine(x, int(round(y_prev)), band=6)
        if y_ref is None:
            if min(pts_dict.keys()) - x > 40:
                break
            continue
        pts_dict[x] = y_ref
        y_prev = y_ref
    pts = np.array(sorted(pts_dict.items()), dtype=np.float64)
    return pts


def main() -> int:
    with open("data/calibration/match.json") as f:
        calib = json.load(f)
    cap = cv2.VideoCapture("data/clips/test_clip_120s.mp4")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(60.0 * fps))
    ok, frame = cap.read()
    cap.release()
    assert ok

    mid = frame.shape[0] // 2
    img = frame[mid:]  # bot half
    K = np.array(calib["cameras"]["bot"]["lens"]["K"], dtype=np.float64)
    D = np.array(calib["cameras"]["bot"]["lens"]["D"], dtype=np.float64)
    und = variant_whole(img, K, D)
    H, W = und.shape[:2]

    pts = trace_yellow_sideline(und, y_search=(700, 1024))
    print(f"traced yellow sideline: N={pts.shape[0]} points")
    if pts.shape[0] < 100:
        print("too few points, aborting")
        return 1

    # Global line fit
    xs, ys = pts[:, 0], pts[:, 1]
    m, c = np.polyfit(xs, ys, 1)
    resid = ys - (m * xs + c)
    print(f"  global fit: slope={m:+.4f} (angle={np.degrees(np.arctan(m)):+.2f}°) "
          f"intercept={c:.2f}")
    print(f"  residual: rms={resid.std():.2f}px min={resid.min():+.2f} "
          f"max={resid.max():+.2f}")

    # Smooth residual with a moving-average (no scipy dependency)
    def moving_average(a: np.ndarray, w: int) -> np.ndarray:
        w = min(w, max(3, len(a) // 4))
        if w % 2 == 0:
            w += 1
        kernel = np.ones(w, dtype=np.float64) / w
        # reflect-pad to avoid edge collapse
        pad = w // 2
        padded = np.concatenate([a[pad:0:-1], a, a[-2:-pad - 2:-1]])
        return np.convolve(padded, kernel, mode="valid")[:len(a)]

    resid_smooth = moving_average(resid, 51)
    dr_dx = np.gradient(resid_smooth, xs)
    d2r_dx2 = np.gradient(dr_dx, xs)

    # Peak of |resid| gives max bow location
    peak_idx = int(np.argmax(np.abs(resid_smooth)))
    peak_x = xs[peak_idx]
    peak_y = ys[peak_idx]
    peak_yn = (peak_y - K[1, 2]) / K[1, 1]
    print(f"  max residual: x={peak_x:.0f} y={peak_y:.0f} yn={peak_yn:+.3f} "
          f"resid={resid_smooth[peak_idx]:+.2f}px")

    # Peak of |d2r/dx2| gives sharpest curvature change (seam signature)
    # Only consider interior points (avoid edge artifacts)
    margin = 30
    int_slice = slice(margin, -margin)
    peak2_idx_rel = int(np.argmax(np.abs(d2r_dx2[int_slice])))
    peak2_idx = margin + peak2_idx_rel
    peak2_x = xs[peak2_idx]
    peak2_y = ys[peak2_idx]
    peak2_yn = (peak2_y - K[1, 2]) / K[1, 1]
    print(f"  sharpest curvature change: x={peak2_x:.0f} y={peak2_y:.0f} "
          f"yn={peak2_yn:+.3f} d2r/dx2={d2r_dx2[peak2_idx]:+.2e}")

    # Build visualization
    vis_height = 700
    vis = np.full((vis_height + H + 20, W, 3), 30, dtype=np.uint8)
    # Top panel: plot residual vs x
    plot_h = vis_height
    margin_y = 30
    plot_top = margin_y
    plot_bot = plot_h - margin_y
    r_max = float(np.max(np.abs(resid_smooth))) * 1.2 + 1.0

    def yscale(r):
        return int(plot_top + (plot_h - 2 * margin_y) * (0.5 - r / (2 * r_max)))
    # Zero line
    y_zero = yscale(0.0)
    cv2.line(vis, (0, y_zero), (W - 1, y_zero), (80, 80, 80), 1, cv2.LINE_AA)
    # Y axis labels (residual in px)
    for r in [-20, -10, -5, 0, 5, 10, 20]:
        if abs(r) > r_max:
            continue
        y = yscale(r)
        cv2.line(vis, (0, y), (20, y), (60, 60, 60), 1)
        cv2.putText(vis, f"{r:+d}", (24, y + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1,
                    cv2.LINE_AA)
    # Plot raw residual (dim)
    prev = None
    for i in range(len(xs)):
        x = int(xs[i])
        y = yscale(resid[i])
        if prev is not None:
            cv2.line(vis, prev, (x, y), (140, 140, 140), 1, cv2.LINE_AA)
        prev = (x, y)
    # Plot smoothed residual (bright yellow)
    prev = None
    for i in range(len(xs)):
        x = int(xs[i])
        y = yscale(resid_smooth[i])
        if prev is not None:
            cv2.line(vis, prev, (x, y), (0, 255, 255), 2, cv2.LINE_AA)
        prev = (x, y)
    # Mark peaks
    cv2.circle(vis, (int(peak_x), yscale(resid_smooth[peak_idx])),
               10, (0, 0, 255), 2)
    cv2.circle(vis, (int(peak2_x), yscale(resid_smooth[peak2_idx])),
               10, (255, 0, 255), 2)
    # Title
    cv2.rectangle(vis, (6, 6), (800, 32), (0, 0, 0), -1)
    cv2.putText(vis,
                f"BOT yellow-sideline residual from straight-line fit "
                f"(rms={resid.std():.2f}px)",
                (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                cv2.LINE_AA)

    # Bottom panel: show the undistorted image with traced line + peaks
    und_vis = und.copy()
    for i in range(0, len(xs), 5):
        x, y = int(xs[i]), int(ys[i])
        cv2.circle(und_vis, (x, y), 2, (0, 255, 255), -1)
    # Overlay the fit line
    x0_line, x1_line = int(xs.min()), int(xs.max())
    y0_line = int(m * xs.min() + c)
    y1_line = int(m * xs.max() + c)
    cv2.line(und_vis, (x0_line, y0_line), (x1_line, y1_line),
             (255, 0, 255), 1, cv2.LINE_AA)
    cv2.circle(und_vis, (int(peak_x), int(peak_y)), 16, (0, 0, 255), 2)
    cv2.circle(und_vis, (int(peak2_x), int(peak2_y)), 16, (255, 0, 255), 2)

    vis[plot_h + 20:] = und_vis

    OUT_VIS.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT_VIS), vis, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"\nwrote {OUT_VIS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
