#!/usr/bin/env python3
"""Trace MULTIPLE painted pitch lines, each at different y bands in the
BOT-half undistorted image, and plot each line's residual from a
straight-line fit on a shared y axis.

If there's a sharp seam at some y_seam, lines that cross y_seam will
show a discontinuity / bend in their residual AT that y_seam.
Lines that don't cross y_seam will be relatively straight.

Multi-color target lines in the bot half:
  - white   ~y=470 (midfield / penalty-box line)
  - blue    ~y=590-620 (between penalty-box and sideline)
  - red     ~y=640-680
  - yellow  ~y=800-1024 (foreground sideline)

We pick one line per color band and trace each independently.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from preview_undistort_split import variant_whole  # noqa: E402


OUT_VIS = Path("data/outputs/multi_line_residual.jpg")


def score_color(hsv: np.ndarray, color: str) -> np.ndarray:
    h = hsv[:, :, 0].astype(np.int16)
    s = hsv[:, :, 1].astype(np.int16)
    v = hsv[:, :, 2].astype(np.int16)
    if color == "yellow":
        mask = (h >= 18) & (h <= 35) & (s > 150) & (v > 150)
    elif color == "white":
        mask = (s < 40) & (v > 200)
    elif color == "blue":
        mask = (h >= 95) & (h <= 125) & (s > 100) & (v > 80)
    elif color == "red":
        mask = (((h <= 8) | (h >= 172)) & (s > 120) & (v > 100))
    else:
        raise ValueError(color)
    return np.where(mask, s.astype(np.int32) + v.astype(np.int32), 0)


def trace_contig(score: np.ndarray, seed_xy: tuple[int, int],
                  band: int = 6, min_score: int = 150) -> np.ndarray:
    """Trace a contiguous colored line starting from seed_xy, walking
    left/right constrained to ±band in y."""
    H, W = score.shape
    seed_x, seed_y = seed_xy
    # Refine seed y in a ±20 window
    sy_lo = max(0, seed_y - 20)
    sy_hi = min(H, seed_y + 20)
    local = score[sy_lo:sy_hi, seed_x]
    if local.max() < min_score:
        return np.empty((0, 2), dtype=np.float64)
    seed_y_refined = sy_lo + int(np.argmax(local))

    def refine(x: int, y_hint: int) -> float | None:
        y_lo = max(0, y_hint - band)
        y_hi = min(H, y_hint + band + 1)
        col = score[y_lo:y_hi, x]
        if col.sum() == 0 or col.max() < min_score:
            return None
        ys_local = np.arange(y_lo, y_hi, dtype=np.float64)
        return float((col * ys_local).sum() / col.sum())

    pts = {seed_x: float(seed_y_refined)}
    y_prev = seed_y_refined
    for x in range(seed_x + 1, W):
        y_ref = refine(x, int(round(y_prev)))
        if y_ref is None:
            if x - max(pts.keys()) > 30:
                break
            continue
        pts[x] = y_ref
        y_prev = y_ref
    y_prev = seed_y_refined
    for x in range(seed_x - 1, -1, -1):
        y_ref = refine(x, int(round(y_prev)))
        if y_ref is None:
            if min(pts.keys()) - x > 30:
                break
            continue
        pts[x] = y_ref
        y_prev = y_ref
    return np.array(sorted(pts.items()), dtype=np.float64)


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
    img = frame[mid:]
    K = np.array(calib["cameras"]["bot"]["lens"]["K"], dtype=np.float64)
    D = np.array(calib["cameras"]["bot"]["lens"]["D"], dtype=np.float64)
    und = variant_whole(img, K, D)
    H, W = und.shape[:2]
    hsv = cv2.cvtColor(und, cv2.COLOR_BGR2HSV)

    # Seeds: (color, seed_x, seed_y, label)
    seeds = [
        # Use median horizontal column (x=1024) and pick each color's
        # dominant y in a y-band, to auto-locate seeds.
    ]

    # Auto-locate seeds: for each color, find the y in x=1024 with the
    # strongest score in distinct y bands, so we get DIFFERENT lines
    colors = ["white", "blue", "red", "yellow"]
    seed_x = 1024
    band_ranges = {
        "white": (380, 560),
        "blue": (500, 680),
        "red": (550, 780),
        "yellow": (780, 1020),
    }
    traced = []
    for color in colors:
        score = score_color(hsv, color)
        y0, y1 = band_ranges[color]
        col_slice = score[y0:y1, seed_x]
        if col_slice.max() < 150:
            # try a wider seed search
            found = False
            for sx in range(seed_x - 400, seed_x + 400, 40):
                if not (0 <= sx < W):
                    continue
                col_sl = score[y0:y1, sx]
                if col_sl.max() >= 150:
                    seed_y = y0 + int(np.argmax(col_sl))
                    pts = trace_contig(score, (sx, seed_y))
                    if pts.shape[0] > 150:
                        traced.append((color, pts))
                        found = True
                        break
            if not found:
                print(f"  [{color}] seed not found")
            continue
        seed_y = y0 + int(np.argmax(col_slice))
        pts = trace_contig(score, (seed_x, seed_y))
        if pts.shape[0] < 100:
            print(f"  [{color}] too few points ({pts.shape[0]}), skipping")
            continue
        traced.append((color, pts))

    # Fit each and compute residuals
    print(f"\n{'color':7s} {'N':>4s} {'x_span':>12s} {'y_mean':>6s} "
          f"{'yn_mean':>8s} {'slope':>7s} {'rms':>7s} {'max|r|':>7s} "
          f"{'peak_y':>7s}")
    print("-" * 86)

    # Build a visualization with all residual curves on the same plot
    plot_h = 640
    plot_margin = 40
    plot_w = W
    plot = np.full((plot_h, plot_w, 3), 25, dtype=np.uint8)

    # Y-axis: residual in pixels
    r_max = 10.0
    for r in [-8, -4, 0, 4, 8]:
        y = int(plot_margin + (plot_h - 2 * plot_margin) * (0.5 - r / (2 * r_max)))
        color_ax = (120, 120, 120) if r != 0 else (180, 180, 180)
        cv2.line(plot, (0, y), (W - 1, y), color_ax, 1, cv2.LINE_AA)
        cv2.putText(plot, f"{r:+d}px", (8, y - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1,
                    cv2.LINE_AA)

    color_bgr = {
        "white": (230, 230, 230),
        "blue": (255, 150, 50),
        "red": (50, 50, 240),
        "yellow": (0, 230, 230),
    }

    legend_y = 30
    for color, pts in traced:
        xs, ys = pts[:, 0], pts[:, 1]
        m, c = np.polyfit(xs, ys, 1)
        resid = ys - (m * xs + c)
        yn_mean = float(((ys.mean() - K[1, 2]) / K[1, 1]))
        peak_idx = int(np.argmax(np.abs(resid)))
        peak_y = ys[peak_idx]
        print(f"{color:7s} {len(xs):4d} "
              f"[{xs.min():5.0f},{xs.max():5.0f}] "
              f"{ys.mean():6.0f} "
              f"{yn_mean:+8.3f} "
              f"{m:+7.3f} "
              f"{resid.std():7.2f} "
              f"{np.abs(resid).max():7.2f} "
              f"{peak_y:7.0f}")

        # Plot residual vs x (use color)
        prev = None
        for i in range(len(xs)):
            x = int(xs[i])
            y = int(plot_margin + (plot_h - 2 * plot_margin)
                   * (0.5 - resid[i] / (2 * r_max)))
            y = max(0, min(plot_h - 1, y))
            if prev is not None:
                cv2.line(plot, prev, (x, y), color_bgr[color], 2, cv2.LINE_AA)
            prev = (x, y)
        # Legend entry
        cv2.rectangle(plot, (W - 260, legend_y - 12), (W - 240, legend_y),
                      color_bgr[color], -1)
        cv2.putText(plot,
                    f"{color}  (y_mean={ys.mean():.0f}, "
                    f"yn={yn_mean:+.2f}, rms={resid.std():.1f})",
                    (W - 230, legend_y - 1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    color_bgr[color], 1, cv2.LINE_AA)
        legend_y += 18

    cv2.rectangle(plot, (8, 6), (900, 30), (0, 0, 0), -1)
    cv2.putText(plot,
                "BOT multi-line residual from straight-line fit vs x",
                (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                cv2.LINE_AA)

    # Also overlay traces on the undistorted image
    und_vis = und.copy()
    for color, pts in traced:
        for i in range(0, len(pts), 3):
            x, y = int(pts[i, 0]), int(pts[i, 1])
            cv2.circle(und_vis, (x, y), 2, color_bgr[color], -1)
    # Draw the y_seam candidates from the user (610 and 766)
    for y_mark, lbl in [(610, "y=610"), (766, "y=766")]:
        cv2.line(und_vis, (0, y_mark), (W - 1, y_mark),
                 (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(und_vis, lbl, (W - 100, y_mark - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1,
                    cv2.LINE_AA)

    combined = np.vstack([plot,
                          np.full((12, W, 3), 30, dtype=np.uint8),
                          und_vis])
    OUT_VIS.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT_VIS), combined, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"\nwrote {OUT_VIS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
