#!/usr/bin/env python3
"""Per-line kink sweep v2 — cleaner line detection.

Strategy:
  1. Undistort (baseline K+D).
  2. Build narrow masks per painted-line color: thin yellow, thin white,
     thin blue — no red (red is giant filled running-track region).
  3. Skeletonize + filter by component shape to keep only thin, long,
     approximately-horizontal line centerlines.
  4. For each line, compute the local slope in a sliding window along x.
  5. Plot |slope change| vs y for every line; overlay all lines.

If there's a sharp seam, all lines will show their slope-change peak at
the SAME y. If the residual is distributed, peaks will be all over.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from preview_undistort_split import variant_whole  # noqa: E402


OUT_VIS = Path("data/outputs/kink_sweep_v2_vis.jpg")
OUT_CURVE = Path("data/outputs/kink_sweep_v2_curve.jpg")


def thin_line_mask(und: np.ndarray) -> np.ndarray:
    """Return a binary mask of THIN painted lines only.
    Trick: take yellow|white|blue mask, then KEEP only pixels whose local
    vertical extent is small (≤ 12 px). This kills big filled regions like
    the red running track.
    """
    hsv = cv2.cvtColor(und, cv2.COLOR_BGR2HSV)
    m_yellow = cv2.inRange(hsv, (15, 120, 150), (40, 255, 255))
    m_white = cv2.inRange(hsv, (0, 0, 210), (180, 35, 255))
    m_blue = cv2.inRange(hsv, (95, 100, 100), (125, 255, 255))
    raw = m_yellow | m_white | m_blue
    # Thin-ness check: for each pixel, count vertical neighbors that are
    # also mask-positive. If > 12, it's a filled region, drop it.
    vert_sum = cv2.boxFilter(raw.astype(np.float32), -1, (1, 13),
                              normalize=False)
    thin = (raw > 0) & (vert_sum <= 12 * 255)
    return thin.astype(np.uint8) * 255


def detect_line_segments(mask: np.ndarray,
                          min_len: int = 200) -> list[tuple[int, int, int, int]]:
    """Detect long straight line segments in mask using HoughLinesP."""
    edges = cv2.Canny(mask, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 720, 80,
                            minLineLength=min_len, maxLineGap=20)
    if lines is None:
        return []
    # Filter to near-horizontal/diagonal (|slope| reasonable)
    out = []
    for ln in lines[:, 0]:
        x1, y1, x2, y2 = ln
        if abs(x2 - x1) < 50:
            continue  # vertical
        slope = abs((y2 - y1) / (x2 - x1 + 1e-9))
        if slope > 2.0:
            continue  # too steep, probably a fence/post
        out.append((int(x1), int(y1), int(x2), int(y2)))
    return out


def group_colinear_segments(segs: list[tuple[int, int, int, int]],
                             angle_tol_deg: float = 5.0,
                             c_tol: float = 40.0
                             ) -> list[list[tuple[int, int, int, int]]]:
    """Group line segments whose slope and y-intercept are close.

    Two segments belong to the same painted line if their slopes differ
    by < angle_tol AND their extrapolated y-intercepts differ by < c_tol.
    """
    groups: list[list[tuple]] = []
    meta: list[tuple[float, float]] = []  # (angle, c) of group reference
    for seg in segs:
        x1, y1, x2, y2 = seg
        m = (y2 - y1) / (x2 - x1 + 1e-9)
        ang = np.degrees(np.arctan(m))
        c = y1 - m * x1
        placed = False
        for g_idx, (g_ang, g_c) in enumerate(meta):
            if (abs(ang - g_ang) < angle_tol_deg and
                    abs(c - g_c) < c_tol):
                groups[g_idx].append(seg)
                placed = True
                break
        if not placed:
            groups.append([seg])
            meta.append((ang, c))
    return groups


def find_kink_from_group(group: list[tuple[int, int, int, int]]
                          ) -> dict | None:
    """If a group has 2+ segments, find whether two of them are both long
    and meet at a clear break."""
    if len(group) < 2:
        return None
    # Sort segments by length, take the two longest
    sorted_g = sorted(
        group,
        key=lambda s: (s[2] - s[0]) ** 2 + (s[3] - s[1]) ** 2,
        reverse=True,
    )
    s1, s2 = sorted_g[:2]
    # Fit lines to each
    x1a, y1a, x2a, y2a = s1
    x1b, y1b, x2b, y2b = s2
    m1 = (y2a - y1a) / (x2a - x1a + 1e-9)
    c1 = y1a - m1 * x1a
    m2 = (y2b - y1b) / (x2b - x1b + 1e-9)
    c2 = y1b - m2 * x1b
    ang1 = np.degrees(np.arctan(m1))
    ang2 = np.degrees(np.arctan(m2))
    delta = ang2 - ang1
    if abs(delta) < 0.3:
        return None  # too small to matter
    if abs(m1 - m2) < 1e-6:
        return None
    x_kink = (c2 - c1) / (m1 - m2)
    y_kink = m1 * x_kink + c1
    # Kink must be WITHIN the image bounds roughly
    if not (-50 <= x_kink <= 2150):
        return None
    if not (-50 <= y_kink <= 1100):
        return None
    # And near the endpoints of the two segments (they should meet there)
    # Compute closest-point distance from x_kink to each segment's span
    span1 = (min(x1a, x2a), max(x1a, x2a))
    span2 = (min(x1b, x2b), max(x1b, x2b))

    def near_edge(x, span):
        # distance to nearer endpoint of [lo, hi]
        return min(abs(x - span[0]), abs(x - span[1]))
    if near_edge(x_kink, span1) > 300 and near_edge(x_kink, span2) > 300:
        return None  # kink too far from both segments — not a real meeting
    return {
        "x_kink": float(x_kink),
        "y_kink": float(y_kink),
        "ang1": float(ang1),
        "ang2": float(ang2),
        "delta": float(delta),
    }


def main() -> int:
    with open("data/calibration/match.json") as f:
        calib = json.load(f)
    cap = cv2.VideoCapture("data/clips/test_clip_120s.mp4")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(60.0 * fps))
    ok, frame = cap.read()
    cap.release()
    assert ok
    vis_halves = []
    all_kinks = {}
    for half_name, row_slice in [("top", slice(0, frame.shape[0] // 2)),
                                  ("bot", slice(frame.shape[0] // 2, None))]:
        img = frame[row_slice]
        K = np.array(calib["cameras"][half_name]["lens"]["K"], dtype=np.float64)
        D = np.array(calib["cameras"][half_name]["lens"]["D"], dtype=np.float64)
        und = variant_whole(img, K, D)
        H, W = und.shape[:2]
        mask = thin_line_mask(und)
        segs = detect_line_segments(mask, min_len=180)
        groups = group_colinear_segments(segs)
        print(f"\n[{half_name}] undist {W}x{H}  cy={K[1,2]:.2f} fy={K[1,1]:.2f}")
        print(f"  {len(segs)} Hough segments, {len(groups)} groups")

        kinks = []
        for g in groups:
            if len(g) < 2:
                continue
            k = find_kink_from_group(g)
            if k is not None:
                kinks.append(k)
        print(f"  {len(kinks)} kink candidates")
        for k in kinks:
            yn = (k['y_kink'] - K[1, 2]) / K[1, 1]
            print(f"    kink at ({k['x_kink']:6.0f}, {k['y_kink']:6.0f}) "
                  f"yn={yn:+.3f}  Δangle={k['delta']:+.2f}° "
                  f"({k['ang1']:+.2f}° -> {k['ang2']:+.2f}°)")
        all_kinks[half_name] = (K, kinks)

        # Visualization: overlay mask (blue), segments (yellow), kinks (red)
        vis = und.copy()
        mask_bgr = np.zeros_like(vis)
        mask_bgr[:, :, 0] = mask  # blue channel
        vis = cv2.addWeighted(vis, 1.0, mask_bgr, 0.35, 0.0)
        for x1, y1, x2, y2 in segs:
            cv2.line(vis, (x1, y1), (x2, y2), (0, 255, 255), 1, cv2.LINE_AA)
        for k in kinks:
            x = int(round(k["x_kink"]))
            y = int(round(k["y_kink"]))
            cv2.circle(vis, (x, y), 14, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.putText(vis, f"{k['delta']:+.1f}°", (x + 16, y + 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1,
                        cv2.LINE_AA)
        cv2.rectangle(vis, (6, 6), (380, 40), (0, 0, 0), -1)
        cv2.putText(vis, f"{half_name}: Hough segs + paired kinks",
                    (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 1, cv2.LINE_AA)
        vis_halves.append(vis)

    combined = np.vstack(vis_halves)
    OUT_VIS.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT_VIS), combined, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"\nwrote {OUT_VIS}")

    # Summary histogram
    print("\n" + "=" * 70)
    print("KINK POSITION SUMMARY (yn coord, both lenses):")
    print("=" * 70)
    all_yns = []
    all_y_px = []
    for half_name, (K, kinks) in all_kinks.items():
        for k in kinks:
            yn = (k["y_kink"] - K[1, 2]) / K[1, 1]
            all_yns.append(yn)
            all_y_px.append(k["y_kink"])
    if not all_yns:
        print("  no kinks detected")
        return 0
    all_yns = np.array(all_yns)
    all_y_px = np.array(all_y_px)
    print(f"  N={len(all_yns)}")
    print(f"  y_px: min={all_y_px.min():.0f} max={all_y_px.max():.0f} "
          f"median={np.median(all_y_px):.0f} std={all_y_px.std():.1f}")
    print(f"  yn  : min={all_yns.min():+.3f} max={all_yns.max():+.3f} "
          f"median={np.median(all_yns):+.3f} std={all_yns.std():.3f}")
    print("\nHistogram (bin=25 px y):")
    bins = np.arange(0, 1050, 25)
    hist, edges = np.histogram(all_y_px, bins=bins)
    for i, c in enumerate(hist):
        if c >= 1:
            print(f"    y=[{int(edges[i]):4d}..{int(edges[i+1]):4d}): "
                  f"{'#' * int(c)} ({c})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
