#!/usr/bin/env python3
"""Per-line kink sweep across the undistorted BOT half.

For each detectable painted pitch line, trace its centerline and fit a
PIECEWISE-LINEAR model with ONE break point, sweeping the break x-position.
Record the best (x_break, y_break, delta_angle) per line.

Histogram of y_break values tells us:
  * One sharp peak (narrow std) → single sensor stitch seam at that y
  * Multiple peaks → multi-sensor stitch or structurally different artifact
  * Broad distribution → kinks are distributed residual, not a sharp seam
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from preview_undistort_split import variant_whole  # noqa: E402


OUT_IMG = Path("data/outputs/kink_sweep_lines.jpg")
OUT_PLOT = Path("data/outputs/kink_sweep_histogram.jpg")


def extract_line_mask(und: np.ndarray) -> np.ndarray:
    """Return a binary mask of painted pitch lines (yellow + red + white)."""
    hsv = cv2.cvtColor(und, cv2.COLOR_BGR2HSV)
    # Yellow
    m_yellow = cv2.inRange(hsv, (15, 80, 120), (40, 255, 255))
    # Red (two ranges since hue wraps at 180)
    m_red_1 = cv2.inRange(hsv, (0, 100, 100), (10, 255, 255))
    m_red_2 = cv2.inRange(hsv, (170, 100, 100), (180, 255, 255))
    # White — low saturation, high value, and clearly not grass
    m_white = cv2.inRange(hsv, (0, 0, 200), (180, 40, 255))
    mask = m_yellow | m_red_1 | m_red_2 | m_white
    # Clean up: remove tiny noise, close small gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def trace_lines(mask: np.ndarray, min_len: int = 200) -> list[np.ndarray]:
    """Find connected components in the line mask and return the centerline
    (x, y_mean) of each component that's long enough in x."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    lines = []
    H, W = mask.shape
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if w < min_len or area < 500:
            continue
        if h > w * 1.1:
            # mostly vertical — skip, we want horizontal/diagonal pitch lines
            continue
        comp_mask = (labels == i).astype(np.uint8)
        # For each x column in the component's bbox, compute median y
        xs_list, ys_list = [], []
        for xx in range(x, x + w):
            col = comp_mask[:, xx]
            ys = np.flatnonzero(col)
            if ys.size < 1:
                continue
            xs_list.append(xx)
            ys_list.append(np.median(ys))
        if len(xs_list) < min_len // 4:
            continue
        pts = np.stack([np.asarray(xs_list, float),
                        np.asarray(ys_list, float)], axis=1)
        lines.append(pts)
    return lines


def piecewise_fit(pts: np.ndarray) -> dict | None:
    """Sweep break x over the middle 60% of the line, fit two lines
    separately, pick the split that minimizes total RMS residual.

    Returns dict with x_break, y_break, delta_angle_deg, rms, slopes.
    Returns None if the line is too short to fit.
    """
    pts = pts[pts[:, 0].argsort()]
    xs, ys = pts[:, 0], pts[:, 1]
    N = len(xs)
    if N < 40:
        return None
    # Sweep break candidates from 20% to 80% of the line length
    lo_idx, hi_idx = int(N * 0.2), int(N * 0.8)
    best = None
    for k in range(lo_idx, hi_idx, max(1, (hi_idx - lo_idx) // 40)):
        if k < 10 or N - k < 10:
            continue
        m1, c1 = np.polyfit(xs[:k], ys[:k], 1)
        m2, c2 = np.polyfit(xs[k:], ys[k:], 1)
        resid1 = ys[:k] - (m1 * xs[:k] + c1)
        resid2 = ys[k:] - (m2 * xs[k:] + c2)
        rms = np.sqrt(np.mean(np.concatenate([resid1, resid2]) ** 2))
        ang1 = np.degrees(np.arctan(m1))
        ang2 = np.degrees(np.arctan(m2))
        delta = ang2 - ang1
        if best is None or rms < best["rms"]:
            # Break x = intersection of the two fit lines (cleanest)
            if abs(m1 - m2) > 1e-6:
                x_break = (c2 - c1) / (m1 - m2)
            else:
                x_break = xs[k]
            y_break = m1 * x_break + c1
            best = {"k": k, "rms": rms, "m1": m1, "m2": m2,
                    "c1": c1, "c2": c2,
                    "x_break": float(x_break),
                    "y_break": float(y_break),
                    "delta_angle": float(delta),
                    "ang1": float(ang1), "ang2": float(ang2)}
    # Also compute baseline (single-line fit) residual for comparison
    m0, c0 = np.polyfit(xs, ys, 1)
    baseline_rms = float(np.sqrt(np.mean((ys - (m0 * xs + c0)) ** 2)))
    if best is not None:
        best["baseline_rms"] = baseline_rms
        best["improvement"] = baseline_rms - best["rms"]
        best["N"] = N
    return best


def main() -> int:
    with open("data/calibration/match.json") as f:
        calib = json.load(f)
    cap = cv2.VideoCapture("data/clips/test_clip_120s.mp4")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(60.0 * fps))
    ok, frame = cap.read()
    cap.release()
    assert ok

    results_all_halves = {}
    vis_panels = []
    for half_name, row_slice in [("top", slice(0, frame.shape[0] // 2)),
                                  ("bot", slice(frame.shape[0] // 2, None))]:
        img = frame[row_slice]
        K = np.array(calib["cameras"][half_name]["lens"]["K"], dtype=np.float64)
        D = np.array(calib["cameras"][half_name]["lens"]["D"], dtype=np.float64)
        und = variant_whole(img, K, D)
        H, W = und.shape[:2]
        print(f"\n[{half_name}] undistorted shape: {W}x{H}, "
              f"cy={K[1,2]:.2f} fy={K[1,1]:.2f}")

        mask = extract_line_mask(und)
        lines = trace_lines(mask, min_len=300)
        print(f"  detected {len(lines)} candidate lines (min_len=300)")

        results = []
        for i, pts in enumerate(lines):
            fit = piecewise_fit(pts)
            if fit is None:
                continue
            # Only accept fits where the split actually HELPS (not trivial)
            if fit["baseline_rms"] < 0.8:
                continue  # line is already straight — no kink to find
            if fit["improvement"] < 0.3:
                continue  # split didn't help much
            results.append(fit)
            print(f"  line {i}: N={fit['N']} baseline_rms={fit['baseline_rms']:.2f} "
                  f"fit_rms={fit['rms']:.2f} Δ={fit['improvement']:+.2f} | "
                  f"break=({fit['x_break']:.0f},{fit['y_break']:.0f}) "
                  f"Δangle={fit['delta_angle']:+.2f}° "
                  f"yn={(fit['y_break']-K[1,2])/K[1,1]:+.3f}")
        results_all_halves[half_name] = (K, results)

        # Visualization: draw detected lines + kink points
        vis = und.copy()
        # Overlay mask as dim red so we can see what was detected
        overlay = np.zeros_like(vis)
        overlay[:, :, 2] = mask  # red channel
        vis = cv2.addWeighted(vis, 1.0, overlay, 0.25, 0.0)
        for i, pts in enumerate(lines):
            if len(pts) > 1:
                for j in range(len(pts) - 1):
                    p1 = (int(pts[j, 0]), int(pts[j, 1]))
                    p2 = (int(pts[j + 1, 0]), int(pts[j + 1, 1]))
                    cv2.line(vis, p1, p2, (0, 255, 255), 1, cv2.LINE_AA)
        for fit in results:
            x, y = int(fit["x_break"]), int(fit["y_break"])
            cv2.circle(vis, (x, y), 10, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.circle(vis, (x, y), 2, (0, 0, 255), -1, cv2.LINE_AA)
        # Label
        cv2.rectangle(vis, (6, 6), (330, 40), (0, 0, 0), -1)
        cv2.putText(vis, f"{half_name}: detected lines + kink points",
                    (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 1, cv2.LINE_AA)
        vis_panels.append(vis)

    # Combine visualizations
    combined = np.vstack(vis_panels)
    OUT_IMG.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT_IMG), combined, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"\nwrote {OUT_IMG}")

    # Histogram of y_break per lens
    print("\n" + "=" * 70)
    print("Y-break distribution:")
    print("=" * 70)
    for half_name, (K, results) in results_all_halves.items():
        if not results:
            print(f"  [{half_name}] no qualifying lines found")
            continue
        ys = np.array([r["y_break"] for r in results])
        yns = (ys - K[1, 2]) / K[1, 1]
        deltas = np.array([r["delta_angle"] for r in results])
        print(f"  [{half_name}] N={len(ys)}")
        print(f"    y_break: min={ys.min():.0f} max={ys.max():.0f} "
              f"median={np.median(ys):.0f} mean={ys.mean():.0f} "
              f"std={ys.std():.1f}")
        print(f"    yn     : min={yns.min():+.3f} max={yns.max():+.3f} "
              f"median={np.median(yns):+.3f} mean={yns.mean():+.3f} "
              f"std={yns.std():.3f}")
        print(f"    Δangle : min={deltas.min():+.2f}° max={deltas.max():+.2f}° "
              f"median={np.median(deltas):+.2f}° mean={deltas.mean():+.2f}°")
        # Bin and find peaks
        bins = np.arange(0, 1050, 25)
        hist, edges = np.histogram(ys, bins=bins)
        if hist.max() >= 2:
            print(f"    histogram (bin=25px, counts >=2):")
            for i, c in enumerate(hist):
                if c >= 2:
                    print(f"      y=[{int(edges[i])}..{int(edges[i+1])}): "
                          f"{'#' * int(c)} ({c})")

    # Combined ASCII histogram across both lenses in yn space
    print("\n" + "=" * 70)
    print("Combined yn histogram (both lenses):")
    print("=" * 70)
    all_yns = []
    for half_name, (K, results) in results_all_halves.items():
        for r in results:
            yn = (r["y_break"] - K[1, 2]) / K[1, 1]
            all_yns.append(yn)
    if all_yns:
        all_yns = np.array(all_yns)
        bin_w = 0.02
        bins = np.arange(all_yns.min() - bin_w, all_yns.max() + bin_w, bin_w)
        hist, edges = np.histogram(all_yns, bins=bins)
        for i, c in enumerate(hist):
            if c >= 1:
                bar = "#" * int(c)
                print(f"    yn=[{edges[i]:+.3f}..{edges[i+1]:+.3f}): {bar}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
