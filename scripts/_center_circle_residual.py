#!/usr/bin/env python3
"""Trace the yellow CENTER CIRCLE in halftime_top_undist.jpg, fit a best-fit
ellipse (RANSAC), and plot radial residual vs ellipse-angle AND vs image y.

A painted circle on flat grass projects to a smooth ellipse under any
well-behaved perspective+lens model. A localized bend at a specific y is
direct evidence of a two-sensor stitch seam at that y — tracing lines
(as we did before) misses this because our traces couldn't cross y=610.

The center-circle ROI (identified from the gridded preview):
  x in [1280, 1600], y in [390, 640]   (top-lens full-res 2048x1024)

We use RANSAC so a few stray yellow pixels (players, far sidelines) don't
wreck the fit.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


IMG_PATH = Path("data/outputs/halftime_top_undist.jpg")
OUT_VIS = Path("data/outputs/center_circle_residual.jpg")

# ROI around the yellow center circle. From the gridded preview, the ring
# spans roughly x=[1260, 1800] and y=[390, 640]. Be generous here.
ROI = (1240, 380, 620, 280)  # x, y, w, h  (full-res 2048x1024 coords)

# Yellow paint HSV — broader range to catch the whole ring including
# shaded/washed-out portions. We'll RANSAC away stray non-ring pixels.
YELLOW_H_LO, YELLOW_H_HI = 15, 36
YELLOW_S_LO = 70
YELLOW_V_LO = 130


def yellow_mask_in_roi(img: np.ndarray, roi: tuple[int, int, int, int]
                        ) -> tuple[np.ndarray, np.ndarray]:
    """Return (full-image mask restricted to ROI, ROI-cropped mask)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv,
                     (YELLOW_H_LO, YELLOW_S_LO, YELLOW_V_LO),
                     (YELLOW_H_HI, 255, 255))
    x, y, w, h = roi
    full = np.zeros_like(m)
    full[y:y + h, x:x + w] = m[y:y + h, x:x + w]
    # Close small gaps along the ring, then drop isolated specks
    k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    full = cv2.morphologyEx(full, cv2.MORPH_CLOSE, k3, iterations=2)
    k2 = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    full = cv2.morphologyEx(full, cv2.MORPH_OPEN, k2, iterations=1)
    return full, full[y:y + h, x:x + w]


def residuals_vs_ellipse(pts: np.ndarray,
                          ell: tuple[tuple[float, float],
                                     tuple[float, float], float]
                          ) -> tuple[np.ndarray, np.ndarray]:
    """Signed radial residual per point. Positive = outside ellipse."""
    (cx, cy), (d1, d2), ang_deg = ell
    a = d1 / 2.0  # NOTE: OpenCV fitEllipse returns full-axis lengths.
    b = d2 / 2.0
    ang = np.deg2rad(ang_deg)
    ca, sa = np.cos(ang), np.sin(ang)
    dx = pts[:, 0] - cx
    dy = pts[:, 1] - cy
    xr = ca * dx + sa * dy
    yr = -sa * dx + ca * dy
    theta = np.arctan2(yr, xr)
    # Radius of the ellipse at this polar angle
    r_ell = (a * b) / np.sqrt((b * np.cos(theta)) ** 2
                                + (a * np.sin(theta)) ** 2)
    r_pt = np.sqrt(xr * xr + yr * yr)
    return theta, r_pt - r_ell


def ransac_ellipse(pts: np.ndarray, iters: int = 300,
                    inlier_thresh: float = 2.0,
                    rng: np.random.Generator | None = None
                    ) -> tuple[tuple[tuple[float, float],
                                      tuple[float, float], float],
                                np.ndarray]:
    """RANSAC ellipse fit. Samples 6 points per hypothesis (minimum for
    ellipse), computes residuals, counts inliers within inlier_thresh px,
    returns the fit with most inliers (refit on all inliers at the end)."""
    if rng is None:
        rng = np.random.default_rng(0)
    N = pts.shape[0]
    if N < 20:
        raise ValueError(f"need ≥20 points, got {N}")
    pts32 = pts.astype(np.float32).reshape(-1, 1, 2)

    best_inliers = np.zeros(N, dtype=bool)
    best_count = 0
    best_ell = None
    sample_size = max(6, int(0.05 * N))
    for _ in range(iters):
        idx = rng.choice(N, size=sample_size, replace=False)
        sample = pts32[idx]
        try:
            ell = cv2.fitEllipse(sample)
        except cv2.error:
            continue
        _, resid = residuals_vs_ellipse(pts, ell)
        inl = np.abs(resid) <= inlier_thresh
        count = int(inl.sum())
        if count > best_count:
            best_count = count
            best_inliers = inl
            best_ell = ell
    # Final refit on inliers
    if best_ell is None or best_count < 20:
        # Fall back to fitting on all points
        best_ell = cv2.fitEllipse(pts32)
        _, resid = residuals_vs_ellipse(pts, best_ell)
        best_inliers = np.abs(resid) <= (inlier_thresh * 3)
    inlier_pts = pts[best_inliers]
    best_ell = cv2.fitEllipse(inlier_pts.astype(np.float32).reshape(-1, 1, 2))
    return best_ell, best_inliers


def main() -> int:
    img = cv2.imread(str(IMG_PATH))
    H, W = img.shape[:2]
    print(f"undist top: {W}x{H}")
    print(f"ROI: x=[{ROI[0]},{ROI[0]+ROI[2]}] "
          f"y=[{ROI[1]},{ROI[1]+ROI[3]}]")

    full_mask, _ = yellow_mask_in_roi(img, ROI)
    ys, xs = np.where(full_mask > 0)
    all_pts = np.column_stack([xs.astype(np.float64),
                                ys.astype(np.float64)])
    print(f"yellow pixels in ROI: {all_pts.shape[0]}")

    if all_pts.shape[0] < 100:
        print("too few yellow pixels, aborting")
        return 1

    ell, inliers = ransac_ellipse(all_pts, iters=500, inlier_thresh=2.0)
    (cx, cy), (d1, d2), ang_deg = ell
    a = d1 / 2.0
    b = d2 / 2.0
    N_in = int(inliers.sum())
    print(f"RANSAC ellipse: center=({cx:.1f},{cy:.1f}) "
          f"semi=({a:.1f},{b:.1f}) angle={ang_deg:.2f}°  "
          f"inliers={N_in}/{all_pts.shape[0]}")

    in_pts = all_pts[inliers]
    theta, resid = residuals_vs_ellipse(in_pts, ell)
    print(f"residual (inliers only): N={N_in} "
          f"mean={resid.mean():+.3f}px  rms={resid.std():.3f}px  "
          f"min={resid.min():+.2f}px  max={resid.max():+.2f}px  "
          f"max|r|={np.abs(resid).max():.2f}px")

    # Bin residuals by y, and by angle. Key diagnostic: residual vs y.
    ys_pt = in_pts[:, 1]
    y_min, y_max = float(ys_pt.min()), float(ys_pt.max())
    print(f"y span: [{y_min:.1f}, {y_max:.1f}]")

    ny = 60
    y_bins = np.linspace(y_min, y_max, ny + 1)
    y_mean = np.full(ny, np.nan)
    y_med = np.full(ny, np.nan)
    y_count = np.zeros(ny)
    for b_i in range(ny):
        sel = (ys_pt >= y_bins[b_i]) & (ys_pt < y_bins[b_i + 1])
        if b_i == ny - 1:
            sel = (ys_pt >= y_bins[b_i]) & (ys_pt <= y_bins[b_i + 1])
        if sel.sum() < 3:
            continue
        y_mean[b_i] = resid[sel].mean()
        y_med[b_i] = np.median(resid[sel])
        y_count[b_i] = sel.sum()

    print("\nresid vs y (bin mean, median):")
    for b_i in range(ny):
        if y_count[b_i] == 0:
            continue
        yc = 0.5 * (y_bins[b_i] + y_bins[b_i + 1])
        bar_n = int(round(abs(y_mean[b_i]) * 4))
        bar = ("+" if y_mean[b_i] >= 0 else "-") * bar_n
        star = " **" if abs(yc - 610) < 5 else ""
        print(f"  y={yc:6.1f}  mean={y_mean[b_i]:+6.2f}  "
              f"med={y_med[b_i]:+6.2f}  N={int(y_count[b_i]):4d}  "
              f"{bar}{star}")

    # ------------ Visualization ------------
    # Panel A: ROI with the fit ellipse (magenta), inlier points (yellow),
    # outlier points (red), candidate seam line (cyan).
    x0, y0, w_roi, h_roi = ROI
    roi_vis = img[y0:y0 + h_roi, x0:x0 + w_roi].copy()
    # Dim the background a bit
    roi_vis = (roi_vis.astype(np.float32) * 0.75).astype(np.uint8)
    # Draw inliers
    out_pts = all_pts[~inliers]
    for p in out_pts:
        px, py = int(p[0] - x0), int(p[1] - y0)
        if 0 <= px < w_roi and 0 <= py < h_roi:
            roi_vis[py, px] = (0, 0, 230)
    for p in in_pts:
        px, py = int(p[0] - x0), int(p[1] - y0)
        if 0 <= px < w_roi and 0 <= py < h_roi:
            roi_vis[py, px] = (0, 230, 230)
    # Draw the fitted ellipse
    cv2.ellipse(roi_vis, ((cx - x0, cy - y0), (d1, d2), ang_deg),
                (255, 0, 255), 1, cv2.LINE_AA)
    cv2.circle(roi_vis, (int(cx - x0), int(cy - y0)), 3,
               (255, 0, 255), -1)
    # Candidate seam line(s)
    for y_mark, lbl, col in [(610, "y=610", (255, 200, 0)),
                              (766, "y=766", (255, 200, 0))]:
        y_local = y_mark - y0
        if 0 <= y_local < h_roi:
            cv2.line(roi_vis, (0, y_local), (w_roi - 1, y_local),
                     col, 1, cv2.LINE_AA)
            cv2.putText(roi_vis, lbl, (8, y_local - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1,
                        cv2.LINE_AA)
    cv2.rectangle(roi_vis, (8, 8), (500, 36), (0, 0, 0), -1)
    cv2.putText(roi_vis,
                f"Center-circle ROI  inliers={N_in}  rms={resid.std():.2f}px  "
                f"max|r|={np.abs(resid).max():.2f}px",
                (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255),
                1, cv2.LINE_AA)

    # Panel B: radial residual vs y (with candidate seam)
    pw, ph = 1100, 420
    plot = np.full((ph, pw, 3), 28, dtype=np.uint8)
    r_show = max(2.0, float(np.ceil(np.abs(resid).max())) + 0.5)
    x_pad = 60
    pad_top, pad_bot = 30, 40

    def yscale(r):
        return int(pad_top + (ph - pad_top - pad_bot)
                    * (0.5 - r / (2 * r_show)))

    def xscaleY(yim):
        return int(x_pad + (pw - x_pad - 20)
                    * (yim - y_min) / max(1e-6, (y_max - y_min)))
    # grid
    cv2.line(plot, (x_pad, yscale(0)), (pw - 20, yscale(0)),
             (110, 110, 110), 1)
    for r_t in range(-int(r_show), int(r_show) + 1):
        y_px = yscale(r_t)
        c = (55, 55, 55) if r_t != 0 else (120, 120, 120)
        cv2.line(plot, (x_pad, y_px), (pw - 20, y_px), c, 1)
        cv2.putText(plot, f"{r_t:+d}px", (4, y_px + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1,
                    cv2.LINE_AA)
    y_lo = int(np.floor(y_min / 10) * 10)
    y_hi = int(np.ceil(y_max / 10) * 10)
    for yt in range(y_lo, y_hi + 1, 20):
        x_px = xscaleY(yt)
        cv2.line(plot, (x_px, pad_top), (x_px, ph - pad_bot),
                 (55, 55, 55), 1)
        cv2.putText(plot, f"{yt}", (x_px - 14, ph - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1,
                    cv2.LINE_AA)
    # candidate seams
    for y_mark, lbl in [(610, "y=610"), (766, "y=766")]:
        if y_min <= y_mark <= y_max:
            x_px = xscaleY(y_mark)
            cv2.line(plot, (x_px, pad_top), (x_px, ph - pad_bot),
                     (0, 220, 220), 2, cv2.LINE_AA)
            cv2.putText(plot, lbl, (x_px + 4, pad_top + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 220),
                        1, cv2.LINE_AA)
    # scatter
    for i in range(0, len(resid), 2):
        x_px = xscaleY(ys_pt[i])
        y_px = yscale(resid[i])
        y_px = max(pad_top, min(ph - pad_bot, y_px))
        cv2.circle(plot, (x_px, y_px), 1, (120, 200, 120), -1)
    # bin mean (yellow)
    prev = None
    for b_i in range(ny):
        if y_count[b_i] < 3:
            prev = None
            continue
        yc = 0.5 * (y_bins[b_i] + y_bins[b_i + 1])
        x_px = xscaleY(yc)
        y_px = yscale(y_mean[b_i])
        y_px = max(pad_top, min(ph - pad_bot, y_px))
        if prev is not None:
            cv2.line(plot, prev, (x_px, y_px), (0, 255, 255), 2, cv2.LINE_AA)
        prev = (x_px, y_px)

    cv2.rectangle(plot, (4, 2), (pw - 4, 22), (0, 0, 0), -1)
    cv2.putText(plot,
                "Radial residual vs IMAGE Y  "
                "(yellow=bin mean, green=scatter, cyan=seam candidate)",
                (10, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255),
                1, cv2.LINE_AA)

    # Panel C: radial residual vs ellipse ANGLE — useful for noticing bumps
    # at specific angular positions (which map to specific y's too)
    th_deg = np.degrees(theta)
    order = np.argsort(th_deg)
    pw2, ph2 = 1100, 340
    plot2 = np.full((ph2, pw2, 3), 28, dtype=np.uint8)

    def xscaleT(t_deg):
        return int(40 + (pw2 - 60) * (t_deg + 180) / 360)

    def yscale2(r):
        return int(25 + (ph2 - 60) * (0.5 - r / (2 * r_show)))
    cv2.line(plot2, (40, yscale2(0)), (pw2 - 20, yscale2(0)),
             (110, 110, 110), 1)
    for r_t in range(-int(r_show), int(r_show) + 1):
        y_px = yscale2(r_t)
        c = (55, 55, 55) if r_t != 0 else (120, 120, 120)
        cv2.line(plot2, (40, y_px), (pw2 - 20, y_px), c, 1)
        cv2.putText(plot2, f"{r_t:+d}", (4, y_px + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1,
                    cv2.LINE_AA)
    for t in range(-180, 181, 30):
        x_px = xscaleT(t)
        cv2.line(plot2, (x_px, 25), (x_px, ph2 - 30),
                 (55, 55, 55), 1)
        cv2.putText(plot2, f"{t}", (x_px - 12, ph2 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1,
                    cv2.LINE_AA)
    # Colored scatter by y
    for i in range(len(resid)):
        tp = xscaleT(th_deg[i])
        yp = yscale2(resid[i])
        yp = max(25, min(ph2 - 30, yp))
        # color by y: blue (low y) -> red (high y)
        t_y = (ys_pt[i] - y_min) / max(1, y_max - y_min)
        col = (int(255 * (1 - t_y)), 120, int(255 * t_y))
        cv2.circle(plot2, (tp, yp), 1, col, -1)
    cv2.rectangle(plot2, (4, 2), (pw2 - 4, 22), (0, 0, 0), -1)
    cv2.putText(plot2,
                "Radial residual vs ellipse ANGLE  "
                "(scatter colored by image y: blue=top, red=bottom)",
                (10, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255),
                1, cv2.LINE_AA)

    # Pad to common width, then stack
    def pad_to_width(img_in, target_w):
        if img_in.shape[1] == target_w:
            return img_in
        pad = np.full((img_in.shape[0], target_w - img_in.shape[1], 3),
                      28, dtype=np.uint8)
        return np.hstack([img_in, pad])

    target_w = max(roi_vis.shape[1], plot.shape[1], plot2.shape[1])
    # Scale up roi_vis to be bigger if it's small
    if roi_vis.shape[1] < target_w:
        sf = target_w / roi_vis.shape[1]
        roi_vis = cv2.resize(roi_vis, None, fx=sf, fy=sf,
                              interpolation=cv2.INTER_LINEAR)
    roi_vis = pad_to_width(roi_vis, target_w)
    plot = pad_to_width(plot, target_w)
    plot2 = pad_to_width(plot2, target_w)
    gap = np.full((10, target_w, 3), 30, dtype=np.uint8)
    combined = np.vstack([roi_vis, gap, plot, gap, plot2])
    OUT_VIS.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT_VIS), combined, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"\nwrote {OUT_VIS}")

    # Final digest
    max_abs_mean = np.nanmax(np.abs(y_mean))
    argmax_b = int(np.nanargmax(np.abs(y_mean)))
    y_peak = 0.5 * (y_bins[argmax_b] + y_bins[argmax_b + 1])
    print(f"\npeak |bin-mean residual| = {max_abs_mean:.2f}px at y≈{y_peak:.1f}")
    # Separately, peak of the residual magnitude near each candidate seam
    for y_mark in (610, 766):
        # Within ±15 px
        sel = (ys_pt >= y_mark - 15) & (ys_pt <= y_mark + 15)
        if sel.sum() >= 5:
            r_sel = resid[sel]
            print(f"  near y={y_mark} (±15): N={sel.sum()}  "
                  f"mean={r_sel.mean():+.2f}  max|r|={np.abs(r_sel).max():.2f}")
        else:
            print(f"  near y={y_mark} (±15): too few points ({sel.sum()}) "
                  f"— circle doesn't reach this y")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
