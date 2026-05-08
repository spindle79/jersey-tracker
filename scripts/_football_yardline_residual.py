#!/usr/bin/env python3
"""Trace yardlines across the full visible field in each undistorted half
via column-seed + RANSAC line-fit, and report per-line residual stats.

KEY diagnostic: if multiple yardlines' max |residual| cluster at the SAME
image y (tight std), that's a shared horizontal seam. If the peak y
scatters broadly and per-line RMS is ~1 px, it's distributed model
residual (same conclusion as the center-circle test).

Per Adam's observation: 25-35 yd lines bend. If the bending is seam-like,
adjacent lines will all kink at the SAME y. If it's distributed, every
line's peak will be at a different y and RMS will be ≤ a few px.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


DIR = Path("data/outputs/football")
OUT = Path("data/outputs/football/yardline_residual.jpg")
RNG = np.random.default_rng(0)


def field_mask(img: np.ndarray, horizon_y: int,
                window: int = 41, delta: int = 12) -> np.ndarray:
    """Local-contrast line mask restricted to the field (below horizon).

    Paint on grass is locally brighter than the grass but is NOT globally
    white (V~60-130), so a fixed HSV threshold misses most of it. Subtract
    a wide horizontal rolling mean from per-row brightness; anything brighter
    than bg by `delta` is line-like."""
    brightness = np.clip((img[:, :, 1].astype(np.int32)
                           + img[:, :, 2].astype(np.int32)) // 2,
                          0, 255).astype(np.uint8)
    ksize = window | 1
    kernel = np.ones((1, ksize), dtype=np.float32) / ksize
    bg = cv2.filter2D(brightness.astype(np.float32), -1, kernel)
    resid = brightness.astype(np.int32) - bg.astype(np.int32)
    m = (resid >= delta).astype(np.uint8) * 255
    m[:horizon_y] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), dtype=np.uint8))
    return m


def find_yardline_columns(mask: np.ndarray, x_band: tuple[int, int],
                           y_band: tuple[int, int],
                           min_gap: int = 25) -> list[int]:
    """Column-peak search within (x_band, y_band)."""
    x0, x1 = x_band
    y0, y1 = y_band
    strip = mask[y0:y1, x0:x1].astype(np.float32)
    col_sum = strip.sum(axis=0)
    k = np.ones(5, dtype=np.float32) / 5
    col_sum_sm = np.convolve(col_sum, k, mode="same")
    if col_sum_sm.max() == 0:
        return []
    threshold = 0.20 * col_sum_sm.max()
    peaks: list[int] = []
    i = 5
    while i < len(col_sum_sm) - 5:
        if (col_sum_sm[i] > threshold and
                col_sum_sm[i] >= col_sum_sm[i - 1] and
                col_sum_sm[i] >= col_sum_sm[i + 1]):
            if not peaks or (i + x0) - peaks[-1] >= min_gap:
                peaks.append(i + x0)
            else:
                if col_sum_sm[i] > col_sum_sm[peaks[-1] - x0]:
                    peaks[-1] = i + x0
        i += 1
    return peaks


def ransac_line(pts: np.ndarray, n_iter: int = 400,
                 inlier_tol: float = 2.0
                 ) -> tuple[tuple[float, float], np.ndarray]:
    if pts.shape[0] < 2:
        return (0.0, float(pts[0, 0]) if len(pts) else 0.0), np.zeros(
            len(pts), dtype=bool)
    xs = pts[:, 0]
    ys = pts[:, 1]
    best_inliers = None
    best_count = 0
    for _ in range(n_iter):
        idx = RNG.integers(0, pts.shape[0], size=2)
        y0, y1 = ys[idx[0]], ys[idx[1]]
        if y0 == y1:
            continue
        m = (xs[idx[1]] - xs[idx[0]]) / (y1 - y0)
        b = xs[idx[0]] - m * y0
        r = xs - (m * ys + b)
        inl = np.abs(r) <= inlier_tol
        cnt = int(inl.sum())
        if cnt > best_count:
            best_count = cnt
            best_inliers = inl
    if best_inliers is None or best_count < 2:
        m, b = np.polyfit(ys, xs, 1)
        return (float(m), float(b)), np.ones(len(pts), dtype=bool)
    m, b = np.polyfit(ys[best_inliers], xs[best_inliers], 1)
    return (float(m), float(b)), best_inliers


def trace_yardline(mask: np.ndarray, seed_x: int,
                    y_band: tuple[int, int],
                    x_band: int = 7) -> dict | None:
    """RANSAC-seed then per-row sub-pixel centroid within ±x_band of fit."""
    y0, y1 = y_band
    strip = mask[y0:y1, max(0, seed_x - x_band):seed_x + x_band + 1]
    ys_l, xs_l = np.where(strip > 0)
    if len(ys_l) < 40:
        return None
    pts = np.column_stack([
        xs_l.astype(np.float64) + (seed_x - x_band),
        ys_l.astype(np.float64) + y0,
    ])
    (m, b), _ = ransac_line(pts, n_iter=500, inlier_tol=2.0)
    # Sanity check on RANSAC slope; yardlines are near-vertical in image
    if abs(m) > 0.6:
        return None
    mask_f = mask.astype(np.float32)
    centroid_pts: list[tuple[float, float]] = []
    for yy in range(y0, y1):
        x_pred = m * yy + b
        lo = max(0, int(x_pred - x_band))
        hi = min(mask.shape[1], int(x_pred + x_band + 1))
        row = mask_f[yy, lo:hi]
        s = row.sum()
        if s < 200:
            continue
        xs_axis = np.arange(lo, hi, dtype=np.float64)
        xc = float((row * xs_axis).sum() / s)
        if abs(xc - x_pred) > x_band - 1:
            continue
        centroid_pts.append((xc, float(yy)))
    if len(centroid_pts) < 60:
        return None
    tp = np.array(centroid_pts)
    xs_c, ys_c = tp[:, 0], tp[:, 1]
    # Final best-fit
    m2, b2 = np.polyfit(ys_c, xs_c, 1)
    resid = xs_c - (m2 * ys_c + b2)
    # Second robust pass: drop points >3σ from fit
    s0 = resid.std()
    if s0 > 0:
        keep = np.abs(resid) < max(3.0, 3 * s0)
        if keep.sum() > 60:
            tp = tp[keep]
            xs_c, ys_c = tp[:, 0], tp[:, 1]
            m2, b2 = np.polyfit(ys_c, xs_c, 1)
            resid = xs_c - (m2 * ys_c + b2)
    # Smooth residual with rolling mean (w=15) to separate real curvature
    # from centroid noise. Real curvature survives smoothing; noise averages
    # out. Compare RMS of raw vs smoothed.
    w = 15
    kern = np.ones(w) / w
    resid_sm = np.convolve(resid, kern, mode="same")
    # Quadratic fit: compare to linear. If quadratic RMS << linear RMS,
    # there is real curvature beyond noise.
    quad = np.polyfit(ys_c, xs_c, 2)
    resid_quad = xs_c - np.polyval(quad, ys_c)
    i_peak = int(np.argmax(np.abs(resid_sm)))
    return {
        "seed_x": int(seed_x),
        "N": int(len(xs_c)),
        "y_span": (float(ys_c.min()), float(ys_c.max())),
        "x_mean": float(xs_c.mean()),
        "slope": float(m2),
        "intercept": float(b2),
        "rms": float(resid.std()),
        "rms_sm": float(resid_sm.std()),
        "rms_quad": float(resid_quad.std()),
        "max_abs": float(np.abs(resid).max()),
        "max_abs_sm": float(np.abs(resid_sm).max()),
        "y_peak": float(ys_c[i_peak]),
        "resid_peak": float(resid_sm[i_peak]),
        "pts": tp,
        "fit": (float(m2), float(b2)),
        "resid": resid,
        "resid_sm": resid_sm,
    }


def analyze_half(img: np.ndarray, half_name: str,
                  horizon_y: int, x_band: tuple[int, int],
                  y_band: tuple[int, int]) -> dict:
    print(f"\n=== {half_name} ===")
    print(f"horizon_y={horizon_y}  x_band={x_band}  y_band={y_band}")
    mask = field_mask(img, horizon_y)
    print(f"mask pixels below horizon: {int((mask > 0).sum())}")
    seeds = find_yardline_columns(mask, x_band, y_band, min_gap=25)
    print(f"found {len(seeds)} seed x positions")
    print(f"  seeds: {seeds}")
    results = []
    for sx in seeds:
        r = trace_yardline(mask, sx, y_band, x_band=7)
        if r is None:
            continue
        results.append(r)
    print(f"{'seed_x':>7s} {'N':>4s} {'ymin':>5s} {'ymax':>5s} "
          f"{'slope':>7s} {'rms':>5s} {'rms_sm':>6s} {'rms_q':>5s} "
          f"{'|r|sm':>5s} {'y_pk':>5s}")
    print("-" * 70)
    for r in results:
        print(f"{r['seed_x']:7d} {r['N']:4d} "
              f"{r['y_span'][0]:5.0f} {r['y_span'][1]:5.0f} "
              f"{r['slope']:+7.3f} {r['rms']:5.2f} "
              f"{r['rms_sm']:6.2f} {r['rms_quad']:5.2f} "
              f"{r['max_abs_sm']:5.2f} {r['y_peak']:5.0f}")
    return {"mask": mask, "results": results,
            "x_band": x_band, "y_band": y_band}


def draw_panel(img: np.ndarray, analysis: dict, title: str) -> np.ndarray:
    vis = img.copy()
    xb = analysis["x_band"]
    yb = analysis["y_band"]
    cv2.rectangle(vis, (xb[0], yb[0]), (xb[1], yb[1]),
                  (255, 255, 0), 2)
    cmap = [(50, 200, 255), (255, 180, 50), (255, 100, 255),
            (100, 255, 150), (180, 180, 255), (255, 255, 100),
            (200, 100, 255), (100, 200, 200), (255, 120, 120),
            (255, 200, 200), (200, 255, 200), (200, 200, 255),
            (150, 220, 255), (255, 150, 220), (220, 255, 150)]
    for i, r in enumerate(analysis["results"]):
        col = cmap[i % len(cmap)]
        pts = r["pts"]
        for j in range(0, len(pts), 3):
            cv2.circle(vis, (int(pts[j, 0]), int(pts[j, 1])), 1, col, -1)
        m, b = r["fit"]
        y0_l, y1_l = int(r["y_span"][0]), int(r["y_span"][1])
        x0_l = int(m * y0_l + b)
        x1_l = int(m * y1_l + b)
        cv2.line(vis, (x0_l, y0_l), (x1_l, y1_l),
                 tuple(int(c * 0.6) for c in col), 1, cv2.LINE_AA)
        yp = int(r["y_peak"])
        xp = int(m * yp + b)
        cv2.circle(vis, (xp, yp), 7, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.rectangle(vis, (6, 6), (900, 32), (0, 0, 0), -1)
    cv2.putText(vis, title, (14, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1,
                cv2.LINE_AA)
    return vis


def residual_plot(results: list[dict], y_band: tuple[int, int],
                   title: str, W: int = 1800, H: int = 520) -> np.ndarray:
    plot = np.full((H, W, 3), 30, dtype=np.uint8)
    pad_top, pad_bot, pad_lt, pad_rt = 30, 30, 55, 20
    r_max = 3.0
    for r in results:
        r_max = max(r_max, float(np.ceil(np.abs(r['resid']).max()) + 0.5))
    r_max = min(r_max, 8.0)

    def yscale(v):
        return int(pad_top + (H - pad_top - pad_bot)
                    * (0.5 - v / (2 * r_max)))

    def xscale(yim):
        return int(pad_lt + (W - pad_lt - pad_rt)
                    * (yim - y_band[0]) / max(1, y_band[1] - y_band[0]))
    for v in range(-int(r_max), int(r_max) + 1):
        y_px = yscale(v)
        c = (60, 60, 60) if v != 0 else (140, 140, 140)
        cv2.line(plot, (pad_lt, y_px), (W - pad_rt, y_px), c, 1)
        cv2.putText(plot, f"{v:+d}px", (4, y_px + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1,
                    cv2.LINE_AA)
    for yt in range(y_band[0], y_band[1] + 1, 50):
        x_px = xscale(yt)
        cv2.line(plot, (x_px, pad_top), (x_px, H - pad_bot),
                 (55, 55, 55), 1)
        cv2.putText(plot, f"y={yt}", (x_px - 18, H - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1,
                    cv2.LINE_AA)
    cmap = [(50, 200, 255), (255, 180, 50), (255, 100, 255),
            (100, 255, 150), (180, 180, 255), (255, 255, 100),
            (200, 100, 255), (100, 200, 200), (255, 120, 120),
            (255, 200, 200), (200, 255, 200), (200, 200, 255),
            (150, 220, 255), (255, 150, 220), (220, 255, 150)]
    legend_y = pad_top + 14
    for i, r in enumerate(results):
        col = cmap[i % len(cmap)]
        pts = r["pts"]
        # Plot smoothed residual (thicker) and raw underneath (thin, dim)
        resid_raw = r["resid"]
        resid_sm = r["resid_sm"]
        prev = None
        dim = tuple(int(c * 0.35) for c in col)
        for j in range(len(pts)):
            x_px = xscale(pts[j, 1])
            y_px = yscale(resid_raw[j])
            y_px = max(pad_top, min(H - pad_bot, y_px))
            if prev is not None:
                cv2.line(plot, prev, (x_px, y_px), dim, 1, cv2.LINE_AA)
            prev = (x_px, y_px)
        prev = None
        for j in range(len(pts)):
            x_px = xscale(pts[j, 1])
            y_px = yscale(resid_sm[j])
            y_px = max(pad_top, min(H - pad_bot, y_px))
            if prev is not None:
                cv2.line(plot, prev, (x_px, y_px), col, 2, cv2.LINE_AA)
            prev = (x_px, y_px)
        yp = int(r["y_peak"])
        cv2.line(plot, (xscale(yp), pad_top),
                 (xscale(yp), H - pad_bot),
                 tuple(int(c * 0.45) for c in col), 1, cv2.LINE_AA)
        cv2.putText(plot,
                    f"x={r['seed_x']}  rms_sm={r['rms_sm']:.2f}  "
                    f"rms_q={r['rms_quad']:.2f}  |r|sm={r['max_abs_sm']:.2f} @ y={yp}",
                    (W - 540, legend_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        legend_y += 16
    cv2.rectangle(plot, (4, 2), (W - 4, 22), (0, 0, 0), -1)
    cv2.putText(plot, title, (10, 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                cv2.LINE_AA)
    return plot


def main() -> int:
    top = cv2.imread(str(DIR / "fm2_t40min_top_und.jpg"))
    bot = cv2.imread(str(DIR / "fm2_t40min_bot_und.jpg"))
    assert top is not None and bot is not None

    # TOP: horizon at y~370 (above is sky/houses/trees), field runs to y~760.
    # Visible yardlines span roughly x=200..1500.
    top_horizon = 370
    top_x = (200, 1500)
    top_y = (430, 720)

    # BOT: horizon at y~420, field runs to y~1020. Visible yardlines span
    # roughly x=100..1800.
    bot_horizon = 430
    bot_x = (100, 1800)
    bot_y = (500, 1010)

    top_an = analyze_half(top, "TOP t=40min", top_horizon, top_x, top_y)
    bot_an = analyze_half(bot, "BOT t=40min", bot_horizon, bot_x, bot_y)

    top_vis = draw_panel(top, top_an,
                          "TOP t=40min  full-field yardline traces  "
                          "(yellow=ROI / red=peak-resid)")
    bot_vis = draw_panel(bot, bot_an,
                          "BOT t=40min  full-field yardline traces  "
                          "(yellow=ROI / red=peak-resid)")
    top_plot = residual_plot(top_an["results"], top_y,
                              "TOP yardline residuals vs image y (per line)")
    bot_plot = residual_plot(bot_an["results"], bot_y,
                              "BOT yardline residuals vs image y (per line)")

    target_w = max(top_vis.shape[1], top_plot.shape[1])

    def pad(img_in, w):
        if img_in.shape[1] == w:
            return img_in
        return np.hstack([img_in,
                           np.full((img_in.shape[0], w - img_in.shape[1], 3),
                                   30, dtype=np.uint8)])
    top_vis = pad(top_vis, target_w)
    bot_vis = pad(bot_vis, target_w)
    top_plot = pad(top_plot, target_w)
    bot_plot = pad(bot_plot, target_w)
    gap = np.full((8, target_w, 3), 30, dtype=np.uint8)
    combined = np.vstack([top_vis, gap, top_plot, gap, bot_vis, gap, bot_plot])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT), combined, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"\nwrote {OUT}")

    for name, an in [("TOP", top_an), ("BOT", bot_an)]:
        if an["results"]:
            yps = np.array([r["y_peak"] for r in an["results"]])
            max_rs_sm = np.array([r["max_abs_sm"] for r in an["results"]])
            rmss = np.array([r["rms"] for r in an["results"]])
            rmss_sm = np.array([r["rms_sm"] for r in an["results"]])
            rmss_q = np.array([r["rms_quad"] for r in an["results"]])
            print(f"\n[{name}] n_lines={len(an['results'])}")
            print(f"  peak-y (from smoothed): median={np.median(yps):.0f} "
                  f" mean={yps.mean():.0f}  std={yps.std():.1f}  "
                  f"range=[{yps.min():.0f}, {yps.max():.0f}]")
            print(f"  RMS per line:  raw={rmss.mean():.2f}  "
                  f"smoothed(w=15)={rmss_sm.mean():.2f}  "
                  f"quadratic={rmss_q.mean():.2f}")
            print(f"  smoothed max|r| per line: median={np.median(max_rs_sm):.2f} "
                  f" max={max_rs_sm.max():.2f}")
            if rmss_sm.mean() < 0.6 * rmss.mean():
                print(f"  → signal smoothly persists through denoising "
                      f"(noise is partly real curvature)")
            else:
                print(f"  → residual ≈ noise; real curvature below sub-px")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
