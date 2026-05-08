#!/usr/bin/env python3
"""Honest yardline trace + elbow (piecewise-linear) fit.

The previous analysis used a centroid walker with a ±6 px guardrail around
a RANSAC line — by design that CANNOT detect a bend larger than 6 px, and
the w=15 smoothing would also flatten a sharp angle.

This script:
  1. Traces each yardline by pure column-centroid, NO straight-line prior.
  2. For each line, compares:
       (a) single-line fit        x = m*y + b
       (b) elbow fit              two line segments joined at y=y_kink
     by brute-forcing y_kink across the line's y span.
  3. Reports: single-line RMS vs elbow RMS, elbow-angle in degrees, and
     the y of the elbow.
  4. Saves a zoomed visualization of every traced line at its native scale
     so the user can LOOK at the painted centerline vs fitted models.

If the elbow fit consistently drops RMS by a big factor AND the elbow y's
cluster (std <30), there IS a shared seam-like angle. If elbow fits aren't
better than single-line or the elbows scatter, the residual is distributed.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


DIR = Path("data/outputs/football")
OUT_DIR = Path("data/outputs/football/elbow")


def line_mask(img: np.ndarray, horizon_y: int,
              window: int = 41, delta: int = 12) -> np.ndarray:
    bright = np.clip((img[:, :, 1].astype(np.int32)
                       + img[:, :, 2].astype(np.int32)) // 2,
                      0, 255).astype(np.uint8)
    ksize = window | 1
    kernel = np.ones((1, ksize), dtype=np.float32) / ksize
    bg = cv2.filter2D(bright.astype(np.float32), -1, kernel)
    resid = bright.astype(np.int32) - bg.astype(np.int32)
    m = (resid >= delta).astype(np.uint8) * 255
    m[:horizon_y] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), dtype=np.uint8))
    return m


def find_seeds(mask: np.ndarray, xb: tuple[int, int],
                yb: tuple[int, int], min_gap: int = 25
                ) -> list[int]:
    x0, x1 = xb
    y0, y1 = yb
    strip = mask[y0:y1, x0:x1].astype(np.float32)
    col = strip.sum(axis=0)
    col = np.convolve(col, np.ones(5) / 5, mode="same")
    if col.max() == 0:
        return []
    th = 0.22 * col.max()
    out: list[int] = []
    for i in range(5, len(col) - 5):
        if col[i] > th and col[i] >= col[i - 1] and col[i] >= col[i + 1]:
            if not out or (i + x0) - out[-1] >= min_gap:
                out.append(i + x0)
            elif col[i] > col[out[-1] - x0]:
                out[-1] = i + x0
    return out


def trace_honest(mask: np.ndarray, seed_x: int, yb: tuple[int, int],
                  half_win: int = 4) -> np.ndarray:
    """Centroid walker with tight local tracking — follows brightest cluster
    within ±half_win of previous row's centroid. Small window prevents
    jumping to adjacent yardlines (spaced ~30 px), but is wide enough to
    track a real multi-pixel bend across the line's length."""
    y0, y1 = yb
    mask_f = mask.astype(np.float32)
    # Find best x at y0 near seed
    def centroid_at(y, x_prev, half):
        lo = max(0, int(x_prev - half))
        hi = min(mask.shape[1], int(x_prev + half + 1))
        row = mask_f[y, lo:hi]
        s = row.sum()
        if s < 100:
            return None
        xs = np.arange(lo, hi, dtype=np.float64)
        return float((row * xs).sum() / s)

    # Initialise by searching a wider ± seed_win rows averaged
    seed_win = 18
    lo0 = max(0, seed_x - seed_win)
    hi0 = min(mask.shape[1], seed_x + seed_win + 1)
    y_mid = (y0 + y1) // 2
    hint = mask_f[max(y0, y_mid - 20):min(y1, y_mid + 20), lo0:hi0]
    if hint.sum() < 500:
        return np.empty((0, 2))
    xs_h = np.arange(lo0, hi0, dtype=np.float64)
    x_init = float((hint.sum(axis=0) * xs_h).sum() / hint.sum())

    pts: list[tuple[float, float]] = []
    # Walk down from y_mid
    x_prev = x_init
    gap = 0
    for y in range(y_mid, y1):
        xc = centroid_at(y, x_prev, half_win)
        if xc is None:
            gap += 1
            if gap > 20:
                break
            continue
        gap = 0
        pts.append((xc, float(y)))
        x_prev = xc
    # Walk up from y_mid-1
    x_prev = x_init
    gap = 0
    up_pts: list[tuple[float, float]] = []
    for y in range(y_mid - 1, y0 - 1, -1):
        xc = centroid_at(y, x_prev, half_win)
        if xc is None:
            gap += 1
            if gap > 20:
                break
            continue
        gap = 0
        up_pts.append((xc, float(y)))
        x_prev = xc
    pts = sorted(up_pts + pts, key=lambda p: p[1])
    if len(pts) < 80:
        return np.empty((0, 2))
    return np.array(pts, dtype=np.float64)


def fit_line(xs, ys):
    m, b = np.polyfit(ys, xs, 1)
    r = xs - (m * ys + b)
    return m, b, r


def fit_elbow(xs: np.ndarray, ys: np.ndarray
              ) -> tuple[float, float, np.ndarray]:
    """Brute-force y_kink: for each candidate kink y, fit two least-squares
    lines (one above, one below), compute combined RMS. Report best kink,
    its angle change (degrees), and the residual vector."""
    best = (1e18, None, None, None)  # (rms, y_k, resid, angle_deg)
    y_min, y_max = ys.min(), ys.max()
    # Search kink only well inside the span so each side has enough pts
    y_candidates = np.linspace(y_min + (y_max - y_min) * 0.15,
                                y_max - (y_max - y_min) * 0.15, 30)
    for yk in y_candidates:
        up_sel = ys <= yk
        dn_sel = ys >= yk
        if up_sel.sum() < 20 or dn_sel.sum() < 20:
            continue
        m1, b1 = np.polyfit(ys[up_sel], xs[up_sel], 1)
        m2, b2 = np.polyfit(ys[dn_sel], xs[dn_sel], 1)
        # Constrain continuity at yk: pick the average x at yk from both
        # fits and recentre — but for RMS comparison purposes, just use the
        # two fits on their own halves:
        r = np.empty_like(xs)
        r[up_sel] = xs[up_sel] - (m1 * ys[up_sel] + b1)
        r[dn_sel] = xs[dn_sel] - (m2 * ys[dn_sel] + b2)
        # For points in both (the kink row), pick the side closer
        both = up_sel & dn_sel
        if both.any():
            r1 = xs[both] - (m1 * ys[both] + b1)
            r2 = xs[both] - (m2 * ys[both] + b2)
            r[both] = np.where(np.abs(r1) < np.abs(r2), r1, r2)
        rms = float(r.std())
        if rms < best[0]:
            # Angle change: slopes m1, m2 are dx/dy. Angle from vertical
            # is atan(m). Difference = change in angle across elbow.
            ang = float(np.degrees(np.arctan(m2) - np.arctan(m1)))
            best = (rms, float(yk), r, ang, float(m1), float(m2))
    return best  # (rms, yk, resid, angle_deg, m1, m2)


def zoom_strip(img: np.ndarray, pts: np.ndarray,
                m_single: float, b_single: float,
                m1: float, b1: float, m2: float, b2: float,
                yk: float, title: str,
                zoom: int = 6) -> np.ndarray:
    """Render a ~50 px wide strip around the traced line, upsampled to
    make sub-pixel deviations visible. Overlay:
      - yellow: centroid trace (scatter, one dot per row)
      - cyan: single best-fit line
      - green/red: elbow segments
      - horizontal white line at y_kink
    """
    if pts.shape[0] == 0:
        return np.zeros((200, 400, 3), dtype=np.uint8)
    x_mean = float(pts[:, 0].mean())
    y_min = int(pts[:, 1].min())
    y_max = int(pts[:, 1].max())
    half = 25  # px around line
    x_lo = max(0, int(x_mean) - half)
    x_hi = min(img.shape[1], int(x_mean) + half)
    crop = img[y_min:y_max + 1, x_lo:x_hi].copy()
    crop = cv2.resize(crop, None, fx=zoom, fy=zoom,
                       interpolation=cv2.INTER_NEAREST)
    for (x, y) in pts:
        px = int((x - x_lo) * zoom)
        py = int((y - y_min) * zoom)
        cv2.circle(crop, (px, py), max(1, zoom // 3), (0, 255, 255), -1)
    # single line from y_min to y_max
    x0_s = m_single * y_min + b_single
    x1_s = m_single * y_max + b_single
    cv2.line(crop,
              (int((x0_s - x_lo) * zoom), 0),
              (int((x1_s - x_lo) * zoom), (y_max - y_min) * zoom),
              (255, 200, 50), 2, cv2.LINE_AA)
    # elbow segments
    yk_i = int(yk)
    x_at_kink1 = m1 * yk + b1
    x0_e1 = m1 * y_min + b1
    cv2.line(crop,
              (int((x0_e1 - x_lo) * zoom), 0),
              (int((x_at_kink1 - x_lo) * zoom), (yk_i - y_min) * zoom),
              (100, 255, 120), 2, cv2.LINE_AA)
    x_at_kink2 = m2 * yk + b2
    x1_e2 = m2 * y_max + b2
    cv2.line(crop,
              (int((x_at_kink2 - x_lo) * zoom), (yk_i - y_min) * zoom),
              (int((x1_e2 - x_lo) * zoom), (y_max - y_min) * zoom),
              (100, 120, 255), 2, cv2.LINE_AA)
    # kink marker
    cv2.line(crop, (0, (yk_i - y_min) * zoom),
              (crop.shape[1] - 1, (yk_i - y_min) * zoom),
              (220, 220, 220), 1, cv2.LINE_AA)
    cv2.rectangle(crop, (4, 4), (min(crop.shape[1] - 4, 860), 30),
                   (0, 0, 0), -1)
    cv2.putText(crop, title, (8, 22),
                 cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                 cv2.LINE_AA)
    return crop


def analyze(img, horizon, xb, yb, label):
    mask = line_mask(img, horizon)
    seeds = find_seeds(mask, xb, yb)
    results = []
    for sx in seeds:
        pts = trace_honest(mask, sx, yb, half_win=8)
        if pts.shape[0] < 100:
            continue
        xs, ys = pts[:, 0], pts[:, 1]
        # Outlier trim: drop points far from linear fit
        m0, b0, r0 = fit_line(xs, ys)
        if r0.std() > 0:
            keep = np.abs(r0) < max(4.0, 4 * r0.std())
            if keep.sum() < 80:
                continue
            xs, ys = xs[keep], ys[keep]
            pts = pts[keep]
        if xs.size < 100:
            continue
        m_s, b_s, r_s = fit_line(xs, ys)
        # skip lines that aren't near vertical (hash-mark clusters)
        if abs(m_s) > 0.6:
            continue
        rms_s = float(r_s.std())
        max_s = float(np.abs(r_s).max())
        rms_e, yk, r_e, ang, m1, m2 = fit_elbow(xs, ys)
        b1 = float(np.polyfit(ys[ys <= yk], xs[ys <= yk], 1)[1])
        b2 = float(np.polyfit(ys[ys >= yk], xs[ys >= yk], 1)[1])
        results.append({
            "seed_x": sx, "N": len(xs),
            "y_span": (float(ys.min()), float(ys.max())),
            "rms_single": rms_s, "max_single": max_s,
            "rms_elbow": rms_e, "yk": yk, "angle_deg": ang,
            "m_single": float(m_s), "b_single": float(b_s),
            "m1": float(m1), "b1": b1,
            "m2": float(m2), "b2": b2,
            "pts": pts, "r_single": r_s, "r_elbow": r_e,
        })
    return mask, results


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    top = cv2.imread(str(DIR / "fm2_t40min_top_und.jpg"))
    bot = cv2.imread(str(DIR / "fm2_t40min_bot_und.jpg"))
    cases = [
        ("TOP", top, 370, (200, 1500), (430, 720)),
        ("BOT", bot, 430, (100, 1800), (500, 1010)),
    ]
    summary = []
    for label, img, horizon, xb, yb in cases:
        print(f"\n=== {label} ===")
        mask, results = analyze(img, horizon, xb, yb, label)
        print(f"n_lines={len(results)}")
        print(f"{'seed_x':>7s} {'N':>4s} {'rms1':>6s} "
              f"{'rms_el':>6s} {'drop':>5s} {'yk':>5s} {'ang°':>6s} "
              f"{'y_lo':>5s} {'y_hi':>5s}")
        print("-" * 72)
        zoom_panels = []
        for r in results:
            drop = r["rms_single"] - r["rms_elbow"]
            print(f"{r['seed_x']:7d} {r['N']:4d} "
                  f"{r['rms_single']:6.2f} {r['rms_elbow']:6.2f} "
                  f"{drop:+5.2f} {r['yk']:5.0f} {r['angle_deg']:+6.2f} "
                  f"{r['y_span'][0]:5.0f} {r['y_span'][1]:5.0f}")
            title = (f"{label} x={r['seed_x']}  "
                      f"single_rms={r['rms_single']:.2f}  "
                      f"elbow_rms={r['rms_elbow']:.2f}  "
                      f"ang={r['angle_deg']:+.2f}°@y={r['yk']:.0f}")
            zp = zoom_strip(img, r["pts"],
                             r["m_single"], r["b_single"],
                             r["m1"], r["b1"], r["m2"], r["b2"],
                             r["yk"], title, zoom=5)
            zoom_panels.append(zp)
        if results:
            yks = np.array([r["yk"] for r in results])
            angs = np.array([r["angle_deg"] for r in results])
            rms_s = np.array([r["rms_single"] for r in results])
            rms_e = np.array([r["rms_elbow"] for r in results])
            print(f"\n[{label}] summary")
            print(f"  single-line RMS: mean={rms_s.mean():.2f}  "
                  f"median={np.median(rms_s):.2f}")
            print(f"  elbow-fit RMS : mean={rms_e.mean():.2f}  "
                  f"median={np.median(rms_e):.2f}")
            print(f"  RMS drop     : mean={rms_s.mean()-rms_e.mean():+.2f}  "
                  f"relative={100*(1-rms_e.mean()/max(rms_s.mean(),1e-6)):.0f}%")
            print(f"  elbow y_kink : median={np.median(yks):.0f}  "
                  f"std={yks.std():.1f}  "
                  f"range=[{yks.min():.0f}, {yks.max():.0f}]")
            print(f"  elbow angle  : mean={angs.mean():+.3f}°  "
                  f"median={np.median(angs):+.3f}°  "
                  f"abs-median={np.median(np.abs(angs)):.3f}°")
            summary.append({
                "label": label, "n": len(results),
                "rms_single_mean": float(rms_s.mean()),
                "rms_elbow_mean": float(rms_e.mean()),
                "yk_std": float(yks.std()),
                "angle_abs_median": float(np.median(np.abs(angs))),
            })
        # Grid zoom panels
        if zoom_panels:
            # tile up to 4 columns
            cols = 4
            rows = (len(zoom_panels) + cols - 1) // cols
            h_max = max(p.shape[0] for p in zoom_panels)
            w_max = max(p.shape[1] for p in zoom_panels)
            grid = np.full((rows * h_max + (rows + 1) * 8,
                             cols * w_max + (cols + 1) * 8, 3),
                            30, dtype=np.uint8)
            for i, p in enumerate(zoom_panels):
                rr, cc = i // cols, i % cols
                y0 = 8 + rr * (h_max + 8)
                x0 = 8 + cc * (w_max + 8)
                grid[y0:y0 + p.shape[0], x0:x0 + p.shape[1]] = p
            out_path = OUT_DIR / f"{label.lower()}_elbow_zoom.jpg"
            cv2.imwrite(str(out_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
            print(f"\n  wrote {out_path}")
    # Verdict
    print("\n=== VERDICT ===")
    for s in summary:
        drop = s["rms_single_mean"] - s["rms_elbow_mean"]
        rel = 100 * (1 - s["rms_elbow_mean"] / max(s["rms_single_mean"],
                                                     1e-6))
        tight = s["yk_std"] < 30
        big_drop = rel > 40
        small_ang = s["angle_abs_median"] < 0.3
        print(f"  {s['label']}: "
              f"RMS drop {rel:.0f}%  |  yk std {s['yk_std']:.0f}  |  "
              f"|angle| median {s['angle_abs_median']:.2f}°")
        if tight and big_drop:
            print(f"    → consistent shared kink at y≈{np.median([s['yk_std']]):.0f} "
                  f"— SEAM candidate")
        elif big_drop and not tight:
            print(f"    → lines bend but NOT at shared y — distributed angle")
        elif small_ang and not big_drop:
            print(f"    → no meaningful angle: single-line fit is as good "
                  f"as elbow")
        else:
            print(f"    → mixed signal")


if __name__ == "__main__":
    main()
