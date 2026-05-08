#!/usr/bin/env python3
"""
calibrate_lens.py — Stage A.0: fish-eye / wide-angle lens self-calibration.

Runs BEFORE keypoint clicking (Stage A). The user clicks 5+ points along
each of several known-straight pitch lines (top touchline, midline, etc.)
and we fit camera intrinsics (K) + distortion coefficients (D) such that
after cv2.fisheye.undistortPoints (or cv2.undistortPoints for plumb-bob),
points along the same world line are collinear.

The fit is incremental — every click re-solves K, D from scratch (warm
start from the previous solution) and updates a live side-panel preview
of the undistorted frame so you can watch lines straighten. You stop
when the RMS line residual (perpendicular distance of each undistorted
point from its best-fit line) plateaus.

Persists into data/calibration/match.json under each camera:
  cameras:
    top:
      lens:
        model: "fisheye" | "plumb_bob"
        K: [[fx,0,cx],[0,fy,cy],[0,0,1]]
        D: [k1, k2, k3, k4]  (fisheye) or [k1, k2, p1, p2, k3] (plumb_bob)
        lines: [{name, points: [[x,y], ...]}, ...]
        rms_px: <float>

Downstream: project_to_pitch.py undistorts foot + ball pixels via this
calibration before applying the homography. calibrate_match.py shows
the undistorted view for pitch-keypoint clicking, so H is fit on
already-undistorted points.

Usage:
    python scripts/calibrate_lens.py                  # uses config.yaml
    python scripts/calibrate_lens.py --model plumb_bob
    python scripts/calibrate_lens.py --camera top     # only do one half
    python scripts/calibrate_lens.py --frame-sec 30
    python scripts/calibrate_lens.py --dry-run        # no UI, just prints

Controls in the click window:
  left-click : add a point to the current line
  n          : advance to the next line
  u          : undo last click on the current line
  r          : reset all clicks for this camera
  t          : toggle between distortion models (fisheye <-> plumb_bob)
  q / ESC    : done with this camera (need ≥ 2 lines × 5 points to solve)
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import yaml
from scipy.optimize import least_squares

# Share helpers with calibrate_match.py.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from calibrate_match import (  # noqa: E402
    grab_frame,
    split_dual,
    video_duration,
    draw_mini_pitch,
    DISPLAY_MAX_W,
    _ascii_safe,
    _fit_text_width,
)


# ---------------------------------------------------------------------------
# Line catalog
# ---------------------------------------------------------------------------
#
# For lens self-calibration we only need lines that are *straight in the
# world*. The actual pitch-coord values don't matter — only collinearity
# after undistortion. So we just pick a handful of long pitch lines and
# ask the user to click points along each.
#
# Ordering: start with lines that cross the whole frame (touchlines,
# midline) — they give the strongest distortion signal. Add penalty-box
# edges only if the user wants to refine further.

LINE_CATALOG: list[tuple[str, str, int]] = [
    # (name, description, min_points_suggested)
    ("top_touchline",    "TOP TOUCHLINE — click 5+ points along the top sideline, edge-to-edge", 5),
    ("bot_touchline",    "BOTTOM TOUCHLINE — click 5+ points along the bottom sideline, edge-to-edge", 5),
    ("midline",          "MIDLINE — click 5+ points down the halfway line, top-to-bottom", 5),
    ("left_goal_line",   "LEFT GOAL LINE — click 3+ points along the left-hand goal line (optional)", 3),
    ("right_goal_line",  "RIGHT GOAL LINE — click 3+ points along the right-hand goal line (optional)", 3),
    ("left_pen_front",   "LEFT PENALTY BOX — click 3+ points along the front edge (parallel to goal line, optional)", 3),
    ("right_pen_front",  "RIGHT PENALTY BOX — click 3+ points along the front edge (parallel to goal line, optional)", 3),
]


# Pitch-coord segment for each catalog line, as a function of (length_m,
# width_m). Used to highlight which line the user is currently on in the
# mini-pitch inset. Penalty box depth is 16.5m, box half-width 20.16m (the
# same constants calibrate_match.py uses when building its catalog).
def line_segment_on_pitch(
    name: str, length_m: float, width_m: float,
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    L, W = length_m / 2.0, width_m / 2.0
    pen_depth, pen_half_w = 16.5, 40.32 / 2.0
    match name:
        case "top_touchline":   return ((-L, -W),            ( L, -W))
        case "bot_touchline":   return ((-L,  W),            ( L,  W))
        case "midline":         return (( 0.0, -W),          ( 0.0, W))
        case "left_goal_line":  return ((-L, -W),            (-L,  W))
        case "right_goal_line": return (( L, -W),            ( L,  W))
        case "left_pen_front":  return ((-L + pen_depth, -pen_half_w),
                                        (-L + pen_depth,  pen_half_w))
        case "right_pen_front": return (( L - pen_depth, -pen_half_w),
                                        ( L - pen_depth,  pen_half_w))
    return None


def draw_mini_pitch_with_line(
    length_m: float,
    width_m: float,
    segment_xy_m: tuple[tuple[float, float], tuple[float, float]] | None,
    size_px: tuple[int, int] = (260, 170),
) -> np.ndarray:
    """Mini-pitch inset with a line segment highlighted in red.

    Reuses calibrate_match.draw_mini_pitch for the base rendering (grass +
    boundary + midline + penalty boxes), then overlays the highlighted
    segment using the same pitch-origin-at-center convention.
    """
    img = draw_mini_pitch(length_m, width_m, target_xy_m=None, size_px=size_px)
    if segment_xy_m is None:
        return img

    W_px, H_px = size_px
    pad = 10
    scale = min((W_px - 2 * pad) / length_m, (H_px - 2 * pad) / width_m)
    pitch_w_px = int(length_m * scale)
    pitch_h_px = int(width_m  * scale)
    x0 = (W_px - pitch_w_px) // 2
    y0 = (H_px - pitch_h_px) // 2

    def to_px(x_m: float, y_m: float) -> tuple[int, int]:
        u = x0 + int((x_m + length_m / 2.0) * scale)
        v = y0 + int((y_m + width_m  / 2.0) * scale)
        return u, v

    p1 = to_px(*segment_xy_m[0])
    p2 = to_px(*segment_xy_m[1])
    # Thick red line + small dots at endpoints so it's unmistakable.
    cv2.line(img, p1, p2, (0, 0, 255), 3, cv2.LINE_AA)
    cv2.circle(img, p1, 3, (0, 0, 255), -1)
    cv2.circle(img, p2, 3, (0, 0, 255), -1)
    return img


# ---------------------------------------------------------------------------
# Line fitting helpers
# ---------------------------------------------------------------------------

def fit_line_rms(points: np.ndarray) -> float:
    """RMS perpendicular distance from N 2-D points to their best-fit line.

    Uses SVD on the centered points — the smallest singular vector is the
    line normal, and the residual is the singular value divided by √N.
    """
    if len(points) < 2:
        return 0.0
    centered = points - points.mean(axis=0)
    _, s, _ = np.linalg.svd(centered, full_matrices=False)
    # s[0] = along-line spread, s[1] = off-line spread. RMS = s[1]/sqrt(N).
    return float(s[-1] / np.sqrt(len(points)))


# ---------------------------------------------------------------------------
# Undistortion wrappers
# ---------------------------------------------------------------------------

def undistort_points(
    pts_xy: np.ndarray,       # (N, 2)
    K: np.ndarray,            # (3, 3)
    D: np.ndarray,            # (N_d,)
    model: str,               # "fisheye" | "plumb_bob"
) -> np.ndarray:
    """Undistort (N,2) image points → (N,2) normalized pixel coords in the
    same camera-matrix K (i.e., still in pixels, not normalized camera
    coords). Uses P=K so output is in pixels."""
    pts = pts_xy.reshape(-1, 1, 2).astype(np.float64)
    if model == "fisheye":
        out = cv2.fisheye.undistortPoints(pts, K, D.astype(np.float64), P=K)
    else:
        out = cv2.undistortPoints(pts, K, D.astype(np.float64), P=K)
    return out.reshape(-1, 2)


def default_intrinsics(img_w: int, img_h: int, model: str) -> tuple[np.ndarray, np.ndarray]:
    """Reasonable starting guess for a ~90° FoV camera of image_w × image_h."""
    # Pinhole-equivalent focal ~ image_width for 90° horizontal FoV.
    fx = fy = float(img_w)
    cx = img_w / 2.0
    cy = img_h / 2.0
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    if model == "fisheye":
        D = np.zeros(4, dtype=np.float64)
    else:
        D = np.zeros(5, dtype=np.float64)
    return K, D


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------

def pack_params(K: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Stack K (fx, fy, cx, cy) + D into a flat parameter vector."""
    return np.concatenate([[K[0, 0], K[1, 1], K[0, 2], K[1, 2]], D])


def unpack_params(theta: np.ndarray, n_d: int) -> tuple[np.ndarray, np.ndarray]:
    fx, fy, cx, cy = theta[:4]
    D = theta[4:4 + n_d]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    return K, D


def solve_intrinsics(
    lines: list[np.ndarray],     # list of (N_i, 2) arrays — at least 2 lines, each ≥ 3 pts
    img_size: tuple[int, int],   # (W, H)
    model: str,                  # "fisheye" | "plumb_bob"
    init_K: Optional[np.ndarray] = None,
    init_D: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Solve (K, D) such that each `lines[i]` is collinear after undistortion.

    Returns (K, D, rms_px) where rms_px is the aggregate line-residual RMS
    across all input lines.
    """
    W, H = img_size
    if init_K is None or init_D is None:
        init_K, init_D = default_intrinsics(W, H, model)

    # Fix principal point near frame center but allow small drift.
    # Fix fx == fy (square pixels) to keep the problem well-conditioned
    # with few lines — this reduces param count from (4 + n_d) to (2 + n_d).
    # In practice, CCDs on consumer cameras have pixel aspect ratio very
    # close to 1, so this is a safe restriction.
    n_d = 4 if model == "fisheye" else 5
    # Pack: [f, cx, cy, d1, d2, ...]
    theta0 = np.concatenate([
        [init_K[0, 0], init_K[0, 2], init_K[1, 2]],
        init_D[:n_d],
    ])

    def build_K(theta_sub):
        f, cx, cy = theta_sub[:3]
        return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=np.float64)

    def residuals(theta_sub):
        K = build_K(theta_sub)
        D = np.asarray(theta_sub[3:3 + n_d], dtype=np.float64)
        # Guard: if any distortion coeff goes insane, fisheye undistort
        # will yield NaN. Clip to a reasonable range.
        D_safe = np.clip(D, -2.0, 2.0)
        res = []
        for line_pts in lines:
            try:
                undist = undistort_points(line_pts, K, D_safe, model)
            except cv2.error:
                return np.full(1000, 1e6)
            if not np.all(np.isfinite(undist)):
                return np.full(1000, 1e6)
            # Signed perpendicular distance from each undistorted point to
            # the best-fit line through them.
            centered = undist - undist.mean(axis=0)
            _, _, Vt = np.linalg.svd(centered, full_matrices=False)
            normal = Vt[-1]           # (2,)
            per_point = centered @ normal   # (N,)
            res.append(per_point)
        return np.concatenate(res)

    # Bounds: f > 0, cx,cy loose, D bounded.
    lb = [0.1 * W,    0.3 * W, 0.3 * H] + [-2.0] * n_d
    ub = [10.0 * W,   0.7 * W, 0.7 * H] + [ 2.0] * n_d
    theta0_clipped = np.clip(theta0, lb, ub)

    try:
        result = least_squares(
            residuals, theta0_clipped,
            bounds=(lb, ub),
            method="trf",
            max_nfev=200,
            ftol=1e-6, xtol=1e-6,
        )
    except Exception as e:
        # Fall back to the initial guess if the optimizer fails.
        print(f"  [solve] exception: {e} — returning initial guess")
        K0 = build_K(theta0)
        D0 = theta0[3:3 + n_d]
        return K0, D0, float("inf")

    K = build_K(result.x)
    D = np.asarray(result.x[3:3 + n_d], dtype=np.float64)

    # Aggregate RMS: √(sum_of_squared_residuals / N_points)
    all_res = residuals(result.x)
    rms = float(np.sqrt(np.mean(all_res ** 2))) if len(all_res) else 0.0
    return K, D, rms


# ---------------------------------------------------------------------------
# Preview helpers
# ---------------------------------------------------------------------------

def undistort_preview(
    frame: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
    model: str,
    max_w: int = 700,
) -> np.ndarray:
    """Return a downsized undistorted copy of `frame` at ≤ max_w pixels wide."""
    H_img, W_img = frame.shape[:2]
    scale = min(1.0, max_w / W_img)
    small = cv2.resize(frame, (int(W_img * scale), int(H_img * scale)),
                       interpolation=cv2.INTER_AREA)
    # Scale K to match the resized frame (cx, cy, fx, fy all scale by `scale`).
    K_s = K.copy()
    K_s[0, 0] *= scale
    K_s[1, 1] *= scale
    K_s[0, 2] *= scale
    K_s[1, 2] *= scale
    try:
        if model == "fisheye":
            # Pick a new K that fits the full undistorted FoV.
            new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
                K_s, D.astype(np.float64), small.shape[1::-1], np.eye(3),
                balance=0.0,
            )
            und = cv2.fisheye.undistortImage(small, K_s, D.astype(np.float64),
                                             Knew=new_K)
        else:
            und = cv2.undistort(small, K_s, D.astype(np.float64))
    except cv2.error:
        und = small.copy()
    return und


# ---------------------------------------------------------------------------
# Interactive collection
# ---------------------------------------------------------------------------

LINE_COLORS = [
    (50, 200, 50),    # green
    (50, 200, 255),   # cyan-yellow
    (255, 100, 255),  # magenta
    (255, 180, 80),   # light blue
    (100, 255, 255),  # pale yellow
    (180, 180, 255),  # light red
    (255, 255, 180),  # light cyan
]


@dataclass
class LineClicks:
    name: str
    description: str
    points: list[tuple[float, float]] = field(default_factory=list)

    def as_ndarray(self) -> np.ndarray:
        return np.array(self.points, dtype=np.float64) if self.points else np.empty((0, 2))


@dataclass
class LensCalibration:
    name: str                          # "top" | "bot" | "full"
    image_size: tuple[int, int]        # (W, H)
    model: str                         # "fisheye" | "plumb_bob"
    lines: list[LineClicks]
    K: Optional[np.ndarray] = None
    D: Optional[np.ndarray] = None
    rms_px: Optional[float] = None

    def ready_lines(self, min_pts: int = 3) -> list[np.ndarray]:
        return [ln.as_ndarray() for ln in self.lines if len(ln.points) >= min_pts]


def collect_lens_clicks(
    cam_name: str,
    image: np.ndarray,
    model: str,
    pitch_length_m: float,
    pitch_width_m: float,
) -> LensCalibration:
    """Interactive click loop for ONE camera half.

    After every click, if ≥2 lines have ≥3 points each, re-solve (K, D) and
    update the side-panel undistorted preview.
    """
    H_img, W_img = image.shape[:2]
    scale = min(1.0, DISPLAY_MAX_W / (W_img + 700))  # leave 700 px for preview
    disp_w = int(round(W_img * scale))
    disp_h = int(round(H_img * scale))
    disp_main = cv2.resize(image, (disp_w, disp_h), interpolation=cv2.INTER_AREA)

    lines = [LineClicks(name=n, description=d) for n, d, _ in LINE_CATALOG]
    current_idx = 0
    state = {"click": None, "model": model}
    last_K: Optional[np.ndarray] = None
    last_D: Optional[np.ndarray] = None
    last_rms: Optional[float] = None

    window_name = f"lens [{cam_name}]"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["click"] = (x, y)

    cv2.setMouseCallback(window_name, on_mouse)

    BAR_H = 120
    PREVIEW_W = 700
    MINI_W, MINI_H = 260, 110

    def render() -> np.ndarray:
        # Left: main image with clicked points + in-progress line overlay.
        canvas = disp_main.copy()
        for i, ln in enumerate(lines):
            color = LINE_COLORS[i % len(LINE_COLORS)]
            if not ln.points:
                continue
            pts_disp = np.array([[p[0] * scale, p[1] * scale] for p in ln.points])
            for (px, py) in pts_disp.astype(int):
                cv2.circle(canvas, (px, py), 5, color, -1)
                cv2.circle(canvas, (px, py), 7, (0, 0, 0), 1)
            # Draw the best-fit line through the clicks (in display coords)
            if len(pts_disp) >= 2:
                centered = pts_disp - pts_disp.mean(axis=0)
                _, _, Vt = np.linalg.svd(centered, full_matrices=False)
                direction = Vt[0]
                center = pts_disp.mean(axis=0)
                p1 = center - direction * 2000
                p2 = center + direction * 2000
                cv2.line(canvas, tuple(p1.astype(int)), tuple(p2.astype(int)),
                         color, 1, cv2.LINE_AA)
        # Highlight current line's label in the corner.
        if current_idx < len(lines):
            cv2.putText(canvas, f"current: {lines[current_idx].name}",
                        (8, canvas.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        LINE_COLORS[current_idx % len(LINE_COLORS)], 2, cv2.LINE_AA)

        # Right: undistorted preview
        if last_K is not None and last_D is not None:
            preview = undistort_preview(image, last_K, last_D, state["model"],
                                        max_w=PREVIEW_W)
        else:
            preview = np.full((disp_h, PREVIEW_W, 3), 30, dtype=np.uint8)
            cv2.putText(preview, "(waiting for >= 2 lines with >= 3 pts each)",
                        (20, disp_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (200, 200, 200), 1, cv2.LINE_AA)
        # Pad preview to disp_h if needed
        if preview.shape[0] != disp_h or preview.shape[1] != PREVIEW_W:
            padded = np.zeros((disp_h, PREVIEW_W, 3), dtype=np.uint8)
            ph, pw = preview.shape[:2]
            padded[:ph, :pw] = preview[:disp_h, :PREVIEW_W]
            preview = padded
        cv2.putText(preview, "UNDISTORTED PREVIEW", (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 220, 255), 1, cv2.LINE_AA)

        body = np.hstack([canvas, preview])

        # Prompt bar across the top
        done = current_idx >= len(lines)
        bar = np.zeros((BAR_H, body.shape[1], 3), dtype=np.uint8)
        if done:
            heading = f"{cam_name}  —  all {len(lines)} lines visited"
            desc = "Press 'q' / ESC to finish, or 'u' to undo and re-click."
            meta = ""
        else:
            cur = lines[current_idx]
            heading = (f"{cam_name}  [{current_idx + 1}/{len(lines)}]  "
                       f"LINE:  ({len(cur.points)} clicks so far)")
            desc = cur.description
            ready = sum(1 for ln in lines if len(ln.points) >= 3)
            rms_str = f"RMS: {last_rms:.2f} px" if last_rms is not None else "RMS: n/a"
            meta = (f"model={state['model']}   "
                    f"ready_lines={ready}/{len(lines)}   {rms_str}")
        controls = ("left-click=add   n=next line   u=undo   r=reset   "
                    "t=toggle model   q/ESC=done")

        heading = _ascii_safe(heading)
        desc    = _ascii_safe(desc)
        meta    = _ascii_safe(meta)
        controls = _ascii_safe(controls)

        # Reserve space on the right for the mini-pitch inset.
        max_w = bar.shape[1] - MINI_W - 30
        cv2.putText(bar, heading,  (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 220, 255), 1, cv2.LINE_AA)
        desc_fit = _fit_text_width(desc, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2, max_w)
        cv2.putText(bar, desc_fit, (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
        if meta:
            cv2.putText(bar, meta, (10, 82),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1, cv2.LINE_AA)
        cv2.putText(bar, controls, (10, 108),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1, cv2.LINE_AA)

        # Mini-pitch inset with the current line highlighted in red — same
        # widget style as calibrate_match.py so the user can see *which*
        # line on the field we're on without decoding the name.
        segment = None
        if not done:
            segment = line_segment_on_pitch(
                lines[current_idx].name, pitch_length_m, pitch_width_m,
            )
        mini = draw_mini_pitch_with_line(
            pitch_length_m, pitch_width_m, segment,
            size_px=(MINI_W, MINI_H),
        )
        mini_x = bar.shape[1] - MINI_W - 5
        mini_y = (BAR_H - MINI_H) // 2
        if mini_x > 0:
            bar[mini_y:mini_y + MINI_H, mini_x:mini_x + MINI_W] = mini

        return np.vstack([bar, body])

    def try_refit() -> None:
        nonlocal last_K, last_D, last_rms
        ready = [ln.as_ndarray() for ln in lines if len(ln.points) >= 3]
        if len(ready) < 2:
            return
        K, D, rms = solve_intrinsics(
            ready, (W_img, H_img), state["model"],
            init_K=last_K, init_D=last_D,
        )
        last_K, last_D, last_rms = K, D, rms
        print(f"  [{cam_name}] refit: {len(ready)} lines, RMS={rms:.2f} px")

    print(f"\n[{cam_name}] click 5+ points along each suggested line. "
          f"Press 'n' to advance; 'q' when preview looks straight.")

    while True:
        cv2.imshow(window_name, render())
        key = cv2.waitKey(20) & 0xFF

        if state["click"] is not None and current_idx < len(lines):
            cx, cy = state["click"]
            state["click"] = None
            if cy < BAR_H:
                continue
            cy -= BAR_H
            # Clicks on the right (preview) panel should be ignored for
            # points collection.
            if cx >= disp_w:
                continue
            img_xy = (cx / scale, cy / scale)
            lines[current_idx].points.append(img_xy)
            print(f"  [{cam_name}] {lines[current_idx].name} += "
                  f"({img_xy[0]:.0f},{img_xy[1]:.0f})  "
                  f"[{len(lines[current_idx].points)} pts]")
            try_refit()

        if key == ord('n'):
            if current_idx < len(lines):
                ln = lines[current_idx]
                print(f"  [{cam_name}] advance from {ln.name} "
                      f"({len(ln.points)} pts)")
                current_idx += 1
        elif key == ord('u'):
            if current_idx < len(lines) and lines[current_idx].points:
                popped = lines[current_idx].points.pop()
                print(f"  undo: {lines[current_idx].name} -= "
                      f"({popped[0]:.0f},{popped[1]:.0f})")
                try_refit()
            else:
                # Fall back to previous line if current is empty.
                i = current_idx - 1
                while i >= 0 and not lines[i].points:
                    i -= 1
                if i >= 0:
                    popped = lines[i].points.pop()
                    current_idx = i
                    print(f"  undo back to {lines[i].name} -= "
                          f"({popped[0]:.0f},{popped[1]:.0f})")
                    try_refit()
                else:
                    print("  nothing to undo")
        elif key == ord('r'):
            for ln in lines:
                ln.points = []
            current_idx = 0
            last_K = last_D = last_rms = None
            print("  reset — click everything again")
        elif key == ord('t'):
            state["model"] = "plumb_bob" if state["model"] == "fisheye" else "fisheye"
            last_K = last_D = last_rms = None
            print(f"  toggled model → {state['model']}")
            try_refit()
        elif key == ord('q') or key == 27:
            break

    cv2.destroyWindow(window_name)

    total_clicks = sum(len(ln.points) for ln in lines)
    ready_lines = sum(1 for ln in lines if len(ln.points) >= 3)
    print(f"[{cam_name}] done — {total_clicks} clicks across "
          f"{ready_lines} ready lines")

    # Final solve with relaxed iterations.
    if ready_lines >= 2:
        try_refit()

    return LensCalibration(
        name=cam_name,
        image_size=(W_img, H_img),
        model=state["model"],
        lines=lines,
        K=last_K,
        D=last_D,
        rms_px=last_rms,
    )


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def merge_into_match_json(match_path: Path, calibrations: list[LensCalibration],
                          video_path: Path, layout: str,
                          pitch_length_m: float, pitch_width_m: float,
                          teams: dict) -> dict:
    """Merge lens calibrations into an existing match.json (create if missing)."""
    if match_path.exists():
        with open(match_path) as f:
            out = json.load(f)
    else:
        out = {
            "video_path": str(video_path),
            "layout": layout,
            "pitch": {
                "length_m": pitch_length_m,
                "width_m":  pitch_width_m,
                "periods":  [],
            },
            "teams": teams,
            "cameras": {},
        }
    cams = out.setdefault("cameras", {})
    for cal in calibrations:
        cam = cams.setdefault(cal.name, {})
        cam["image_size"] = list(cal.image_size)
        if cal.K is not None and cal.D is not None:
            cam["lens"] = {
                "model": cal.model,
                "K": cal.K.tolist(),
                "D": cal.D.tolist(),
                "rms_px": cal.rms_px,
                "lines": [
                    {"name": ln.name, "points": [list(p) for p in ln.points]}
                    for ln in cal.lines if ln.points
                ],
            }
        else:
            # Preserve any prior lens block if solve failed.
            pass
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1] if __doc__ else None)
    p.add_argument("--config",    type=Path, default=Path("config.yaml"))
    p.add_argument("--video",     type=Path, default=None,
                   help="override source.video")
    p.add_argument("--layout",    choices=["dual", "single"], default=None,
                   help="override source.layout")
    p.add_argument("--camera",    choices=["top", "bot", "full", "all"], default="all",
                   help="which camera(s) to calibrate (default: all present)")
    p.add_argument("--model",     choices=["fisheye", "plumb_bob"], default="fisheye",
                   help="distortion model (default: fisheye for ~120°+ lenses)")
    p.add_argument("--frame-sec", type=float, default=5.0, dest="frame_sec")
    p.add_argument("--output",    type=Path, default=None,
                   help="path to match.json (default: data/calibration/match.json)")
    p.add_argument("--dry-run",   action="store_true",
                   help="print line catalog + exit without UI")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    with args.config.open() as f:
        cfg = yaml.safe_load(f)
    root = args.config.resolve().parent

    def resolve(p: Path) -> Path:
        p = Path(p)
        return p if p.is_absolute() else (root / p)

    video_path = args.video or resolve(Path(cfg["source"]["video"]))
    layout     = args.layout or cfg["source"]["layout"]
    length_m   = float(cfg.get("pitch", {}).get("length_m", 100.0))
    width_m    = float(cfg.get("pitch", {}).get("width_m", 64.0))
    output_path = args.output or (root / "data" / "calibration" / "match.json")

    print("calibrate_lens.py — Stage A.0 (lens self-calibration)")
    print(f"  video:   {video_path}")
    print(f"  layout:  {layout}")
    print(f"  model:   {args.model}")
    print(f"  camera:  {args.camera}")
    print(f"  output:  {output_path}")

    if args.dry_run:
        print(f"\nLine catalog ({len(LINE_CATALOG)} entries):")
        for name, desc, min_pts in LINE_CATALOG:
            print(f"  {name:22s} (min {min_pts} pts)  {desc}")
        return 0

    frame = grab_frame(video_path, args.frame_sec)
    print(f"  frame:   {frame.shape[1]}x{frame.shape[0]} at t={args.frame_sec}s")

    if layout == "dual":
        top_img, bot_img = split_dual(frame)
        cam_inputs = [("top", top_img), ("bot", bot_img)]
    else:
        cam_inputs = [("full", frame)]

    if args.camera != "all":
        cam_inputs = [(n, im) for n, im in cam_inputs if n == args.camera]
        if not cam_inputs:
            print(f"ERROR: --camera {args.camera} not present in {layout} layout")
            return 1

    calibrations: list[LensCalibration] = []
    for cam_name, cam_image in cam_inputs:
        cal = collect_lens_clicks(cam_name, cam_image, args.model,
                                  length_m, width_m)
        calibrations.append(cal)
        if cal.K is None:
            print(f"  [{cam_name}] SKIPPED solve — need ≥ 2 lines × 3 pts.")
        else:
            print(f"  [{cam_name}] final RMS = {cal.rms_px:.2f} px   "
                  f"f={cal.K[0,0]:.1f}  cx={cal.K[0,2]:.1f}  cy={cal.K[1,2]:.1f}")

    # Persist
    teams = {tid: {"display_name": t.get("display_name", tid),
                   "jersey_color": t.get("jersey_color"),
                   "goalkeeper_color": None}
             for tid, t in cfg.get("teams", {}).items()}
    merged = merge_into_match_json(
        output_path, calibrations, video_path, layout,
        length_m, width_m, teams,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        json.dump(merged, f, indent=2)
    print(f"\nWrote lens calibration into {output_path}")
    print("Next: re-run `./run.sh v0-calibrate` so Stage A clicks on the "
          "undistorted view, then `./run.sh v0-test`.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
