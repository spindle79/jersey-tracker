#!/usr/bin/env python3
"""
calibrate_match.py — Stage A of gameplay analysis.

Per-match interactive setup. Produces data/calibration/match.json, which is
the canonical input to every downstream gameplay-analysis stage (ball
tracking, projection to pitch, possession, events, metrics, clips).

Collects four things per match:

  1. Pitch homography per camera half.
     For the Veo dual-cam layout we calibrate top and bottom halves
     separately. User clicks on known pitch keypoints (center spot,
     penalty-area corners, etc.) and we solve cv2.findHomography from the
     image→pitch correspondences. The homography is stable for the whole
     match because the camera is fixed.

  2. Period boundaries + home-attack direction per period.
     Youth 3-period format: teams may or may not switch sides between
     periods, so we need an explicit (start_s, end_s, home_attacks) for
     each period. Entered via stdin.

  3. Goalkeeper jersey colors for home and away.
     Varies match-to-match. Entered as hex (e.g. "#ffd700") or skipped
     (null) if not known yet.

  4. Pitch dimensions (pulled from config.yaml, confirmable via prompt).

Pitch coordinate frame:
  Origin at the center spot. +x runs toward one goal (the "right" goal
  from the top-camera POV), −x toward the other. +y runs "down" in the
  top-camera frame (toward the bottom of the image). All distances in
  meters.

Usage:
    python scripts/calibrate_match.py                        # uses config.yaml
    python scripts/calibrate_match.py --frame-sec 30         # calibrate on a later frame (default 5s)
    python scripts/calibrate_match.py --video path/to/clip.mp4
    python scripts/calibrate_match.py --output custom.json
    python scripts/calibrate_match.py --dry-run              # print schema + exit, no UI

The interactive window supports:
  - left-click:  mark the currently-prompted keypoint at the clicked pixel
  - 'n':         skip this keypoint (not visible in this camera half)
  - 'u':         undo the last click
  - 'r':         reset all clicks for this camera half
  - 'q' / ESC:   finish this camera half (must have ≥ 4 clicks to solve H)
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import yaml


# ---------------------------------------------------------------------------
# Pitch keypoint catalog
# ---------------------------------------------------------------------------
#
# Coordinates for an 11-a-side 100×64 youth pitch, origin at center spot.
# x spans −50..+50 (length), y spans −32..+32 (width).
#
# For v0 we use the full-size penalty-area dimensions (16.5m × 40.32m). For
# 11-a-side youth these are slightly smaller in some leagues, but the error
# is a few meters and well below the homography noise floor.

def build_keypoint_catalog(length_m: float, width_m: float) -> list[tuple[str, tuple[float, float], str]]:
    """Return the standard (name, (x_m, y_m), description) list for a pitch.

    Keypoints are ordered roughly center-outward so the user can stop
    clicking at any point and still have a usable homography.

    Naming convention (for the machine-readable `name`):
      - L / R  = left or right half of the pitch (from the top-camera POV)
      - T / B  = top or bottom side of the pitch (y axis)
      - TL/TR/BL/BR = corners of a box

    The `description` is the human-readable prompt shown to the user — it
    describes the exact spot on the pitch in plain English so they know
    where to click without having to decode the name.
    """
    L, W = length_m / 2.0, width_m / 2.0
    # Center-circle radius is 9.15m (same at all ages).
    R = 9.15
    # Penalty area: 16.5m deep × 40.32m wide (full-size; close enough for youth).
    pen_depth, pen_half_width = 16.5, 40.32 / 2.0
    # Goal area (6-yard box): 5.5m deep × 18.32m wide.
    goal_depth, goal_half_width = 5.5, 18.32 / 2.0
    # Penalty spot: 11m from goal line (youth variant; adult is 11m too).
    pen_spot_from_goal = 11.0
    # Goal posts: 7.32m goal, so ±3.66m from centerline.
    goal_half_width_posts = 3.66

    return [
        # Center line / circle
        ("center_spot",           (0.0, 0.0),
         "CENTER SPOT (dot in the middle of the center circle)"),
        ("center_circle_top",     (0.0, -R),
         "TOP of the CENTER CIRCLE (where the circle meets the midline's upper half)"),
        ("center_circle_bot",     (0.0,  R),
         "BOTTOM of the CENTER CIRCLE (where the circle meets the midline's lower half)"),
        ("midline_top",           (0.0, -W),
         "TOP end of the MIDLINE (midline meets the top sideline)"),
        ("midline_bot",           (0.0,  W),
         "BOTTOM end of the MIDLINE (midline meets the bottom sideline)"),
        # Corners
        ("corner_LT",             (-L, -W),
         "TOP-LEFT corner flag of the pitch"),
        ("corner_LB",             (-L,  W),
         "BOTTOM-LEFT corner flag of the pitch"),
        ("corner_RT",             ( L, -W),
         "TOP-RIGHT corner flag of the pitch"),
        ("corner_RB",             ( L,  W),
         "BOTTOM-RIGHT corner flag of the pitch"),
        # Left-side penalty spot + area + goal area + posts
        ("pen_spot_left",         (-L + pen_spot_from_goal, 0.0),
         "LEFT PENALTY SPOT (dot inside the left penalty box, 11m from goal)"),
        ("pen_area_L_TL",         (-L,                    -pen_half_width),
         "LEFT penalty area — TOP-LEFT corner (on the left goal line, top side)"),
        ("pen_area_L_TR",         (-L + pen_depth,        -pen_half_width),
         "LEFT penalty area — TOP-RIGHT corner (top corner farthest from the goal)"),
        ("pen_area_L_BR",         (-L + pen_depth,         pen_half_width),
         "LEFT penalty area — BOTTOM-RIGHT corner (bottom corner farthest from goal)"),
        ("pen_area_L_BL",         (-L,                     pen_half_width),
         "LEFT penalty area — BOTTOM-LEFT corner (on the left goal line, bottom side)"),
        ("goal_area_L_TR",        (-L + goal_depth,       -goal_half_width),
         "LEFT 6-YARD BOX — TOP-RIGHT corner (small box, corner farthest from goal, top)"),
        ("goal_area_L_BR",        (-L + goal_depth,        goal_half_width),
         "LEFT 6-YARD BOX — BOTTOM-RIGHT corner (small box, corner farthest from goal, bottom)"),
        ("goal_post_L_top",       (-L,                    -goal_half_width_posts),
         "LEFT goal — TOP goalpost (where the top post meets the ground)"),
        ("goal_post_L_bot",       (-L,                     goal_half_width_posts),
         "LEFT goal — BOTTOM goalpost (where the bottom post meets the ground)"),
        # Right-side penalty spot + area + goal area + posts
        ("pen_spot_right",        ( L - pen_spot_from_goal, 0.0),
         "RIGHT PENALTY SPOT (dot inside the right penalty box, 11m from goal)"),
        ("pen_area_R_TL",         ( L - pen_depth,        -pen_half_width),
         "RIGHT penalty area — TOP-LEFT corner (top corner farthest from the goal)"),
        ("pen_area_R_TR",         ( L,                    -pen_half_width),
         "RIGHT penalty area — TOP-RIGHT corner (on the right goal line, top side)"),
        ("pen_area_R_BR",         ( L,                     pen_half_width),
         "RIGHT penalty area — BOTTOM-RIGHT corner (on the right goal line, bottom side)"),
        ("pen_area_R_BL",         ( L - pen_depth,         pen_half_width),
         "RIGHT penalty area — BOTTOM-LEFT corner (bottom corner farthest from goal)"),
        ("goal_area_R_TL",        ( L - goal_depth,       -goal_half_width),
         "RIGHT 6-YARD BOX — TOP-LEFT corner (small box, corner farthest from goal, top)"),
        ("goal_area_R_BL",        ( L - goal_depth,        goal_half_width),
         "RIGHT 6-YARD BOX — BOTTOM-LEFT corner (small box, corner farthest from goal, bottom)"),
        ("goal_post_R_top",       ( L,                    -goal_half_width_posts),
         "RIGHT goal — TOP goalpost (where the top post meets the ground)"),
        ("goal_post_R_bot",       ( L,                     goal_half_width_posts),
         "RIGHT goal — BOTTOM goalpost (where the bottom post meets the ground)"),
    ]


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Keypoint:
    name: str
    pitch_xy: tuple[float, float]
    description: str = ""   # human-readable prompt shown during click collection
    image_xy: Optional[tuple[float, float]] = None  # None if skipped


@dataclass
class CameraCalibration:
    name: str                          # "top", "bot", or "full"
    image_size: tuple[int, int]        # (width, height)
    keypoints: list[Keypoint]
    H: Optional[list[list[float]]] = None  # 3×3 homography image → pitch, or None

    def solve(self) -> tuple[bool, str]:
        """Solve the homography from clicked keypoints. Returns (ok, message)."""
        clicked = [k for k in self.keypoints if k.image_xy is not None]
        if len(clicked) < 4:
            return False, f"need ≥ 4 clicked keypoints, have {len(clicked)}"
        src = np.array([k.image_xy for k in clicked], dtype=np.float32)
        dst = np.array([k.pitch_xy for k in clicked], dtype=np.float32)
        H, mask = cv2.findHomography(src, dst, method=cv2.RANSAC, ransacReprojThreshold=8.0)
        if H is None:
            return False, "cv2.findHomography returned None (degenerate configuration?)"
        self.H = H.tolist()
        inliers = int(mask.sum()) if mask is not None else len(clicked)
        return True, f"solved with {inliers}/{len(clicked)} inliers"


@dataclass
class Period:
    start_s: float
    end_s: float
    home_attacks: str   # "left" or "right"


@dataclass
class MatchCalibration:
    video_path: str
    layout: str                        # "dual" or "single"
    pitch_length_m: float
    pitch_width_m: float
    periods: list[Period]
    teams: dict                        # {"home": {jersey_color, goalkeeper_color}, "away": {...}}
    cameras: list[CameraCalibration]

    def to_json(self) -> dict:
        return {
            "video_path": self.video_path,
            "layout": self.layout,
            "pitch": {
                "length_m": self.pitch_length_m,
                "width_m":  self.pitch_width_m,
                "periods": [asdict(p) for p in self.periods],
            },
            "teams": self.teams,
            "cameras": {
                cam.name: {
                    "image_size": list(cam.image_size),
                    "H": cam.H,
                    "keypoints": [
                        {
                            "name": k.name,
                            "pitch_xy": list(k.pitch_xy),
                            "image_xy": list(k.image_xy) if k.image_xy is not None else None,
                        }
                        for k in cam.keypoints
                    ],
                }
                for cam in self.cameras
            },
        }


# ---------------------------------------------------------------------------
# Frame extraction
# ---------------------------------------------------------------------------

def load_existing_lens(match_path: Path) -> dict[str, dict]:
    """Return {camera_name → lens_dict} from match.json, or {} if none.

    `lens_dict` keys: model ('fisheye'|'plumb_bob'), K (3x3 list), D (list).
    Used to show the user an undistorted view for keypoint clicking when
    they've already run calibrate_lens.py.
    """
    if not match_path.exists():
        return {}
    try:
        with open(match_path) as f:
            data = json.load(f)
    except Exception:
        return {}
    out: dict[str, dict] = {}
    for cam_name, cam in data.get("cameras", {}).items():
        lens = cam.get("lens")
        if lens and lens.get("K") and lens.get("D"):
            out[cam_name] = lens
    return out


def undistort_image_for_clicks(image: np.ndarray, lens: dict) -> tuple[np.ndarray, np.ndarray]:
    """Undistort an image for the click UI; returns (undistorted_image, K_used).

    Picks a new camera matrix that fits the full undistorted FoV inside the
    same frame size, so the user can still see corners. Returns K_used so
    the caller can know which intrinsics the homography is being fit
    against (downstream code reads cam.image_size and the lens block from
    match.json — the undistorted view uses K_used as the effective camera
    matrix going into the homography).
    """
    K = np.array(lens["K"], dtype=np.float64)
    D = np.array(lens["D"], dtype=np.float64)
    model = lens.get("model", "fisheye")
    h, w = image.shape[:2]
    if model == "fisheye":
        new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            K, D, (w, h), np.eye(3), balance=0.0,
        )
        und = cv2.fisheye.undistortImage(image, K, D, Knew=new_K)
        return und, new_K
    else:
        new_K, _ = cv2.getOptimalNewCameraMatrix(K, D, (w, h), 0)
        und = cv2.undistort(image, K, D, None, new_K)
        return und, new_K


def grab_frame(video_path: Path, at_sec: float) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    duration = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / fps
    if at_sec > duration:
        cap.release()
        raise RuntimeError(f"--frame-sec {at_sec} is past end of video ({duration:.1f}s)")
    cap.set(cv2.CAP_PROP_POS_MSEC, at_sec * 1000.0)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not read a frame at {at_sec}s from {video_path}")
    return frame


def split_dual(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a dual-camera frame into (top, bottom) halves."""
    h = frame.shape[0] // 2
    return frame[:h].copy(), frame[h:].copy()


# ---------------------------------------------------------------------------
# Interactive click collection
# ---------------------------------------------------------------------------

# Rendered at max 1400px wide so it fits on a laptop screen; we undo the
# scale when recording image_xy so the stored coordinates are in the
# original image frame.
DISPLAY_MAX_W = 1400


def _ascii_safe(s: str) -> str:
    """Replace characters cv2.putText can't render (it only handles ASCII).

    Unicode glyphs like em-dashes silently render as '???'. We round-trip
    through latin-1 with replacements so the rendered text matches the
    source as closely as possible without relying on a TrueType font.
    """
    return (s.replace("—", " - ")
             .replace("–", "-")
             .replace("\u2018", "'").replace("\u2019", "'")
             .replace("\u201c", '"').replace("\u201d", '"')
             .encode("ascii", errors="replace")
             .decode("ascii"))


def _fit_text_width(text: str, font, scale: float, thickness: int, max_w: int) -> str:
    """Truncate text + ellipsis until cv2.getTextSize fits in max_w pixels."""
    if cv2.getTextSize(text, font, scale, thickness)[0][0] <= max_w:
        return text
    ell = "..."
    s = text
    while s and cv2.getTextSize(s + ell, font, scale, thickness)[0][0] > max_w:
        s = s[:-1]
    return s + ell


def draw_mini_pitch(
    length_m: float,
    width_m: float,
    target_xy_m: tuple[float, float] | None,
    size_px: tuple[int, int] = (260, 170),
) -> np.ndarray:
    """Draw a small top-down pitch diagram with a red marker at target_xy_m.

    Returns a BGR image of the given size. Used as an inset in the
    calibration window so the user can see *where on the pitch* the
    currently-requested keypoint is, instead of having to decode the name.
    """
    W, H = size_px
    img = np.full((H, W, 3), 35, dtype=np.uint8)  # dark green-ish backdrop
    # Pitch area leaves a 10px margin
    pad = 10
    px_per_m_x = (W - 2 * pad) / length_m
    px_per_m_y = (H - 2 * pad) / width_m
    scale = min(px_per_m_x, px_per_m_y)
    pitch_w_px = int(length_m * scale)
    pitch_h_px = int(width_m  * scale)
    x0 = (W - pitch_w_px) // 2
    y0 = (H - pitch_h_px) // 2

    def to_px(x_m: float, y_m: float) -> tuple[int, int]:
        # Pitch origin is center spot; +x right, +y down.
        u = x0 + int((x_m + length_m / 2.0) * scale)
        v = y0 + int((y_m + width_m  / 2.0) * scale)
        return u, v

    green = (60, 140, 60)
    white = (235, 235, 235)

    # Grass fill
    cv2.rectangle(img, (x0, y0), (x0 + pitch_w_px, y0 + pitch_h_px), green, -1)
    # Boundary + midline
    cv2.rectangle(img, (x0, y0), (x0 + pitch_w_px, y0 + pitch_h_px), white, 1)
    mid_u = x0 + pitch_w_px // 2
    cv2.line(img, (mid_u, y0), (mid_u, y0 + pitch_h_px), white, 1)
    # Center circle + spot
    cv2.circle(img, (mid_u, y0 + pitch_h_px // 2), max(2, int(9.15 * scale)), white, 1)
    cv2.circle(img, (mid_u, y0 + pitch_h_px // 2), 2, white, -1)
    # Penalty areas (16.5 × 40.32 in the real world)
    pen_w = int(16.5 * scale)
    pen_h = int(40.32 * scale)
    pen_y0 = y0 + (pitch_h_px - pen_h) // 2
    cv2.rectangle(img, (x0,              pen_y0),
                       (x0 + pen_w,      pen_y0 + pen_h), white, 1)
    cv2.rectangle(img, (x0 + pitch_w_px - pen_w, pen_y0),
                       (x0 + pitch_w_px,         pen_y0 + pen_h), white, 1)
    # 6-yard boxes (5.5 × 18.32)
    ga_w = int(5.5 * scale)
    ga_h = int(18.32 * scale)
    ga_y0 = y0 + (pitch_h_px - ga_h) // 2
    cv2.rectangle(img, (x0,              ga_y0),
                       (x0 + ga_w,       ga_y0 + ga_h), white, 1)
    cv2.rectangle(img, (x0 + pitch_w_px - ga_w, ga_y0),
                       (x0 + pitch_w_px,        ga_y0 + ga_h), white, 1)

    # Target marker
    if target_xy_m is not None:
        u, v = to_px(*target_xy_m)
        cv2.drawMarker(img, (u, v), (0, 0, 255),
                       markerType=cv2.MARKER_CROSS, markerSize=14, thickness=2)
        cv2.circle(img, (u, v), 9, (0, 0, 255), 2)

    return img


def collect_clicks(
    cam_name: str,
    image: np.ndarray,
    catalog: list[tuple[str, tuple[float, float], str]],
    pitch_length_m: float,
    pitch_width_m: float,
) -> CameraCalibration:
    """Interactive loop: show image, prompt user through keypoints, collect clicks."""
    H_img, W_img = image.shape[:2]
    scale = min(1.0, DISPLAY_MAX_W / W_img)
    disp_size = (int(round(W_img * scale)), int(round(H_img * scale)))
    base_display = cv2.resize(image, disp_size, interpolation=cv2.INTER_AREA)

    keypoints = [Keypoint(name=n, pitch_xy=xy, description=d) for n, xy, d in catalog]
    current_idx = 0
    window_name = f"calibrate [{cam_name}]"

    state = {"click": None}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["click"] = (x, y)

    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window_name, on_mouse)

    # Prompt bar layout: tall enough for a large description plus small
    # metadata plus a controls line plus a mini-pitch inset on the right.
    BAR_H = 120
    MINI_W, MINI_H = 260, 110

    def render() -> np.ndarray:
        canvas = base_display.copy()
        # Overlay already-clicked points
        for i, k in enumerate(keypoints):
            if k.image_xy is None:
                continue
            cx, cy = int(k.image_xy[0] * scale), int(k.image_xy[1] * scale)
            cv2.circle(canvas, (cx, cy), 6, (0, 255, 255), -1)
            cv2.circle(canvas, (cx, cy), 8, (0, 0, 0), 2)
            cv2.putText(canvas, k.name, (cx + 10, cy - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)

        # Prompt bar
        done = current_idx >= len(keypoints)
        bar = np.zeros((BAR_H, canvas.shape[1], 3), dtype=np.uint8)

        if done:
            heading = f"{cam_name}  —  all {len(keypoints)} keypoints visited"
            desc = "Press 'q' / ESC to finish, or 'u' to undo and re-click."
            meta = ""
        else:
            kp = keypoints[current_idx]
            heading = f"{cam_name}  [{current_idx + 1}/{len(keypoints)}]  CLICK:"
            desc = kp.description or kp.name
            meta = (f"name={kp.name}   "
                    f"pitch=({kp.pitch_xy[0]:+.1f}, {kp.pitch_xy[1]:+.1f}) m")
        controls = "left-click = mark   n = skip   u = undo   r = reset   q / ESC = done"

        # cv2.putText only renders ASCII; em-dashes etc. become '???'.
        heading = _ascii_safe(heading)
        desc    = _ascii_safe(desc)
        meta    = _ascii_safe(meta)
        controls = _ascii_safe(controls)

        # Available width = bar width minus mini-pitch inset and margins.
        max_desc_w = bar.shape[1] - MINI_W - 30

        # Heading (small, muted)
        cv2.putText(bar, heading, (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 220, 255), 1, cv2.LINE_AA)
        # Description (large, prominent) — fit-truncate to available width
        desc_fit = _fit_text_width(
            desc, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2, max_desc_w)
        cv2.putText(bar, desc_fit, (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
        # Meta (small, muted)
        if meta:
            cv2.putText(bar, meta, (10, 82),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1, cv2.LINE_AA)
        # Controls (small, muted)
        cv2.putText(bar, controls, (10, 108),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1, cv2.LINE_AA)

        # Mini-pitch inset on the right side of the bar
        target_xy = None if done else keypoints[current_idx].pitch_xy
        mini = draw_mini_pitch(
            pitch_length_m, pitch_width_m, target_xy,
            size_px=(MINI_W, MINI_H),
        )
        # Place inset at the right edge with a 5px inside-bar margin.
        mini_x = bar.shape[1] - MINI_W - 5
        mini_y = (BAR_H - MINI_H) // 2
        if mini_x > 0:
            bar[mini_y:mini_y + MINI_H, mini_x:mini_x + MINI_W] = mini

        return np.vstack([bar, canvas])

    print(f"\n[{cam_name}] click each labeled pitch keypoint in turn. "
          f"Press 'n' to skip a keypoint that isn't visible.")

    while True:
        cv2.imshow(window_name, render())
        key = cv2.waitKey(20) & 0xFF

        # Consume any queued click from the mouse callback
        if state["click"] is not None and current_idx < len(keypoints):
            cx, cy = state["click"]
            state["click"] = None
            # Translate display coords to full-image coords
            # The rendered canvas has the prompt bar on top; ignore clicks that
            # landed in the bar.
            if cy < BAR_H:
                continue
            cy -= BAR_H
            img_xy = (cx / scale, cy / scale)
            keypoints[current_idx].image_xy = img_xy
            print(f"  [{current_idx + 1}] {keypoints[current_idx].name} @ image ({img_xy[0]:.0f},{img_xy[1]:.0f})")
            current_idx += 1
            if current_idx >= len(keypoints):
                print(f"  [{cam_name}] all keypoints visited — press 'q' to finish.")

        if key == ord('n'):
            if current_idx < len(keypoints):
                print(f"  [{current_idx + 1}] {keypoints[current_idx].name} SKIPPED")
                current_idx += 1
        elif key == ord('u'):
            # Undo: step back to the last clicked keypoint and clear it.
            i = current_idx - 1
            while i >= 0 and keypoints[i].image_xy is None:
                i -= 1
            if i >= 0:
                print(f"  undo {keypoints[i].name}")
                keypoints[i].image_xy = None
                current_idx = i
            else:
                print("  nothing to undo")
        elif key == ord('r'):
            for k in keypoints:
                k.image_xy = None
            current_idx = 0
            print("  reset — click everything again")
        elif key == ord('q') or key == 27:  # 'q' or ESC
            break

    cv2.destroyWindow(window_name)
    clicked = sum(1 for k in keypoints if k.image_xy is not None)
    print(f"[{cam_name}] done — {clicked}/{len(keypoints)} keypoints clicked")

    return CameraCalibration(
        name=cam_name,
        image_size=(W_img, H_img),
        keypoints=keypoints,
    )


# ---------------------------------------------------------------------------
# Stdin prompts for the non-visual inputs
# ---------------------------------------------------------------------------

def prompt_float(prompt: str, default: Optional[float] = None) -> float:
    while True:
        s = input(f"{prompt}" + (f" [{default}]: " if default is not None else ": ")).strip()
        if not s and default is not None:
            return default
        try:
            return float(s)
        except ValueError:
            print("  not a number, try again")


def prompt_int(prompt: str, default: Optional[int] = None) -> int:
    while True:
        s = input(f"{prompt}" + (f" [{default}]: " if default is not None else ": ")).strip()
        if not s and default is not None:
            return default
        try:
            return int(s)
        except ValueError:
            print("  not an integer, try again")


def prompt_choice(prompt: str, choices: list[str], default: Optional[str] = None) -> str:
    choices_str = "/".join(choices)
    while True:
        s = input(f"{prompt} ({choices_str})" + (f" [{default}]: " if default else ": ")).strip().lower()
        if not s and default:
            return default
        if s in choices:
            return s
        print(f"  pick one of {choices_str}")


def prompt_hex_or_none(prompt: str) -> Optional[str]:
    s = input(f"{prompt} (hex like #ffd700, or blank to skip): ").strip()
    if not s:
        return None
    if not s.startswith("#"):
        s = "#" + s
    if len(s) != 7 or any(c not in "0123456789abcdefABCDEF" for c in s[1:]):
        print("  malformed hex, skipping")
        return None
    return s.lower()


def collect_periods(video_duration_s: float) -> list[Period]:
    """Prompt the user for period boundaries and home-attack direction."""
    print("\n--- Periods ---")
    print(f"Video is {video_duration_s:.1f}s long.")
    default_n = 1 if video_duration_s < 600 else 3
    n = prompt_int("How many periods in this clip?", default=default_n)
    periods: list[Period] = []
    # Sensible defaults: split evenly with no break.
    segment = video_duration_s / max(n, 1)
    prev_end = 0.0
    for i in range(n):
        print(f"\nPeriod {i + 1}:")
        start = prompt_float("  start_s", default=round(prev_end, 1))
        end = prompt_float("  end_s",   default=round(min(prev_end + segment, video_duration_s), 1))
        attacks = prompt_choice("  home_attacks", ["left", "right"], default="right" if i % 2 == 0 else "left")
        periods.append(Period(start_s=start, end_s=end, home_attacks=attacks))
        prev_end = end
    return periods


def collect_goalkeeper_colors(cfg_teams: dict) -> dict:
    """Augment each team's config entry with a goalkeeper_color input."""
    print("\n--- Goalkeeper colors ---")
    out: dict = {}
    for team_id, team in cfg_teams.items():
        out[team_id] = {
            "display_name":   team.get("display_name", team_id),
            "jersey_color":   team.get("jersey_color"),
            "goalkeeper_color": None,
        }
        print(f"\n{out[team_id]['display_name']} ({team_id}):")
        print(f"  field player jersey: {team.get('jersey_color')}")
        out[team_id]["goalkeeper_color"] = prompt_hex_or_none("  goalkeeper jersey")
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def video_duration(video_path: Path) -> float:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n   = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    cap.release()
    return n / fps


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1] if __doc__ else None)
    p.add_argument("--config",    type=Path, default=Path("config.yaml"),
                   help="path to config.yaml (default: config.yaml)")
    p.add_argument("--video",     type=Path, default=None,
                   help="override source.video")
    p.add_argument("--layout",    choices=["dual", "single"], default=None,
                   help="override source.layout")
    p.add_argument("--frame-sec", type=float, default=5.0, dest="frame_sec",
                   help="timestamp in video at which to grab the calibration frame (default 5.0)")
    p.add_argument("--output",    type=Path, default=None,
                   help="path to write match.json (default: data/calibration/match.json)")
    p.add_argument("--dry-run",   action="store_true",
                   help="print inputs and output schema, then exit — no interactive UI")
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

    print("calibrate_match.py — Stage A")
    print(f"  video:   {video_path}")
    print(f"  layout:  {layout}")
    print(f"  pitch:   {length_m} × {width_m} m")
    print(f"  output:  {output_path}")

    if args.dry_run:
        # Build a schema-shaped object with empty values and dump it for inspection.
        catalog = build_keypoint_catalog(length_m, width_m)
        cams: list[CameraCalibration] = []
        cam_names = ["top", "bot"] if layout == "dual" else ["full"]
        for name in cam_names:
            cams.append(CameraCalibration(
                name=name,
                image_size=(0, 0),
                keypoints=[Keypoint(name=n, pitch_xy=xy, description=d)
                           for n, xy, d in catalog],
            ))
        calib = MatchCalibration(
            video_path=str(video_path),
            layout=layout,
            pitch_length_m=length_m,
            pitch_width_m=width_m,
            periods=[],
            teams={tid: {"display_name": t.get("display_name", tid),
                         "jersey_color": t.get("jersey_color"),
                         "goalkeeper_color": None}
                   for tid, t in cfg.get("teams", {}).items()},
            cameras=cams,
        )
        print("\n--- dry-run schema preview ---")
        print(json.dumps(calib.to_json(), indent=2)[:2000] + "\n...(truncated)")
        print(f"\n{len(catalog)} keypoints in catalog")
        for name, xy, desc in catalog:
            print(f"  {name:22s} pitch=({xy[0]:+7.2f}, {xy[1]:+7.2f})  {desc}")
        return 0

    # --- Collect clicks per camera half ---
    frame = grab_frame(video_path, args.frame_sec)
    H_full, W_full = frame.shape[:2]
    print(f"  frame:   {W_full}×{H_full} at t={args.frame_sec}s")

    catalog = build_keypoint_catalog(length_m, width_m)
    cams: list[CameraCalibration] = []

    # If a prior calibrate_lens.py run already produced lens intrinsics,
    # show the user the *undistorted* frame so straight pitch lines are
    # actually straight. The homography we fit will then be on undistorted
    # image coords — exactly what project_to_pitch.py expects.
    existing_lens = load_existing_lens(output_path)
    if existing_lens:
        print(f"  lens calib found for: {sorted(existing_lens.keys())} — "
              f"clicking against undistorted view")
    else:
        print("  no lens calib — clicking against raw distorted view "
              "(consider running calibrate_lens.py first)")

    # Per-camera projection matrix used for the undistorted view (the
    # "P" matrix passed to undistortPoints). Must be persisted into
    # match.json so project_to_pitch.py undistorts to the same frame H
    # was fit against. None for cameras with no lens calib.
    cam_P: dict[str, list[list[float]]] = {}

    def prep(cam_name: str, img: np.ndarray) -> np.ndarray:
        lens = existing_lens.get(cam_name)
        if lens is None:
            return img
        und, new_K = undistort_image_for_clicks(img, lens)
        cam_P[cam_name] = new_K.tolist()
        return und

    if layout == "dual":
        top_img, bot_img = split_dual(frame)
        cams.append(collect_clicks("top", prep("top", top_img),
                                   catalog, length_m, width_m))
        cams.append(collect_clicks("bot", prep("bot", bot_img),
                                   catalog, length_m, width_m))
    else:
        cams.append(collect_clicks("full", prep("full", frame),
                                   catalog, length_m, width_m))

    for cam in cams:
        ok, msg = cam.solve()
        marker = "OK " if ok else "XX "
        print(f"[{cam.name}] {marker}homography: {msg}")
        if not ok:
            print(f"       aborting — fix clicks for '{cam.name}' and re-run")
            return 1

    # --- Periods ---
    duration = video_duration(video_path)
    periods = collect_periods(duration)

    # --- GK colors ---
    teams = collect_goalkeeper_colors(cfg.get("teams", {}))

    # --- Persist ---
    calib = MatchCalibration(
        video_path=str(video_path),
        layout=layout,
        pitch_length_m=length_m,
        pitch_width_m=width_m,
        periods=periods,
        teams=teams,
        cameras=cams,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Merge with any existing lens calibration (from calibrate_lens.py) so
    # we don't clobber K, D when the user re-runs the keypoint clicker.
    # Also record the per-camera "P" (undistort projection matrix) used
    # for the undistorted click view; project_to_pitch.py passes that as
    # P to cv2.undistortPoints so it lands in the same frame as H.
    new_json = calib.to_json()
    prior_lens = load_existing_lens(output_path)
    for cam_name, cam_entry in new_json["cameras"].items():
        lens = existing_lens.get(cam_name) or prior_lens.get(cam_name)
        if lens:
            # Preserve the lens block and add P_undistorted if we computed one.
            cam_entry["lens"] = dict(lens)
            if cam_name in cam_P:
                cam_entry["lens"]["P_undistorted"] = cam_P[cam_name]

    with output_path.open("w") as f:
        json.dump(new_json, f, indent=2)

    print(f"\nWrote {output_path}")
    print("Summary:")
    for cam in cams:
        clicked = sum(1 for k in cam.keypoints if k.image_xy is not None)
        print(f"  {cam.name:4s}  {clicked}/{len(cam.keypoints)} keypoints, homography OK")
    print(f"  periods: {len(periods)}")
    for i, p in enumerate(periods):
        print(f"    [{i + 1}] {p.start_s:.1f}s → {p.end_s:.1f}s   home attacks {p.home_attacks}")
    print(f"  home GK: {teams.get('home', {}).get('goalkeeper_color')}")
    print(f"  away GK: {teams.get('away', {}).get('goalkeeper_color')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
