#!/usr/bin/env python3
"""Warp each lens's undistorted frame to a top-down pitch view and blend.

The undistorted per-lens image is still a PINHOLE projection from the
camera's viewpoint — perspective makes lines converge and circles appear
as ellipses. A top-down view warps each frame onto the ground plane
(Y=0 in Veo's world frame), so straight pitch lines are straight in
pixel coords and the center circle is a real circle. Both lenses land
on the same canvas so you can see whether the calibration actually
aligns them.

Input: two undistorted per-lens mp4s (or we can generate frames ourselves).
Output: a single blended top-down image.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VEO_JSON = ROOT / "data" / "calibration" / "veo_raw.json"


def parse_mat(s, r, c):
    return np.array([float(x) for x in s.split(",")]).reshape(r, c)


def load_calib():
    raw = json.loads(VEO_JSON.read_text())
    a = raw["alignment"]
    camera2world = parse_mat(a["camera2world"], 4, 4)
    out = {
        "field_length": float(a["field_length"]),
        "field_width": float(a["field_width"]),
        "camera2world": camera2world,
        "L": {
            "K": parse_mat(a["intrinsic_left"], 3, 3),
            "D": np.array([float(x) for x in a["distortion_left"].split(",")]),
            "lens2camera": parse_mat(a["lens_left2camera"], 4, 4),
        },
        "R": {
            "K": parse_mat(a["intrinsic_right"], 3, 3),
            "D": np.array([float(x) for x in a["distortion_right"].split(",")]),
            "lens2camera": parse_mat(a["lens_right2camera"], 4, 4),
        },
    }
    return out


def undist_new_K(K, D, w, h, alpha=0.0):
    """Exactly what undistort_video.py uses."""
    newK, _ = cv2.getOptimalNewCameraMatrix(K, D, (w, h), alpha, (w, h))
    return newK


def world_to_lens_3x4(lens2cam, c2w, yflip=False):
    """Return 3x4 [R|t] that sends [x_w, y_w, z_w, 1] → [X_l, Y_l, Z_l].
    If yflip, negate row 1 (Veo right-lens convention)."""
    w2l = np.linalg.inv(lens2cam) @ np.linalg.inv(c2w)
    M = w2l[:3, :]  # 3x4
    if yflip:
        M = M.copy()
        M[1, :] *= -1
    return M


def pitch_to_pixel_homography(newK, W2L_3x4) -> np.ndarray:
    """Homography: pitch (x_m, y_m, 1) → pixel (u, v, 1) in newK frame.

    Pitch points live on Y=0 plane: world point = [x_m, 0, y_m, 1].
    Lens-frame point = W2L_3x4 @ [x_m, 0, y_m, 1]^T
                    = col0 · x_m + col2 · y_m + col3
    So the 3x3 that maps [x_m, y_m, 1] → lens homog coord is
    [col0 | col2 | col3]. Multiply by newK for pixel coords.
    """
    M = np.column_stack([W2L_3x4[:, 0], W2L_3x4[:, 2], W2L_3x4[:, 3]])
    return newK @ M


def build_canvas_homography(field_length, field_width, px_per_m):
    """Homography mapping pitch meters (x, y) to canvas pixel (u, v)."""
    W_px = int(round(field_length * px_per_m))
    H_px = int(round(field_width * px_per_m))
    # Veo's world has origin at the center spot; X along length, Z (which
    # we use as y_m here) along width.
    # Canvas: x_m in [-L/2, +L/2], y_m in [-W/2, +W/2]  →  pixel in [0, W_px]×[0, H_px]
    S = np.array([
        [px_per_m, 0.0, field_length / 2.0 * px_per_m],
        [0.0, px_per_m, field_width / 2.0 * px_per_m],
        [0.0, 0.0, 1.0],
    ])
    return S, W_px, H_px


def warp_to_canvas(und_img, newK, W2L, S_canvas, W_canvas, H_canvas):
    """Warp undistorted image onto the pitch canvas (top-down view)."""
    H_pitch_to_pixel = pitch_to_pixel_homography(newK, W2L)
    # We want: canvas_pixel → undistorted_pixel (inverse map for warpPerspective).
    # canvas_pixel = S_canvas · pitch
    # undistort_pixel = H_pitch_to_pixel · pitch
    # => undistort_pixel = H_pitch_to_pixel · inv(S_canvas) · canvas_pixel
    # cv2.warpPerspective applies: DST(x, y) = SRC(M·[x,y,1]). So M should send
    # canvas_pixel → undistort_pixel:
    M = H_pitch_to_pixel @ np.linalg.inv(S_canvas)
    # BUT cv2.warpPerspective actually wants the FORWARD map src→dst. So we
    # invert again to get the matrix it expects.
    # Reference: cv2.warpPerspective(src, M, dsize) computes
    #   dst(x,y) = src(M⁻¹·[x,y,1]) — no actually it computes dst = M·src.
    # Sigh. Easiest: we want dst[canvas] = src[und], so the mapping from
    # dst back to src (the one warpPerspective applies when WARP_INVERSE_MAP
    # is set) is: und_pix = H_pitch_to_pixel · inv(S_canvas) · canvas_pix.
    # So pass that matrix and set WARP_INVERSE_MAP.
    return cv2.warpPerspective(
        und_img, M, (W_canvas, H_canvas),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
    )


def grab_first_frame(video_path: Path, at_sec: float = 5.0) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(at_sec * fps))
    ok, f = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"could not read frame from {video_path}")
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--left",  type=Path,
                    default=ROOT / "data/outputs/football/undist_preview/left_4min_und.mp4")
    ap.add_argument("--right", type=Path,
                    default=ROOT / "data/outputs/football/undist_preview/right_4min_und.mp4")
    ap.add_argument("--output", type=Path,
                    default=ROOT / "data/outputs/football/pitch_view_demo.jpg")
    ap.add_argument("--at-sec", type=float, default=5.0)
    ap.add_argument("--px-per-m", type=float, default=16.0)
    ap.add_argument("--alpha", type=float, default=0.0,
                    help="must match what undistort_video.py used (default 0)")
    args = ap.parse_args()

    cal = load_calib()

    # Read one frame from each
    frame_L = grab_first_frame(args.left,  args.at_sec)
    frame_R = grab_first_frame(args.right, args.at_sec)
    H_img, W_img = frame_L.shape[:2]
    print(f"undistorted frame size: {W_img}×{H_img}")

    # newK is what cv2.undistort used internally. Reproduce.
    newK_L = undist_new_K(cal["L"]["K"], cal["L"]["D"], W_img, H_img, args.alpha)
    newK_R = undist_new_K(cal["R"]["K"], cal["R"]["D"], W_img, H_img, args.alpha)

    # world_to_lens matrices. Right lens gets yflip=True (Veo convention).
    W2L_L = world_to_lens_3x4(cal["L"]["lens2camera"], cal["camera2world"], yflip=False)
    W2L_R = world_to_lens_3x4(cal["R"]["lens2camera"], cal["camera2world"], yflip=True)

    # Canvas that holds the whole pitch.
    S, W_canvas, H_canvas = build_canvas_homography(
        cal["field_length"], cal["field_width"], args.px_per_m)
    print(f"canvas: {W_canvas}×{H_canvas} px  ({args.px_per_m} px/m)")

    # Warp both to canvas
    canvas_L = warp_to_canvas(frame_L, newK_L, W2L_L, S, W_canvas, H_canvas)
    canvas_R = warp_to_canvas(frame_R, newK_R, W2L_R, S, W_canvas, H_canvas)

    # Masks for each (where did the warp actually produce valid pixels)
    mask_L = (canvas_L.sum(axis=-1) > 0).astype(np.uint8)
    mask_R = (canvas_R.sum(axis=-1) > 0).astype(np.uint8)

    # Blend: in overlap, average. Solo pixels: whoever has content.
    overlap = (mask_L & mask_R).astype(bool)
    only_L = (mask_L & ~mask_R).astype(bool)
    only_R = (mask_R & ~mask_L).astype(bool)
    blended = np.zeros_like(canvas_L, dtype=np.uint8)
    blended[only_L] = canvas_L[only_L]
    blended[only_R] = canvas_R[only_R]
    blended[overlap] = (
        canvas_L[overlap].astype(np.uint16) + canvas_R[overlap].astype(np.uint16)
    ) // 2

    # Draw pitch reference lines for comparison
    def draw_ref(img):
        L = cal["field_length"] / 2.0
        W = cal["field_width"] / 2.0
        s = args.px_per_m
        cx = L * s
        cy = W * s

        def m2px(xm, ym):
            return (int(round((xm + L) * s)), int(round((ym + W) * s)))

        # perimeter
        cv2.rectangle(img, m2px(-L, -W), m2px(L, W), (0, 255, 255), 2, cv2.LINE_AA)
        # midline
        cv2.line(img, m2px(0, -W), m2px(0, W), (0, 255, 255), 2, cv2.LINE_AA)
        # center circle, 9.15m radius
        cv2.circle(img, (int(cx), int(cy)), int(9.15 * s),
                   (0, 255, 255), 2, cv2.LINE_AA)

    blended_labeled = blended.copy()
    canvas_L_labeled = canvas_L.copy()
    canvas_R_labeled = canvas_R.copy()
    for im in (blended_labeled, canvas_L_labeled, canvas_R_labeled):
        draw_ref(im)

    def tag(img, text):
        cv2.rectangle(img, (10, 10), (600, 60), (0, 0, 0), -1)
        cv2.putText(img, text, (20, 48), cv2.FONT_HERSHEY_SIMPLEX,
                     1.2, (255, 255, 255), 2, cv2.LINE_AA)

    tag(canvas_L_labeled, "LEFT lens only")
    tag(canvas_R_labeled, "RIGHT lens only")
    tag(blended_labeled, "BLENDED (both)")

    gap = np.full((canvas_L_labeled.shape[0], 10, 3), 30, dtype=np.uint8)
    combo = np.hstack([canvas_L_labeled, gap, canvas_R_labeled,
                        gap, blended_labeled])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), combo, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"wrote {args.output}  ({combo.shape[1]}×{combo.shape[0]})")


if __name__ == "__main__":
    main()
