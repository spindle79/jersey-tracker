#!/usr/bin/env python3
"""
preview_calib.py — overlay the projected pitch lines on both the raw and
undistorted frames so we can tell whether K, D, and the camera extrinsics
are actually landing on the real pitch.

For each camera half:
  * Draws the pitch perimeter + midline + penalty areas + center circle,
    forward-projected from world coords through (K, D, R, t).  These are
    the lines the calibration *thinks* the pitch is — if they don't sit on
    the painted lines in the video, something in K, D, or extrinsics is off.
  * Also shows the undistorted view with the same lines projected through
    just K (no D), which lets us see whether undistortion is over- or
    under-correcting.

Writes data/outputs/calib_overlay.jpg.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml


def build_pitch_lines(length_m: float, width_m: float,
                      samples_per_line: int = 80) -> list[np.ndarray]:
    """Return a list of polylines (N×3 arrays, Y=0 plane) for the pitch.

    Sampling with lots of points per line is what lets us draw *curved*
    projections if the geometry demands it — straight world lines project
    as straight pinhole lines, but with distortion on top they bend, and
    we need dense samples to render that bend visibly.
    """
    L, W = length_m / 2.0, width_m / 2.0
    lines: list[np.ndarray] = []

    def seg(p0: tuple[float, float, float], p1: tuple[float, float, float]) -> np.ndarray:
        t = np.linspace(0, 1, samples_per_line)[:, None]
        return np.array(p0) * (1 - t) + np.array(p1) * t  # (N, 3)

    # Perimeter
    lines.append(seg((-L, 0, -W), ( L, 0, -W)))  # near sideline
    lines.append(seg(( L, 0, -W), ( L, 0,  W)))  # goal line (right)
    lines.append(seg(( L, 0,  W), (-L, 0,  W)))  # far sideline
    lines.append(seg((-L, 0,  W), (-L, 0, -W)))  # goal line (left)

    # Midline
    lines.append(seg((0, 0, -W), (0, 0,  W)))

    # Penalty areas (16.5 × 40.32 from each goal)
    pw = 40.32 / 2.0
    pd = 16.5
    for sign in (-1, 1):
        gx = sign * L
        inner_x = gx - sign * pd
        lines.append(seg((gx, 0, -pw), (inner_x, 0, -pw)))
        lines.append(seg((inner_x, 0, -pw), (inner_x, 0,  pw)))
        lines.append(seg((inner_x, 0,  pw), (gx, 0,  pw)))
        # 6-yard box (5.5 × 18.32)
        bw = 18.32 / 2.0
        bd = 5.5
        inner_x6 = gx - sign * bd
        lines.append(seg((gx, 0, -bw), (inner_x6, 0, -bw)))
        lines.append(seg((inner_x6, 0, -bw), (inner_x6, 0,  bw)))
        lines.append(seg((inner_x6, 0,  bw), (gx, 0,  bw)))

    # Center circle (9.15 m radius)
    theta = np.linspace(0, 2 * np.pi, samples_per_line)
    circ = np.stack([9.15 * np.cos(theta),
                     np.zeros_like(theta),
                     9.15 * np.sin(theta)], axis=-1)
    lines.append(circ)

    return lines


def world_to_lens(lens2camera: np.ndarray,
                  camera2world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    world2camera = np.linalg.inv(camera2world)
    camera2lens = np.linalg.inv(lens2camera)
    W2L = camera2lens @ world2camera
    return W2L[:3, :3], W2L[:3, 3]


def _rational_distort(x_n: np.ndarray, y_n: np.ndarray,
                      D: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized OpenCV 14-coef rational distortion on normalized rays."""
    D = np.asarray(D, dtype=np.float64).ravel()
    k1 = D[0]; k2 = D[1]; p1 = D[2]; p2 = D[3]
    k3 = D[4] if D.size > 4 else 0.0
    k4 = D[5] if D.size > 5 else 0.0
    k5 = D[6] if D.size > 6 else 0.0
    k6 = D[7] if D.size > 7 else 0.0
    r2 = x_n * x_n + y_n * y_n
    r4 = r2 * r2
    r6 = r4 * r2
    num = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
    den = 1.0 + k4 * r2 + k5 * r4 + k6 * r6
    radial = num / den
    x_d = x_n * radial + 2.0 * p1 * x_n * y_n + p2 * (r2 + 2.0 * x_n * x_n)
    y_d = y_n * radial + p1 * (r2 + 2.0 * y_n * y_n) + 2.0 * p2 * x_n * y_n
    return x_d, y_d


def project_line(line_world: np.ndarray,
                 R: np.ndarray, t: np.ndarray,
                 K: np.ndarray, D: np.ndarray | None,
                 img_w: int, img_h: int,
                 yflip: bool = False) -> list[np.ndarray]:
    """Project one world polyline to pixels via (R, t, K[, D]).

    `yflip` applies Veo's right-lens Y-axis convention fix: negate
    X_lens[1] before dividing by Z.  We DON'T use cv2.projectPoints here
    because the combined rotation diag(1,-1,1)·R would be improper and
    cv2.Rodrigues rejects that.  Instead we apply K, D manually (rational
    model, 14 coefs; D=None → no distortion).

    Returns a list of contiguous in-front-of-lens pixel segments so we
    don't draw through points that wrap around behind the lens.
    """
    # Transform to lens frame
    X_lens = (R @ line_world.T).T + t  # (N, 3)
    if yflip:
        X_lens = X_lens.copy()
        X_lens[:, 1] = -X_lens[:, 1]
    in_front = X_lens[:, 2] > 1e-3

    # Normalized camera rays (guard against div-by-zero for masked points)
    z = np.where(in_front, X_lens[:, 2], 1.0)
    x_n = X_lens[:, 0] / z
    y_n = X_lens[:, 1] / z

    # Optional rational distortion
    if D is not None and np.any(D):
        x_d, y_d = _rational_distort(x_n, y_n, D)
    else:
        x_d, y_d = x_n, y_n

    u = K[0, 0] * x_d + K[0, 2]
    v = K[1, 1] * y_d + K[1, 2]
    pts = np.stack([u, v], axis=-1)

    segments: list[np.ndarray] = []
    cur: list[np.ndarray] = []
    for p, ok in zip(pts, in_front):
        if ok and np.all(np.isfinite(p)):
            cur.append(p)
        elif cur:
            segments.append(np.array(cur))
            cur = []
    if cur:
        segments.append(np.array(cur))
    return segments


def draw_polylines(img: np.ndarray, segments: list[np.ndarray],
                   color: tuple[int, int, int]) -> None:
    for seg in segments:
        if len(seg) < 2:
            continue
        pts = seg.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], isClosed=False, color=color,
                      thickness=2, lineType=cv2.LINE_AA)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("config.yaml"))
    ap.add_argument("--veo-json", type=Path,
                    default=Path("data/calibration/veo_raw.json"))
    ap.add_argument("--calibration", type=Path,
                    default=Path("data/calibration/match.json"))
    ap.add_argument("--video", type=Path, default=None)
    ap.add_argument("--frame-sec", type=float, default=5.0, dest="frame_sec")
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--output", type=Path,
                    default=Path("data/outputs/calib_overlay.jpg"))
    args = ap.parse_args()

    with args.config.open() as f:
        cfg = yaml.safe_load(f)
    root = args.config.resolve().parent
    resolve = lambda p: p if Path(p).is_absolute() else (root / p)

    calib_path = args.calibration if args.calibration.is_absolute() else (root / args.calibration)
    veo_path = args.veo_json if args.veo_json.is_absolute() else (root / args.veo_json)
    video_path = args.video or resolve(Path(cfg["source"]["video"]))
    out_path = args.output if args.output.is_absolute() else (root / args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load match.json for K/D/pitch dims.
    with open(calib_path) as f:
        calib = json.load(f)
    length_m = float(calib["pitch"]["length_m"])
    width_m = float(calib["pitch"]["width_m"])

    # Load veo_raw.json for the extrinsics (camera2world + lens2camera).
    # match.json stores them but not under a stable name right now.
    with open(veo_path) as f:
        vj = json.load(f)
    align = vj["alignment"]

    def parse_mat(s: str, rows: int, cols: int) -> np.ndarray:
        vals = [float(x) for x in s.split(",")]
        return np.array(vals).reshape(rows, cols)

    camera2world = parse_mat(align["camera2world"], 4, 4)
    lens_L2cam = parse_mat(align["lens_left2camera"], 4, 4)
    lens_R2cam = parse_mat(align["lens_right2camera"], 4, 4)

    # Grab frame, split halves.
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(args.frame_sec * fps)))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        print(f"could not read frame at t={args.frame_sec}s")
        return 1
    layout = cfg["source"]["layout"]
    if layout == "dual":
        h = frame.shape[0] // 2
        halves = {"top": frame[:h], "bot": frame[h:]}
        # TOP half = LEFT physical lens (goal posts visible at LEFT edge),
        # BOT half = RIGHT lens (goal posts at RIGHT edge).  Verify by
        # eye on a frame near a goal kick if you're unsure.
        lens2cams = {"top": lens_L2cam, "bot": lens_R2cam}
    else:
        halves = {"full": frame}
        lens2cams = {"full": lens_L2cam}

    lines_world = build_pitch_lines(length_m, width_m)

    panels: list[np.ndarray] = []
    for cam_name, img in halves.items():
        lens_data = calib["cameras"][cam_name]["lens"]
        K = np.array(lens_data["K"], dtype=np.float64)
        D = np.array(lens_data["D"], dtype=np.float64)
        R, t = world_to_lens(lens2cams[cam_name], camera2world)

        # Veo's right-lens rotation uses a Y axis opposite to OpenCV's —
        # the fix is to negate X_lens[1] before projecting.  See
        # scripts/parse_veo_calib.py::world_to_lens docstring.  The lens
        # block carries a `yflip_lens` bool for this; default to
        # bot=True, top=False if an older match.json lacks it.
        yflip = bool(lens_data.get("yflip_lens", cam_name == "bot"))

        H_img, W_img = img.shape[:2]
        raw_overlay = img.copy()
        for line in lines_world:
            segs = project_line(line, R, t, K, D, W_img, H_img, yflip=yflip)
            draw_polylines(raw_overlay, segs, (0, 255, 255))  # yellow
        flip_tag = "  [yflip]" if yflip else ""
        cv2.putText(raw_overlay,
                    f"{cam_name}: raw + pitch lines via K,D{flip_tag}",
                    (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2, cv2.LINE_AA)

        new_K, _ = cv2.getOptimalNewCameraMatrix(K, D, (W_img, H_img),
                                                  args.alpha, (W_img, H_img))
        und = cv2.undistort(img, K, D, None, new_K)
        # Project the same lines through just new_K (no D, which the
        # undistorted image no longer has).
        und_overlay = und.copy()
        for line in lines_world:
            segs = project_line(line, R, t, new_K, None, W_img, H_img,
                                yflip=yflip)
            draw_polylines(und_overlay, segs, (0, 255, 255))
        cv2.putText(und_overlay,
                    f"{cam_name}: undistorted + pitch lines via new_K{flip_tag}",
                    (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2, cv2.LINE_AA)

        # Stack side-by-side for this camera
        gap = np.full((H_img, 8, 3), 40, dtype=img.dtype)
        panels.append(np.hstack([raw_overlay, gap, und_overlay]))

    # Stack cameras vertically
    max_w = max(p.shape[1] for p in panels)

    def pad_w(x: np.ndarray) -> np.ndarray:
        if x.shape[1] == max_w:
            return x
        return np.hstack([x,
                          np.zeros((x.shape[0], max_w - x.shape[1], 3),
                                   dtype=x.dtype)])

    combined = np.vstack([pad_w(p) for p in panels])
    if combined.shape[1] > 3200:
        s = 3200 / combined.shape[1]
        combined = cv2.resize(combined, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out_path), combined, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"wrote {out_path}  ({combined.shape[1]}x{combined.shape[0]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
