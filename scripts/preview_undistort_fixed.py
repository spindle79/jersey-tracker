#!/usr/bin/env python3
"""
preview_undistort_fixed.py — undistort using veo_raw.json with proper
anisotropic K rescaling for the actual video resolution.

`match.json` has fx=fy, which assumes the video was uniformly scaled from
the Veo-native calibration resolution (~3906x2147 per lens). The current
2048x2048 stacked video is 2048x1024 per lens (2.0 aspect vs. 1.82), so
the y axis was squeezed ~10% more than the x axis. This script rescales
fx, fy, cx, cy by separate x/y factors so the distortion model is applied
at the right per-axis angular scale.

Usage:
    python scripts/preview_undistort_fixed.py --frame-sec 60 --alpha 0.3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def parse_flat(s: str, rows: int, cols: int) -> np.ndarray:
    vals = [float(x) for x in s.split(",")]
    assert len(vals) == rows * cols, f"expected {rows*cols} got {len(vals)}"
    return np.array(vals, dtype=np.float64).reshape(rows, cols)


def rescale_K(K_orig: np.ndarray, W_orig: int, H_orig: int,
              W_new: int, H_new: int) -> np.ndarray:
    sx = W_new / W_orig
    sy = H_new / H_orig
    K_new = K_orig.copy()
    K_new[0, 0] *= sx   # fx
    K_new[1, 1] *= sy   # fy
    K_new[0, 2] *= sx   # cx
    K_new[1, 2] *= sy   # cy
    return K_new


def grab_frame(video_path: Path, at_sec: float) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(at_sec * fps)))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"could not read frame @ {at_sec}s")
    return frame


def stack_sbs(raw: np.ndarray, und: np.ndarray, label: str) -> np.ndarray:
    h = max(raw.shape[0], und.shape[0])
    def pad(img):
        if img.shape[0] == h:
            return img
        out = np.zeros((h, img.shape[1], 3), dtype=img.dtype)
        out[:img.shape[0]] = img
        return out
    raw_p, und_p = pad(raw), pad(und)
    gap = np.full((h, 8, 3), 40, dtype=raw.dtype)
    combined = np.hstack([raw_p, gap, und_p])
    for text, x in [(f"{label}: raw", 10), (f"{label}: undistorted (fixed K)", raw.shape[1] + 18)]:
        cv2.rectangle(combined, (x - 4, 8), (x + 340, 40), (0, 0, 0), -1)
        cv2.putText(combined, text, (x, 32), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return combined


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--veo-raw", type=Path,
                    default=Path("data/calibration/veo_raw.json"))
    ap.add_argument("--video", type=Path,
                    default=Path("data/clips/test_clip_120s.mp4"))
    ap.add_argument("--frame-sec", type=float, default=60.0, dest="frame_sec")
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--output", type=Path,
                    default=Path("data/outputs/undistort_fixed_a03.jpg"))
    args = ap.parse_args()

    with args.veo_raw.open() as f:
        raw = json.load(f)
    A = raw["alignment"]

    # Per-lens: K (inferred orig image size from 2*cx, 2*cy), D (14 coeffs)
    cams = {
        "top": {  # left lens = top half
            "K_orig": parse_flat(A["intrinsic_left"], 3, 3),
            "D":      parse_flat(A["distortion_left"], 1, 14).ravel(),
        },
        "bot": {  # right lens = bottom half
            "K_orig": parse_flat(A["intrinsic_right"], 3, 3),
            "D":      parse_flat(A["distortion_right"], 1, 14).ravel(),
        },
    }

    frame = grab_frame(args.video, args.frame_sec)
    H_full, W_full = frame.shape[:2]
    mid = H_full // 2
    halves = {"top": frame[:mid], "bot": frame[mid:]}
    print(f"frame: {W_full}x{H_full}, per-half: {W_full}x{mid}")

    panels = []
    for cam, img in halves.items():
        K_orig = cams[cam]["K_orig"]
        D = cams[cam]["D"]
        W_orig = int(round(K_orig[0, 2] * 2))  # 2 * cx
        H_orig = int(round(K_orig[1, 2] * 2))  # 2 * cy
        H_new, W_new = img.shape[:2]
        K_new = rescale_K(K_orig, W_orig, H_orig, W_new, H_new)
        print(f"[{cam}] orig {W_orig}x{H_orig} -> new {W_new}x{H_new}")
        print(f"  K_orig: fx={K_orig[0,0]:.1f} fy={K_orig[1,1]:.1f} "
              f"cx={K_orig[0,2]:.1f} cy={K_orig[1,2]:.1f}")
        print(f"  K_new:  fx={K_new[0,0]:.1f} fy={K_new[1,1]:.1f} "
              f"cx={K_new[0,2]:.1f} cy={K_new[1,2]:.1f}")
        new_K, _ = cv2.getOptimalNewCameraMatrix(K_new, D, (W_new, H_new),
                                                 args.alpha, (W_new, H_new))
        und = cv2.undistort(img, K_new, D, None, new_K)
        panels.append(stack_sbs(img, und, cam))

    combined = np.vstack(panels)
    # Shrink if enormous
    if combined.shape[1] > 3200:
        s = 3200 / combined.shape[1]
        combined = cv2.resize(combined, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), combined, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"wrote {args.output}  ({combined.shape[1]}x{combined.shape[0]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
