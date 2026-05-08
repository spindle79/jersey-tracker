#!/usr/bin/env python3
"""
preview_undistort_manual.py — undistort by building remap tables from the
FORWARD rational model, bypassing cv2.undistort's iterative inverse solver.

Why: cv2.projectPoints(K, D) matches our manual _rational_distort exactly,
but cv2.undistortPoints only removes ~58% of the induced curvature in a
round-trip test. The iterative inverse solver doesn't fully converge for
Veo's coefficients (k1=0.80, k4=1.155 are unusual). Instead, we construct
map_x, map_y by forward-projecting every output pixel — no inversion
needed.

Algorithm
---------
For each pixel (u, v) in the DESIRED undistorted output frame:
    1. Convert (u, v) to normalized coords via new_K (the output-frame K')
    2. Apply forward rational distortion: (xn, yn) -> (xd, yd)
    3. Convert (xd, yd) back to source-pixel coords via K
    4. Sample source at (u_src, v_src) with cv2.remap

new_K is chosen so that the output frame keeps the same FOV as the input
(no cropping). We set new_K = K for simplicity — the undistorted frame is
the same size as input, aimed at the same point.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from parse_veo_calib import _rational_distort  # noqa: E402


def build_remap(K: np.ndarray, D: np.ndarray, new_K: np.ndarray,
                W: int, H: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (map_x, map_y) such that cv2.remap(src, map_x, map_y) undistorts.

    Fully vectorized implementation of the rational model; equivalent to the
    loop version in _rational_distort but ~1000x faster.
    """
    # Output-frame pixel grid -> normalized coords via new_K
    u = np.arange(W, dtype=np.float64)
    v = np.arange(H, dtype=np.float64)
    uu, vv = np.meshgrid(u, v)  # shape (H, W)
    xn = (uu - new_K[0, 2]) / new_K[0, 0]
    yn = (vv - new_K[1, 2]) / new_K[1, 1]

    # Forward rational distortion
    D = np.asarray(D, dtype=np.float64).ravel()
    k1, k2, p1, p2 = D[0], D[1], D[2], D[3]
    k3 = D[4] if D.size > 4 else 0.0
    k4 = D[5] if D.size > 5 else 0.0
    k5 = D[6] if D.size > 6 else 0.0
    k6 = D[7] if D.size > 7 else 0.0

    r2 = xn * xn + yn * yn
    r4 = r2 * r2
    r6 = r4 * r2
    num = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
    den = 1.0 + k4 * r2 + k5 * r4 + k6 * r6
    radial = num / den
    xd = xn * radial + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
    yd = yn * radial + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn

    # Distorted normalized -> source pixel via K
    map_x = (K[0, 0] * xd + K[0, 2]).astype(np.float32)
    map_y = (K[1, 1] * yd + K[1, 2]).astype(np.float32)
    return map_x, map_y


def undistort_via_forward(img: np.ndarray, K: np.ndarray, D: np.ndarray,
                          alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Undistort using a forward-model remap. alpha controls FOV (0 = tight crop,
    1 = show everything including over-extrapolated borders)."""
    H, W = img.shape[:2]
    # Use cv2's own optimal new K for FOV sizing — purely a viewing choice
    new_K, _ = cv2.getOptimalNewCameraMatrix(K, D, (W, H), alpha, (W, H))
    map_x, map_y = build_remap(K, D, new_K, W, H)
    und = cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    return und, new_K


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=Path("config.yaml"))
    ap.add_argument("--calibration", type=Path,
                    default=Path("data/calibration/match.json"))
    ap.add_argument("--video", type=Path,
                    default=Path("data/clips/test_clip_120s.mp4"))
    ap.add_argument("--frame-sec", type=float, default=60.0)
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--output", type=Path,
                    default=Path("data/outputs/undistort_manual_a03.jpg"))
    args = ap.parse_args()

    with args.calibration.open() as f:
        calib = json.load(f)

    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(args.frame_sec * fps))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("could not read frame")

    H_full, W_full = frame.shape[:2]
    mid = H_full // 2
    halves = {"top": frame[:mid], "bot": frame[mid:]}

    panels = []
    for name, img in halves.items():
        K = np.array(calib["cameras"][name]["lens"]["K"], dtype=np.float64)
        D = np.array(calib["cameras"][name]["lens"]["D"], dtype=np.float64)
        und, _ = undistort_via_forward(img, K, D, args.alpha)
        print(f"[{name}] fx={K[0,0]:.1f} cx={K[0,2]:.1f} cy={K[1,2]:.1f}")

        # Side-by-side with labels
        gap = np.full((img.shape[0], 8, 3), 40, dtype=img.dtype)
        combo = np.hstack([img, gap, und])
        for text, x in [(f"{name}: raw", 10),
                        (f"{name}: undistorted (forward-remap)",
                         img.shape[1] + 18)]:
            cv2.rectangle(combo, (x - 4, 8), (x + 420, 40), (0, 0, 0), -1)
            cv2.putText(combo, text, (x, 32), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 255), 2, cv2.LINE_AA)
        panels.append(combo)

    combined = np.vstack(panels)
    if combined.shape[1] > 3200:
        s = 3200 / combined.shape[1]
        combined = cv2.resize(combined, None, fx=s, fy=s,
                              interpolation=cv2.INTER_AREA)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), combined, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"wrote {args.output}  ({combined.shape[1]}x{combined.shape[0]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
