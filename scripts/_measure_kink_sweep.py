#!/usr/bin/env python3
"""Sweep the measure_kink diagnostic across candidate seam y values in the
WHOLE-IMAGE undistorted bot half. Tells us which y has the biggest angle
break (if the user's visual flag at y=610 is correct, that band should
show a bigger Δangle than the 766 we found before)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from preview_undistort_split import variant_whole  # noqa: E402
from _measure_split_kink import measure_kink  # noqa: E402


def main() -> int:
    with open("data/calibration/match.json") as f:
        calib = json.load(f)
    cap = cv2.VideoCapture("data/clips/test_clip_120s.mp4")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(60.0 * fps))
    ok, frame = cap.read()
    cap.release()
    assert ok
    mid = frame.shape[0] // 2
    img = frame[mid:]
    K = np.array(calib["cameras"]["bot"]["lens"]["K"], dtype=np.float64)
    D = np.array(calib["cameras"]["bot"]["lens"]["D"], dtype=np.float64)

    und = variant_whole(img, K, D)
    print(f"whole-image undistort shape: {und.shape}")

    # Sweep seam y candidates
    ys = list(range(500, 901, 20))
    print(f"{'y_seam':>7} {'n_up':>5} {'n_lo':>5} "
          f"{'ang_up':>9} {'ang_lo':>9} {'Δangle':>10}")
    print("-" * 60)
    best_dy, best_dang = None, 0.0
    for y in ys:
        m = measure_kink(und, y_seam=float(y))
        if not m["ok"]:
            print(f"{y:7d}   fail")
            continue
        print(f"{y:7d} {m['n_up']:5d} {m['n_lo']:5d} "
              f"{m['ang_up']:+8.3f}° {m['ang_lo']:+8.3f}° "
              f"{m['delta_angle']:+9.3f}°")
        if abs(m['delta_angle']) > abs(best_dang):
            best_dang, best_dy = m['delta_angle'], y
    print("-" * 60)
    print(f"strongest kink: y={best_dy}, Δangle={best_dang:+.3f}°")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
