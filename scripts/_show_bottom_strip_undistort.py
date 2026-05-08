#!/usr/bin/env python3
"""Show what the bottom strip (below the raw kink seam) looks like when
undistorted alone, and what the full frame looks like when the strip is
re-inserted.

For each lens (top, bot):
  row 1: raw lower strip  |  undistorted lower strip (its own mini-camera)
  row 2: raw full half    |  reassembled: upper-undistorted + lower-undistorted

"Its own mini-camera" = K with cy shifted to the strip's vertical center,
fx/fy/cx/D unchanged — the same choice as variant B in the earlier test.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from preview_undistort_manual import build_remap  # noqa: E402
from preview_undistort_split import (  # noqa: E402
    map_undist_seam_to_raw,
    undistort_with_custom_K,
)


import argparse  # noqa: E402

Y_SEAM_UNDIST = 610.0  # user-reported; was 766 from earlier diagnostic
OUT = Path("data/outputs/bottom_strip_undistort_y610.jpg")


def label(img: np.ndarray, txt: str) -> np.ndarray:
    out = img.copy()
    pad_w = min(out.shape[1] - 8, 18 + 12 * len(txt))
    cv2.rectangle(out, (6, 6), (6 + pad_w, 36), (0, 0, 0), -1)
    cv2.putText(out, txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def pad_to(img: np.ndarray, w: int, h: int) -> np.ndarray:
    out = np.zeros((h, w, 3), dtype=img.dtype)
    out[:img.shape[0], :img.shape[1]] = img
    return out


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
    halves = {"top": frame[:mid], "bot": frame[mid:]}

    big_rows = []
    for name, img in halves.items():
        K = np.array(calib["cameras"][name]["lens"]["K"], dtype=np.float64)
        D = np.array(calib["cameras"][name]["lens"]["D"], dtype=np.float64)
        H, W = img.shape[:2]

        # 1. Find raw seam y
        y_seam_raw, _ = map_undist_seam_to_raw(K, D, W, Y_SEAM_UNDIST)
        y_cut = int(round(y_seam_raw))
        y_cut = max(1, min(H - 1, y_cut))
        print(f"[{name}] undist y={Y_SEAM_UNDIST} -> raw y={y_seam_raw:.1f} "
              f"(cut at {y_cut})")

        # 2. Crop raw strips
        upper_raw = img[:y_cut]
        lower_raw = img[y_cut:]
        H_up, H_lo = upper_raw.shape[0], lower_raw.shape[0]

        # 3. Undistort the LOWER strip alone, treating it as its own camera
        K_lo = K.copy()
        K_lo[1, 2] = H_lo / 2.0   # cy = strip center
        und_lower = undistort_with_custom_K(lower_raw, K_lo, D, K_lo, W, H_lo)

        # Also undistort upper strip the same way (for reassembly)
        K_up = K.copy()
        K_up[1, 2] = H_up / 2.0
        und_upper = undistort_with_custom_K(upper_raw, K_up, D, K_up, W, H_up)

        # 4. Reassembled full frame = upper_und stacked on top of lower_und
        reassembled = np.vstack([und_upper, und_lower])

        # 5. Also produce whole-image undistort for reference
        und_whole = undistort_with_custom_K(img, K, D, K, W, H)

        # --- Compose panels ---
        # Row A: raw lower strip | undistorted lower strip   (pad to full H for display)
        raw_lo_padded = pad_to(lower_raw.copy(), W, H)
        und_lo_padded = pad_to(und_lower.copy(), W, H)
        # Draw a red line across the cut in the raw full-half image for context
        raw_marked = img.copy()
        cv2.line(raw_marked, (0, y_cut), (W - 1, y_cut),
                 (0, 0, 255), 1, cv2.LINE_AA)

        row_A = np.hstack([
            label(raw_marked, f"{name}: raw (cut@y={y_cut})"),
            np.full((H, 6, 3), 40, np.uint8),
            label(raw_lo_padded, f"{name}: raw LOWER strip only"),
            np.full((H, 6, 3), 40, np.uint8),
            label(und_lo_padded,
                  f"{name}: undistorted LOWER strip alone (cy=strip mid)"),
        ])

        # Row B: whole-image undistort | reassembled
        row_B = np.hstack([
            label(und_whole, f"{name}: whole-image undistort (baseline)"),
            np.full((H, 6, 3), 40, np.uint8),
            label(reassembled,
                  f"{name}: reassembled (upper+lower undistorted separately)"),
            np.full((H, 6, 3), 40, np.uint8),
            # Show undistorted seam line position overlaid on reassembled
            label(
                cv2.line(reassembled.copy(),
                         (0, H_up), (W - 1, H_up),
                         (0, 255, 255), 1, cv2.LINE_AA),
                f"{name}: reassembled (seam at y={H_up})"
            ),
        ])

        big_rows.append(row_A)
        big_rows.append(np.full((8, row_A.shape[1], 3), 40, np.uint8))
        big_rows.append(row_B)
        big_rows.append(np.full((16, row_A.shape[1], 3), 40, np.uint8))

    big_rows = big_rows[:-1]  # drop trailing separator
    combined = np.vstack(big_rows)

    if combined.shape[1] > 3600:
        s = 3600 / combined.shape[1]
        combined = cv2.resize(combined, None, fx=s, fy=s,
                              interpolation=cv2.INTER_AREA)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT), combined, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"wrote {OUT}  ({combined.shape[1]}x{combined.shape[0]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
