#!/usr/bin/env python3
"""Take the 190°×50° pano, auto-crop black, and annotate where each
corner of the field falls in the frame (or where it WOULD fall if the
camera could see it)."""
from pathlib import Path
import json
import subprocess
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data/outputs/football/_pano_tmp/pan_190_50.jpg"
OUT = ROOT / "data/outputs/football/pano_max_extension.jpg"
FOV_X_DEG = 190.0
FOV_Y_DEG = 50.0
PITCH_DEG = -15.0


def main():
    img = cv2.imread(str(SRC))
    H, W = img.shape[:2]

    # Auto-crop black: trim rows/columns that are >80% dark
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    filled = gray > 10
    row_fill = filled.mean(axis=1)
    col_fill = filled.mean(axis=0)
    rows = np.where(row_fill > 0.80)[0]
    cols = np.where(col_fill > 0.80)[0]
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    cropped = img[y0:y1, x0:x1]
    ch, cw = cropped.shape[:2]
    print(f"cropped: {cw}×{ch}  aspect {cw/ch:.2f}:1")

    # Translate yaw/pitch → pixel coord in the cropped pano
    # Original pano: center col = W/2 corresponds to yaw=0; fov_x maps to W pixels
    # After crop: pixel x in cropped image = orig_x - x0
    # orig_x at yaw: W/2 + yaw / fov_x * W   (cylindrical: uniform px per deg)
    def yaw_pitch_to_px(yaw_deg, pitch_deg):
        px_per_deg_x = W / FOV_X_DEG
        px_per_deg_y = H / FOV_Y_DEG
        orig_x = W / 2.0 + yaw_deg * px_per_deg_x
        # pitch in pano: pitch_offset is the tilt of the panorama's horizon.
        # At the center row (v=H/2), elevation = pitch_offset (-15°).
        # Above center = smaller pitch (more toward horizon = less down).
        # v_row = H/2 - (pitch_target - pitch_offset)*px_per_deg_y
        orig_y = H / 2.0 - (pitch_deg - PITCH_DEG) * px_per_deg_y
        cx = orig_x - x0
        cy = orig_y - y0
        return int(round(cx)), int(round(cy))

    # Known angles (from _corner_angles.py):
    markers = [
        ("far-left corner",     -44.4,  -2.7, (50, 255, 50),  True),
        ("left goal center",    -62.8,  -3.5, (200, 200, 200), True),
        ("near-left corner",    -95.5,  -4.0, (50, 50, 255),  False),  # out of frame
        ("field center",         -3.3,  -7.0, (255, 255, 0),  True),
        ("right goal center",   +48.7,  -4.4, (200, 200, 200), True),
        ("far-right corner",    +30.5,  -3.5, (50, 255, 50),  True),
        ("near-right corner",   +78.4,  -4.9, (50, 255, 50),  True),
    ]

    annotated = cropped.copy()
    for name, yaw, pitch, color, visible in markers:
        x, y = yaw_pitch_to_px(yaw, pitch)
        if 0 <= x < cw and 0 <= y < ch and visible:
            cv2.circle(annotated, (x, y), 10, color, 2, cv2.LINE_AA)
            cv2.putText(annotated, name, (x + 14, y + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
        else:
            # Draw at the edge with "off-frame" marker
            x_clip = max(0, min(cw - 1, x))
            y_clip = max(0, min(ch - 1, y))
            cv2.drawMarker(annotated, (x_clip, y_clip), color,
                            cv2.MARKER_TRIANGLE_DOWN, 30, 3, cv2.LINE_AA)
            cv2.putText(annotated, f"{name} (off-frame at x={x})",
                        (max(8, x_clip - 250), y_clip - 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

    # Title bar
    bar = np.zeros((50, cw, 3), dtype=np.uint8)
    cv2.putText(bar,
                f"Max-extension pano  cylindrical 190°×50°  "
                f"{cw}×{ch}  aspect {cw/ch:.2f}:1  "
                "(fully filled, no black)",
                (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                (255, 255, 255), 2, cv2.LINE_AA)
    final = np.vstack([bar, annotated])

    cv2.imwrite(str(OUT), final, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"wrote {OUT}  ({final.shape[1]}×{final.shape[0]})")

    # Also save the clean (unannotated) cropped version for use as video source
    clean_path = OUT.parent / "pano_max_extension_clean.jpg"
    cv2.imwrite(str(clean_path), cropped, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"wrote clean: {clean_path}  ({cw}×{ch})")


if __name__ == "__main__":
    main()
