#!/usr/bin/env python3
"""From one pinhole 110° frame, produce three views:
  - Left 2x zoom   (cropped left half, scaled up)
  - Middle 1x      (full frame, native)
  - Right 2x zoom  (cropped right half, scaled up)

Demonstrates what "pan and zoom within the output" would look like.
Same source frame, same projection — just cropping + scaling.
"""
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data/outputs/football/_pano_tmp/pano_pin_110.jpg"
OUT = ROOT / "data/outputs/football/pano_pinhole_zooms.jpg"


def label(img, text, color=(255, 255, 255)):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (img.shape[1], 72), (0, 0, 0), -1)
    cv2.putText(out, text, (24, 52), cv2.FONT_HERSHEY_SIMPLEX,
                 1.5, color, 3, cv2.LINE_AA)
    return out


def main():
    src = cv2.imread(str(SRC))
    H, W = src.shape[:2]
    print(f"source: {W}×{H}")

    # Middle 1x: full frame at native resolution
    middle = src.copy()

    # Crop region for 2x zoom: 1/2 width × 1/2 height, centered vertically
    crop_w = W // 2
    crop_h = H // 2
    cy = H // 2
    y0, y1 = cy - crop_h // 2, cy + crop_h // 2

    left_crop = src[y0:y1, 0:crop_w]
    right_crop = src[y0:y1, W - crop_w:W]

    # Scale each crop back up to original W×H (2x zoom)
    left_zoom = cv2.resize(left_crop, (W, H), interpolation=cv2.INTER_LANCZOS4)
    right_zoom = cv2.resize(right_crop, (W, H), interpolation=cv2.INTER_LANCZOS4)

    middle_lbl = label(middle,
                        "MIDDLE  1x  (full 110° pinhole — 2560×1440 native)")
    left_lbl = label(left_zoom,
                      "LEFT  2x  (left half of source cropped & scaled 2x)")
    right_lbl = label(right_zoom,
                       "RIGHT 2x  (right half of source cropped & scaled 2x)")

    # Stack vertically
    gap = np.full((12, W, 3), 30, dtype=np.uint8)
    combo = np.vstack([middle_lbl, gap, left_lbl, gap, right_lbl])
    if combo.shape[1] > 2560:
        s = 2560 / combo.shape[1]
        combo = cv2.resize(combo, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(OUT), combo, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"wrote {OUT}  ({combo.shape[1]}×{combo.shape[0]})")


if __name__ == "__main__":
    main()
