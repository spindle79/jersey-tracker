#!/usr/bin/env python3
"""Crop the ROI where the user identified a circle, and save at full res so
we can see exactly what they mean by 'mid point circle'."""

from pathlib import Path

import cv2
import numpy as np


def main() -> int:
    top = cv2.imread("data/outputs/halftime_top_undist.jpg")
    bot = cv2.imread("data/outputs/halftime_bot_undist.jpg")

    out = Path("data/outputs")
    # Full halftime views with y-grid so we can align with the claimed seam
    for name, img in [("top", top), ("bot", bot)]:
        vis = img.copy()
        H, W = vis.shape[:2]
        for y in range(0, H + 1, 100):
            cv2.line(vis, (0, y), (W - 1, y), (80, 80, 80), 1)
            cv2.putText(vis, f"y={y}", (10, y - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 200, 255), 1,
                        cv2.LINE_AA)
        for y_mark, lbl, col in [(610, "y=610 (bot seam candidate)", (0, 220, 220)),
                                   (766, "y=766 (bot alt seam)", (0, 220, 220)),
                                   (512, "y=512 (half boundary)", (200, 100, 100))]:
            cv2.line(vis, (0, y_mark), (W - 1, y_mark), col, 2, cv2.LINE_AA)
            cv2.putText(vis, lbl, (W - 350, y_mark - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
        path = out / f"halftime_{name}_undist_gridded.jpg"
        cv2.imwrite(str(path), vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"wrote {path}")

    # Also save a mid-right crop at full res so we can clearly see circles
    for name, img in [("top", top), ("bot", bot)]:
        H, W = img.shape[:2]
        # right-center region where the "yellow center circle" might be
        x0, x1 = int(W * 0.5), W
        y0, y1 = 0, H
        crop = img[y0:y1, x0:x1].copy()
        # add y grid
        for y in range(0, crop.shape[0] + 1, 50):
            cv2.line(crop, (0, y), (crop.shape[1] - 1, y), (80, 80, 80), 1)
            cv2.putText(crop, f"y={y + y0}", (8, y - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 200, 255), 1,
                        cv2.LINE_AA)
        path = out / f"halftime_{name}_undist_right_gridded.jpg"
        cv2.imwrite(str(path), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
