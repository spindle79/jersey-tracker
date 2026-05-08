#!/usr/bin/env python3
"""Visualize what the yellow mask looks like in the ROI so we can pick
the right HSV range for ONLY the center circle."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def main() -> int:
    img = cv2.imread("data/outputs/halftime_top_undist.jpg")
    H, W = img.shape[:2]

    # Try several HSV presets
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    presets = [
        ("tight_yellow", (20, 140, 170), (32, 255, 255)),
        ("med_yellow", (18, 110, 150), (34, 255, 255)),
        ("yellow_incl_shaded", (16, 80, 130), (36, 255, 255)),
        ("orange_yellow", (10, 90, 130), (25, 255, 255)),
    ]
    roi = (650, 300, 1200, 420)
    panels = []
    for name, lo, hi in presets:
        m = cv2.inRange(hsv, lo, hi)
        # restrict to ROI
        keep = np.zeros_like(m)
        x, y, w, h = roi
        keep[y:y + h, x:x + w] = m[y:y + h, x:x + w]
        vis = img.copy()
        # Dim everything outside mask
        dim = (vis.astype(np.float32) * 0.35).astype(np.uint8)
        vis = np.where(keep[..., None] > 0, vis, dim)
        # draw ROI
        cv2.rectangle(vis, (roi[0], roi[1]),
                      (roi[0] + roi[2], roi[1] + roi[3]),
                      (255, 255, 0), 2)
        # label
        cv2.rectangle(vis, (roi[0] + 6, roi[1] + 6),
                      (roi[0] + 380, roi[1] + 36),
                      (0, 0, 0), -1)
        cv2.putText(vis,
                    f"{name} H=[{lo[0]},{hi[0]}] "
                    f"S=[{lo[1]},{hi[1]}] V=[{lo[2]},{hi[2]}]  "
                    f"N={int((keep > 0).sum())}",
                    (roi[0] + 12, roi[1] + 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                    cv2.LINE_AA)
        # Crop to ROI for smaller preview
        crop = vis[roi[1]:roi[1] + roi[3], roi[0]:roi[0] + roi[2]]
        panels.append(crop)
    combined = np.vstack(panels)
    out = Path("data/outputs/center_circle_mask_debug.jpg")
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), combined, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
