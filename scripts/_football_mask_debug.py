#!/usr/bin/env python3
"""Visualize what mask candidates capture of the yardlines in the t=40min
undistorted halves."""

from pathlib import Path
import cv2
import numpy as np


def mask_variant(img, variant_name):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    if variant_name == "white_strict":
        m = cv2.inRange(hsv, (0, 0, 175), (180, 55, 255))
    elif variant_name == "white_loose":
        m = cv2.inRange(hsv, (0, 0, 140), (180, 80, 255))
    elif variant_name == "lum_only":
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        y = ycrcb[:, :, 0]
        m = (y > 180).astype(np.uint8) * 255
    elif variant_name == "lum_topq":
        # Top quantile of luminance within the field region
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        y = ycrcb[:, :, 0]
        thresh = int(np.percentile(y, 90))
        m = (y > thresh).astype(np.uint8) * 255
    elif variant_name == "adaptive":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        m = cv2.adaptiveThreshold(gray, 255,
                                   cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 21, -5)
    else:
        raise ValueError(variant_name)
    return m


def main():
    top = cv2.imread("data/outputs/football/fm2_t40min_top_und.jpg")
    bot = cv2.imread("data/outputs/football/fm2_t40min_bot_und.jpg")

    out_dir = Path("data/outputs/football/mask_debug")
    out_dir.mkdir(parents=True, exist_ok=True)

    roi_top = (700, 350, 500, 350)
    roi_bot = (900, 500, 500, 450)

    for name, img, roi in [("top", top, roi_top), ("bot", bot, roi_bot)]:
        panels = []
        for variant in ["white_strict", "white_loose", "lum_only",
                         "lum_topq", "adaptive"]:
            m = mask_variant(img, variant)
            # restrict to ROI for the visualization
            x, y, w, h = roi
            crop = img[y:y + h, x:x + w].copy()
            m_crop = m[y:y + h, x:x + w]
            dim = (crop.astype(np.float32) * 0.35).astype(np.uint8)
            vis = np.where(m_crop[..., None] > 0, crop, dim)
            cv2.rectangle(vis, (6, 6), (6 + 16 * (len(variant) + 20), 30),
                          (0, 0, 0), -1)
            cv2.putText(vis,
                        f"{variant}  N={int((m_crop > 0).sum())}",
                        (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1, cv2.LINE_AA)
            panels.append(vis)
        combined = np.vstack(panels)
        path = out_dir / f"{name}_mask_variants.jpg"
        cv2.imwrite(str(path), combined, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
