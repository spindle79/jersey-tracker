#!/usr/bin/env python3
"""Overlay the white-loose mask on the full undistorted top/bot images so
we can (a) confirm the mask is catching yardlines everywhere they're
visible, and (b) spot where to put the ROI."""

from pathlib import Path
import cv2
import numpy as np


DIR = Path("data/outputs/football")
OUT = Path("data/outputs/football/mask_overlay.jpg")


def mask_full(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (0, 0, 140), (180, 80, 255))


def overlay(img, m, col=(0, 0, 255)):
    out = img.copy()
    out[m > 0] = (np.array(col, dtype=np.float32) * 0.6
                  + out[m > 0].astype(np.float32) * 0.4).astype(np.uint8)
    return out


def add_grid(img, step=100, col=(60, 120, 180)):
    out = img.copy()
    H, W = out.shape[:2]
    for y in range(step, H, step):
        cv2.line(out, (0, y), (W - 1, y), col, 1, cv2.LINE_AA)
        cv2.putText(out, f"y={y}", (6, y - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    for x in range(step, W, step):
        cv2.line(out, (x, 0), (x, H - 1), col, 1, cv2.LINE_AA)
        cv2.putText(out, f"x={x}", (x + 4, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    return out


def main():
    top = cv2.imread(str(DIR / "fm2_t40min_top_und.jpg"))
    bot = cv2.imread(str(DIR / "fm2_t40min_bot_und.jpg"))
    for name, img in [("top", top), ("bot", bot)]:
        m = mask_full(img)
        ov = overlay(img, m)
        ov = add_grid(ov)
        cv2.rectangle(ov, (8, 8), (400, 36), (0, 0, 0), -1)
        cv2.putText(ov,
                    f"{name} mask overlay  N={int((m>0).sum())}",
                    (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 1, cv2.LINE_AA)
        path = DIR / f"mask_overlay_{name}.jpg"
        cv2.imwrite(str(path), ov, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"wrote {path}  mask N={int((m>0).sum())}")

    # Combined side-by-side thumbnails
    def thumb(img, w=1400):
        s = w / img.shape[1]
        return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    t_ov = thumb(overlay(top, mask_full(top)))
    b_ov = thumb(overlay(bot, mask_full(bot)))
    t_ov = add_grid(t_ov, step=50)
    b_ov = add_grid(b_ov, step=50)
    gap = np.full((8, t_ov.shape[1], 3), 30, dtype=np.uint8)
    out = np.vstack([t_ov, gap, b_ov])
    cv2.imwrite(str(OUT), out, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
