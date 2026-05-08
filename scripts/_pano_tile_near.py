#!/usr/bin/env python3
"""Tile: near-left area (edge) vs near-right corner (visible). Shows
what the camera can/can't see of the same-sideline corners."""
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TMP = ROOT / "data/outputs/football/_pano_tmp"
OUT = ROOT / "data/outputs/football/pano_near_corners.jpg"


def label(img, text, color=(255, 255, 255)):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (img.shape[1], 72), (0, 0, 0), -1)
    cv2.putText(out, text, (24, 52), cv2.FONT_HERSHEY_SIMPLEX,
                 1.2, color, 3, cv2.LINE_AA)
    return out


panels = [
    ("NEAR-LEFT area (yaw=-88°)  —  the actual corner at -95.5° is BEHIND the camera",
     "near_left_area.jpg", (100, 160, 255)),
    ("NEAR-RIGHT corner (yaw=+78°)  —  this one IS visible",
     "near_right_corner.jpg", (100, 255, 160)),
]

imgs = [label(cv2.imread(str(TMP / name)), title, color)
        for title, name, color in panels]
W = max(im.shape[1] for im in imgs)
def pad(im):
    if im.shape[1] == W:
        return im
    return np.hstack([im, np.full((im.shape[0], W - im.shape[1], 3),
                                   30, dtype=np.uint8)])
imgs = [pad(i) for i in imgs]
gap = np.full((12, W, 3), 30, dtype=np.uint8)
combo = np.vstack([imgs[0], gap, imgs[1]])
if combo.shape[1] > 2560:
    s = 2560 / combo.shape[1]
    combo = cv2.resize(combo, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
cv2.imwrite(str(OUT), combo, [cv2.IMWRITE_JPEG_QUALITY, 90])
print(f"wrote {OUT}  ({combo.shape[1]}×{combo.shape[0]})")
