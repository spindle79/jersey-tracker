#!/usr/bin/env python3
"""Tile the two filled corner-pan views that avoid black regions."""
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TMP = ROOT / "data/outputs/football/_pano_tmp"
OUT = ROOT / "data/outputs/football/pano_corner_pan_filled.jpg"


def label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (img.shape[1], 72), (0, 0, 0), -1)
    cv2.putText(out, text, (24, 52), cv2.FONT_HERSHEY_SIMPLEX,
                 1.3, (255, 255, 255), 3, cv2.LINE_AA)
    return out


panels = [
    ("LEFT pan  (yaw=-60°, pitch=-6°, FOV 60°)  — edge at yaw=-90° (lens boundary)",
     "left_pan_filled.jpg"),
    ("RIGHT pan (yaw=+65°, pitch=-6°, FOV 60°)  — edge at yaw=+95° (lens boundary)",
     "right_pan_filled.jpg"),
]


imgs = [label(cv2.imread(str(TMP / name)), title) for title, name in panels]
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
