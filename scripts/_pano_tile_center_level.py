#!/usr/bin/env python3
"""Center pan at pitch 0 and +5°."""
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TMP = ROOT / "data/outputs/football/_pano_tmp"
OUT = ROOT / "data/outputs/football/pano_center_level.jpg"


def check_black(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return (gray < 10).mean() * 100


def label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (img.shape[1], 72), (0, 0, 0), -1)
    cv2.putText(out, text, (24, 52), cv2.FONT_HERSHEY_SIMPLEX,
                 1.3, (255, 255, 255), 3, cv2.LINE_AA)
    return out


panels = [
    ("yaw=-5 pitch=0 FOV=110",  "center_level_y-5_p0_f110.jpg"),
    ("yaw=-5 pitch=+5 FOV=110", "center_level_y-5_p5_f110.jpg"),
    ("yaw=-5 pitch=0 FOV=90",   "center_level_y-5_p0_f90.jpg"),
    ("yaw=-5 pitch=+5 FOV=90",  "center_level_y-5_p5_f90.jpg"),
]

imgs = []
for title, name in panels:
    img = cv2.imread(str(TMP / name))
    pct = check_black(img)
    imgs.append(label(img, f"{title}  —  {pct:.1f}% black"))

W = max(im.shape[1] for im in imgs)
def pad(im):
    if im.shape[1] == W:
        return im
    return np.hstack([im, np.full((im.shape[0], W - im.shape[1], 3),
                                   30, dtype=np.uint8)])
imgs = [pad(i) for i in imgs]
gap = np.full((12, W, 3), 30, dtype=np.uint8)
combo = imgs[0]
for im in imgs[1:]:
    combo = np.vstack([combo, gap, im])
if combo.shape[1] > 2400:
    s = 2400 / combo.shape[1]
    combo = cv2.resize(combo, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
cv2.imwrite(str(OUT), combo, [cv2.IMWRITE_JPEG_QUALITY, 88])
print(f"wrote {OUT}  ({combo.shape[1]}×{combo.shape[0]})")
