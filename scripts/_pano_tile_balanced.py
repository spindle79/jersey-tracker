#!/usr/bin/env python3
"""Right pan with less yaw + wider FOV (balanced for off-center camera)."""
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TMP = ROOT / "data/outputs/football/_pano_tmp"
OUT = ROOT / "data/outputs/football/pano_right_balanced.jpg"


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
    ("yaw=+65° FOV=50°",  "right_balanced_y65_f50.jpg"),
    ("yaw=+60° FOV=55°",  "right_balanced_y60_f55.jpg"),
    ("yaw=+55° FOV=60°",  "right_balanced_y55_f60.jpg"),
    ("yaw=+65° FOV=55°",  "right_balanced_y65_f55.jpg"),
    ("yaw=+60° FOV=50°",  "right_balanced_y60_f50.jpg"),
]

imgs = []
for title, name in panels:
    img = cv2.imread(str(TMP / name))
    pct = check_black(img)
    imgs.append(label(img, f"{title}  pitch=-5°  —  {pct:.1f}% black"))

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
