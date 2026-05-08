#!/usr/bin/env python3
"""Final L/R symmetric pan pair at yaw ±76°, pitch -10°, FOV 40°."""
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TMP = ROOT / "data/outputs/football/_pano_tmp"
OUT = ROOT / "data/outputs/football/pano_final_pair.jpg"


def check_black(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return (gray < 10).mean() * 100


def label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (img.shape[1], 72), (0, 0, 0), -1)
    cv2.putText(out, text, (24, 52), cv2.FONT_HERSHEY_SIMPLEX,
                 1.4, (255, 255, 255), 3, cv2.LINE_AA)
    return out


panels = [
    ("LEFT PAN  yaw=-76°, pitch=-10°, FOV=40°",  "final_left.jpg"),
    ("RIGHT PAN yaw=+76°, pitch=-10°, FOV=40°",  "final_right.jpg"),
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
combo = np.vstack([imgs[0], gap, imgs[1]])
if combo.shape[1] > 2560:
    s = 2560 / combo.shape[1]
    combo = cv2.resize(combo, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
cv2.imwrite(str(OUT), combo, [cv2.IMWRITE_JPEG_QUALITY, 90])
print(f"wrote {OUT}  ({combo.shape[1]}×{combo.shape[0]})")
