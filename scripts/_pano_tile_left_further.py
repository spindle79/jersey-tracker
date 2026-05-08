#!/usr/bin/env python3
"""Compare left-pan views pushed to increasing yaw offsets."""
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TMP = ROOT / "data/outputs/football/_pano_tmp"
OUT = ROOT / "data/outputs/football/pano_left_further.jpg"


def check_black(img):
    """Return % of frame that's black (very dark)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return (gray < 10).mean() * 100


def label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (img.shape[1], 72), (0, 0, 0), -1)
    cv2.putText(out, text, (24, 52), cv2.FONT_HERSHEY_SIMPLEX,
                 1.2, (255, 255, 255), 2, cv2.LINE_AA)
    return out


panels = [
    ("yaw=-60°, FOV=60°  (previous view — edge at -90°)",
     "left_pan_filled.jpg"),
    ("yaw=-65°, FOV=60°  (pushed 5° further — edge at -95°)",
     "left_y-65_f60.jpg"),
    ("yaw=-65°, FOV=70°  (wider but same left reach)",
     "left_y-65_f70.jpg"),
    ("yaw=-70°, FOV=60°  (pushed 10° further — edge at -100°)",
     "left_y-70_f60.jpg"),
    ("yaw=-70°, FOV=50°  (tighter FOV, aim further — edge at -95°)",
     "left_y-70_f50.jpg"),
    ("yaw=-75°, FOV=40°  (tight zoom toward corner — edge at -95°)",
     "left_y-75_f40.jpg"),
]

imgs = []
for title, name in panels:
    img = cv2.imread(str(TMP / name))
    black_pct = check_black(img)
    full_title = f"{title}  —  {black_pct:.1f}% black"
    imgs.append(label(img, full_title))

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
