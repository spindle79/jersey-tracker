#!/usr/bin/env python3
"""Stack three corner-centered pinhole views for side-by-side comparison."""
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TMP = ROOT / "data/outputs/football/_pano_tmp"
OUT = ROOT / "data/outputs/football/pano_corner_cameras.jpg"


def label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (img.shape[1], 72), (0, 0, 0), -1)
    cv2.putText(out, text, (24, 52), cv2.FONT_HERSHEY_SIMPLEX,
                 1.5, (255, 255, 255), 3, cv2.LINE_AA)
    return out


panels = [
    ("LEFT CORNER  — pinhole yaw=-60°, 55° FOV  (looks toward left goal)",
     "corner_left.jpg"),
    ("MIDDLE         — pinhole yaw=0°,   110° FOV (wide center view)",
     "corner_middle.jpg"),
    ("RIGHT CORNER — pinhole yaw=+60°, 55° FOV  (looks toward right goal)",
     "corner_right.jpg"),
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
combo = imgs[0]
for im in imgs[1:]:
    combo = np.vstack([combo, gap, im])
if combo.shape[1] > 2560:
    s = 2560 / combo.shape[1]
    combo = cv2.resize(combo, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
cv2.imwrite(str(OUT), combo, [cv2.IMWRITE_JPEG_QUALITY, 90])
print(f"wrote {OUT}  ({combo.shape[1]}×{combo.shape[0]})")
