#!/usr/bin/env python3
"""Stack 4 pinhole FOV choices with labels."""
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TMP = ROOT / "data/outputs/football/_pano_tmp"
OUT = ROOT / "data/outputs/football/pano_compare_pinhole.jpg"

panels = [
    ("pinhole 90deg   — natural, zero stretch, cuts off ~50% of lens coverage",
     "pano_pin_90.jpg"),
    ("pinhole 100deg  — slight stretch at edges, covers a bit more",
     "pano_pin_100.jpg"),
    ("pinhole 110deg  — visible edge stretch, sees most of field",
     "pano_pin_110.jpg"),
    ("pinhole 120deg  — noticeable edge stretch, sees almost all field",
     "pano_pin_120.jpg"),
]

imgs = []
for title, name in panels:
    img = cv2.imread(str(TMP / name))
    # Downsize for tiling
    h, w = img.shape[:2]
    if w > 2400:
        s = 2400 / w
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    # Label bar
    out = img.copy()
    cv2.rectangle(out, (0, 0), (img.shape[1], 56), (0, 0, 0), -1)
    cv2.putText(out, title, (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    imgs.append(out)

W = max(im.shape[1] for im in imgs)
def pad(im):
    if im.shape[1] == W:
        return im
    return np.hstack([im, np.full((im.shape[0], W - im.shape[1], 3),
                                   30, dtype=np.uint8)])
imgs = [pad(i) for i in imgs]
gap = np.full((10, W, 3), 30, dtype=np.uint8)
combo = imgs[0]
for im in imgs[1:]:
    combo = np.vstack([combo, gap, im])
cv2.imwrite(str(OUT), combo, [cv2.IMWRITE_JPEG_QUALITY, 88])
print(f"wrote {OUT}  ({combo.shape[1]}x{combo.shape[0]})")
