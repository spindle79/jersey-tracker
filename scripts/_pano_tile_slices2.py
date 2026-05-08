#!/usr/bin/env python3
"""Tile panoramas at N=5, 7, 14, 30 + cylindrical to show the convergence."""
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TMP = ROOT / "data/outputs/football/_pano_tmp"
OUT = ROOT / "data/outputs/football/pano_compare_slices_hi.jpg"


def label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (img.shape[1], 60), (0, 0, 0), -1)
    cv2.putText(out, text, (24, 44), cv2.FONT_HERSHEY_SIMPLEX,
                 1.2, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def draw_slice_marks(img, n):
    out = img.copy()
    W = img.shape[1]
    for i in range(1, n):
        x = int(i * W / n)
        cv2.line(out, (x, 60), (x, img.shape[0] - 1), (0, 255, 255), 1,
                 cv2.LINE_AA)
    return out


panels = [
    ("G: 5 slices @ 34deg  (few kinks, edges slightly stretched)",
        "pano_slc5_170.jpg", 5),
    ("H: 7 slices @ 24.3deg  (sweet spot?)",
        "pano_slc7_170.jpg", 7),
    ("I: 14 slices @ 12.1deg  (many small kinks, starts to curve)",
        "pano_slc14_170.jpg", 14),
    ("J: 30 slices @ 5.7deg  (basically cylindrical again)",
        "pano_slc30_170.jpg", 30),
    ("A: cylindrical 170deg  (the N=infinity limit)",
        "pano_A_cyl170.jpg", 0),
]

imgs = []
for title, name, n in panels:
    img = cv2.imread(str(TMP / name))
    if n > 0:
        img = draw_slice_marks(img, n)
    imgs.append(label(img, title))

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
if combo.shape[1] > 3200:
    s = 3200 / combo.shape[1]
    combo = cv2.resize(combo, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
cv2.imwrite(str(OUT), combo, [cv2.IMWRITE_JPEG_QUALITY, 88])
print(f"wrote {OUT}  ({combo.shape[1]}x{combo.shape[0]})")
