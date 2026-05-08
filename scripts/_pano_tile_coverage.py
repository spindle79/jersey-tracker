#!/usr/bin/env python3
"""Tile panoramas at varying FOV to show the coverage vs curvature tradeoff."""
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TMP = ROOT / "data/outputs/football/_pano_tmp"
OUT = ROOT / "data/outputs/football/pano_compare_coverage.jpg"

panels = [
    ("cyl 120deg  (current, flat but crops sides)",  "pano_cov_cyl_120.jpg"),
    ("cyl 140deg  (a bit wider, slight curve)",      "pano_cov_cyl_140.jpg"),
    ("cyl 160deg  (sees most of field, visible curve)", "pano_cov_cyl_160.jpg"),
    ("cyl 180deg  (full coverage, noticeable curve)", "pano_cov_cyl_180.jpg"),
    ("panini 140deg  (less curvy than cyl-140)",    "pano_cov_pan_140.jpg"),
    ("panini 170deg  (wide + flatter than cyl-170)", "pano_cov_pan_170.jpg"),
]


def label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (img.shape[1], 56), (0, 0, 0), -1)
    cv2.putText(out, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    return out


imgs = []
for title, name in panels:
    img = cv2.imread(str(TMP / name))
    imgs.append(label(img, title))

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
if combo.shape[1] > 3000:
    s = 3000 / combo.shape[1]
    combo = cv2.resize(combo, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
cv2.imwrite(str(OUT), combo, [cv2.IMWRITE_JPEG_QUALITY, 88])
print(f"wrote {OUT}  ({combo.shape[1]}x{combo.shape[0]})")
