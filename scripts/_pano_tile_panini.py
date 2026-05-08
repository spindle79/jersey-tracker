#!/usr/bin/env python3
"""Tile the Panini-comparison outputs into one annotated image."""
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TMP = ROOT / "data/outputs/football/_pano_tmp"
OUT = ROOT / "data/outputs/football/pano_compare_panini.jpg"


def label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (img.shape[1], 60), (0, 0, 0), -1)
    cv2.putText(out, text, (24, 44), cv2.FONT_HERSHEY_SIMPLEX,
                 1.2, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def main():
    panels = [
        ("B: cylindrical 120deg   (for reference)",     "pano_B_cyl120.jpg"),
        ("D: Panini       140deg  (classic Panini)",    "pano_D_pan140.jpg"),
        ("E: Panini       170deg  (Panini at wide FOV)","pano_E_pan170.jpg"),
        ("A: cylindrical 170deg   (for reference)",     "pano_A_cyl170.jpg"),
    ]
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
    gap = np.full((12, W, 3), 30, dtype=np.uint8)
    combo = np.vstack([imgs[0], gap, imgs[1], gap, imgs[2], gap, imgs[3]])
    if combo.shape[1] > 3200:
        s = 3200 / combo.shape[1]
        combo = cv2.resize(combo, None, fx=s, fy=s,
                            interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(OUT), combo, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"wrote {OUT}  ({combo.shape[1]}x{combo.shape[0]})")


if __name__ == "__main__":
    main()
