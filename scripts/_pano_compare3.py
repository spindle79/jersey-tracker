#!/usr/bin/env python3
"""Render three stitch variants stacked so you can pick a look:
  A: cylindrical 170° — Veo-style wide panorama
  B: cylindrical 120° — narrower, less curvature
  C: pinhole     120° — rectilinear, straight lines, edge stretch

All three are hard-seam at pano_w/2 (no feather ghost), from the same t=4:00 frame.
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "outputs" / "football" / "pano_compare3.jpg"
TMP = ROOT / "data" / "outputs" / "football" / "_pano_tmp"
TMP.mkdir(exist_ok=True, parents=True)


def run_variant(suffix, projection, fov_x, fov_y):
    out = TMP / f"pano_{suffix}.jpg"
    subprocess.run([
        sys.executable, "scripts/_pano_stitch_demo.py",
        "--pitch-offset-deg", "-15",
        "--fov-x-deg", str(fov_x),
        "--fov-y-deg", str(fov_y),
        "--projection", projection,
        "--stitch-mode", "hard",
        "--pano-w", "3200",
        "--pano-h", "900",
        "--output", str(out),
    ], cwd=ROOT, check=True)
    return cv2.imread(str(out))


def main():
    A = run_variant("A_cyl170", "cylindrical", 170, 70)
    B = run_variant("B_cyl120", "cylindrical", 120, 60)
    C = run_variant("C_pin120", "pinhole",     120, 60)

    # Each image from _pano_stitch_demo has pano stacked above the hard-seam
    # version. Keep only the TOP half (the hard-seam already, since mode=hard).
    def crop_top(img):
        return img[: img.shape[0] // 2]

    A, B, C = crop_top(A), crop_top(B), crop_top(C)

    def label(img, text):
        out = img.copy()
        cv2.rectangle(out, (0, 0), (img.shape[1], 60), (0, 0, 0), -1)
        cv2.putText(out, text, (24, 44), cv2.FONT_HERSHEY_SIMPLEX,
                     1.2, (255, 255, 255), 2, cv2.LINE_AA)
        return out

    A = label(A, "A:  cylindrical 170deg x 70deg  (Veo-style wide)")
    B = label(B, "B:  cylindrical 120deg x 60deg  (narrower, less curvy)")
    C = label(C, "C:  pinhole     120deg x 60deg  (straight lines, edges stretched)")

    # Make all the same width
    W = max(im.shape[1] for im in (A, B, C))
    def pad(img):
        if img.shape[1] == W:
            return img
        pw = W - img.shape[1]
        return np.hstack([img, np.full((img.shape[0], pw, 3), 30, dtype=np.uint8)])
    A, B, C = pad(A), pad(B), pad(C)

    gap = np.full((12, W, 3), 30, dtype=np.uint8)
    combo = np.vstack([A, gap, B, gap, C])

    # Downscale for share-ability
    if combo.shape[1] > 3200:
        s = 3200 / combo.shape[1]
        combo = cv2.resize(combo, None, fx=s, fy=s,
                            interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(OUT), combo, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"wrote {OUT}  ({combo.shape[1]}x{combo.shape[0]})")


if __name__ == "__main__":
    main()
