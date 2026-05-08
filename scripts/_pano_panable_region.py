#!/usr/bin/env python3
"""Render a wide pano and find the 'panable' region — the area that has
actual camera content, trimmed of black regions where no lens can reach.

Two outputs:
  A: full wide pano (with outline of the max-safe rectangular pan region)
  B: cropped to the tight bounding box of content (nothing but black trimmed)
"""
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def main():
    # Render a wide cylindrical pano (big FOV to capture all visible content)
    tmp = ROOT / "data/outputs/football/_pano_tmp/panable_wide.jpg"
    subprocess.run([
        sys.executable, "scripts/_pano_stitch_demo.py",
        "--projection", "cylindrical",
        "--fov-x-deg", "190",
        "--fov-y-deg", "80",
        "--pitch-offset-deg", "-15",
        "--stitch-mode", "hard",
        "--pano-w", "3200",
        "--pano-h", "1440",
        "--output", str(tmp),
    ], cwd=ROOT, check=True)
    full = cv2.imread(str(tmp))
    H, W = full.shape[:2]

    # Coverage mask: where at least one lens contributed pixels (non-black)
    # A near-black pixel is where no lens reached. Use a small threshold on
    # luminance so compression noise doesn't confuse us.
    gray = cv2.cvtColor(full, cv2.COLOR_BGR2GRAY)
    covered = gray > 8  # anything more than very-dark is real content

    # Per-column vertical extent of content
    col_has = covered.any(axis=0)
    any_col = np.where(col_has)[0]
    if not len(any_col):
        raise SystemExit("no content found")
    left_col, right_col = int(any_col[0]), int(any_col[-1])

    # Per-row horizontal extent
    row_has = covered.any(axis=1)
    any_row = np.where(row_has)[0]
    top_row, bot_row = int(any_row[0]), int(any_row[-1])

    # Tight bounding box of all content
    bbox = (left_col, top_row, right_col, bot_row)
    print(f"content bounding box: {bbox}  "
          f"({right_col - left_col + 1}×{bot_row - top_row + 1})")

    # Largest INSCRIBED rectangle (biggest rect that fits entirely within the
    # covered region — no black anywhere in it). Brute search a few aspect
    # ratios centered at the image center and pick the biggest area.
    # Assume symmetric around horizontal midline (roughly true).
    cy = H // 2
    cx = W // 2
    best = (0, None)  # (area, (x0,y0,x1,y1))
    # For each candidate width, find the max height for which every pixel
    # in the rectangle is covered.
    for half_w in range(50, W // 2, 10):
        x0 = cx - half_w
        x1 = cx + half_w
        if x0 < 0 or x1 > W:
            continue
        col_slice = covered[:, x0:x1]
        # For each row, does every pixel in this column-range have coverage?
        row_full = col_slice.all(axis=1)
        # Find the largest contiguous band around cy that's fully covered
        # Expand outward from cy
        up = cy
        while up > 0 and row_full[up - 1]:
            up -= 1
        dn = cy
        while dn < H - 1 and row_full[dn + 1]:
            dn += 1
        h = dn - up + 1
        area = (2 * half_w) * h
        if area > best[0]:
            best = (area, (x0, up, x1, dn))

    if best[1] is None:
        raise SystemExit("no inscribed rectangle found")
    ix0, iy0, ix1, iy1 = best[1]
    print(f"largest inscribed rect: ({ix0},{iy0}) → ({ix1},{iy1})  "
          f"({ix1-ix0}×{iy1-iy0})  aspect {(ix1-ix0)/(iy1-iy0):.2f}")

    # Panel A: full pano with OUTLINED inscribed rectangle
    outlined = full.copy()
    cv2.rectangle(outlined, (ix0, iy0), (ix1, iy1),
                   (100, 255, 100), 3, cv2.LINE_AA)
    cv2.putText(outlined,
                "GREEN = safe pan-zone (fully covered, no black)",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                (100, 255, 100), 2, cv2.LINE_AA)
    cv2.putText(outlined,
                "OUTSIDE green = partial or no coverage from lenses",
                (20, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (200, 200, 200), 2, cv2.LINE_AA)

    # Panel B: inscribed rectangle cropped only
    cropped_inscribed = full[iy0:iy1, ix0:ix1].copy()
    cv2.putText(cropped_inscribed,
                f"Inscribed pan zone  {cropped_inscribed.shape[1]}x{cropped_inscribed.shape[0]}  "
                f"aspect {cropped_inscribed.shape[1]/cropped_inscribed.shape[0]:.2f}:1",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (255, 255, 255), 2, cv2.LINE_AA)

    # Panel C: bounding-box crop (includes some black but shows all content)
    bbox_crop = full[top_row:bot_row, left_col:right_col].copy()
    cv2.putText(bbox_crop,
                f"Bounding box (all content incl. black edges)  "
                f"{bbox_crop.shape[1]}x{bbox_crop.shape[0]}",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (255, 255, 255), 2, cv2.LINE_AA)

    def pad_to(img, w):
        if img.shape[1] == w:
            return img
        return np.hstack([img,
                          np.full((img.shape[0], w - img.shape[1], 3),
                                   30, dtype=np.uint8)])

    max_w = max(outlined.shape[1], cropped_inscribed.shape[1], bbox_crop.shape[1])
    outlined = pad_to(outlined, max_w)
    cropped_inscribed = pad_to(cropped_inscribed, max_w)
    bbox_crop = pad_to(bbox_crop, max_w)

    gap = np.full((12, max_w, 3), 30, dtype=np.uint8)
    combo = np.vstack([outlined, gap, cropped_inscribed, gap, bbox_crop])
    if combo.shape[1] > 3000:
        s = 3000 / combo.shape[1]
        combo = cv2.resize(combo, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    out_path = ROOT / "data/outputs/football/pano_panable_zone.jpg"
    cv2.imwrite(str(out_path), combo, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"wrote {out_path}  ({combo.shape[1]}x{combo.shape[0]})")


if __name__ == "__main__":
    main()
