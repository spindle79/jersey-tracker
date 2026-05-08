#!/usr/bin/env python3
"""Auto-trim the small remaining black regions from the chosen pano
to produce a clean rectangle that's entirely filled field content."""
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data/outputs/football/_pano_tmp/pan_180_55.jpg"
OUT = ROOT / "data/outputs/football/pano_panable_final.jpg"


def main():
    img = cv2.imread(str(SRC))
    H, W = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Threshold above near-black to mark content
    filled = gray > 10

    # For each row, what fraction is filled?
    row_fill = filled.mean(axis=1)
    col_fill = filled.mean(axis=0)

    # Find the tightest rectangle where BOTH row-fill and col-fill are >95%
    # (i.e. nearly all pixels in that row/col are content).
    THRESH = 0.95
    rows_ok = np.where(row_fill >= THRESH)[0]
    cols_ok = np.where(col_fill >= THRESH)[0]
    if len(rows_ok) == 0 or len(cols_ok) == 0:
        raise SystemExit("no full-fill rows/cols found; try lowering threshold")
    y0, y1 = int(rows_ok[0]), int(rows_ok[-1]) + 1
    x0, x1 = int(cols_ok[0]), int(cols_ok[-1]) + 1
    print(f"tight fill crop: ({x0},{y0}) → ({x1},{y1})  "
          f"{x1-x0}×{y1-y0}  aspect {(x1-x0)/(y1-y0):.2f}:1")

    cropped = img[y0:y1, x0:x1]

    # Tiny edge stragglers may still exist — do a final slice to eliminate
    # any lingering black along the crop edges.
    final_gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
    final_filled = final_gray > 10
    bad_rows = np.where(final_filled.mean(axis=1) < 0.99)[0]
    bad_cols = np.where(final_filled.mean(axis=0) < 0.99)[0]
    ty = int(bad_rows.max() + 1) if len(bad_rows) and bad_rows.max() < cropped.shape[0] / 2 else 0
    by = int(bad_rows.min()) if len(bad_rows) and bad_rows.min() > cropped.shape[0] / 2 else cropped.shape[0]
    tx = int(bad_cols.max() + 1) if len(bad_cols) and bad_cols.max() < cropped.shape[1] / 2 else 0
    bx = int(bad_cols.min()) if len(bad_cols) and bad_cols.min() > cropped.shape[1] / 2 else cropped.shape[1]
    tight = cropped[ty:by, tx:bx]
    print(f"after final trim: {tight.shape[1]}×{tight.shape[0]}  "
          f"aspect {tight.shape[1]/tight.shape[0]:.2f}:1")

    # Save just the clean cropped pano (no labels — clean usable output)
    cv2.imwrite(str(OUT), tight, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"wrote {OUT}  ({tight.shape[1]}×{tight.shape[0]})")


if __name__ == "__main__":
    main()
