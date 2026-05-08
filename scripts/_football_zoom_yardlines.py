#!/usr/bin/env python3
"""Zoom into the 25-35 yard-line regions the user identified as bending,
on both top and bot undistorted halves of t=40min, and overlay a gridline
so we can align visually.

User reported:
  bot: bending at the 25 to 35 yard-line region
  top: around the 23-35 yard region
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


IN_DIR = Path("data/outputs/football")
OUT_DIR = Path("data/outputs/football/zoom")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Read both undistorted halves at full resolution
    top = cv2.imread(str(IN_DIR / "fm2_t40min_top_und.jpg"))
    bot = cv2.imread(str(IN_DIR / "fm2_t40min_bot_und.jpg"))
    print(f"top: {top.shape}, bot: {bot.shape}")

    # For each, add a fine y+x grid so user can point at specific lines
    for name, img in [("top", top), ("bot", bot)]:
        vis = img.copy()
        H, W = vis.shape[:2]
        for y in range(0, H + 1, 50):
            cv2.line(vis, (0, y), (W - 1, y), (80, 80, 80), 1)
            cv2.putText(vis, f"y={y}", (6, y - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (120, 200, 255), 1, cv2.LINE_AA)
        for x in range(0, W + 1, 200):
            cv2.line(vis, (x, 0), (x, H - 1), (70, 70, 70), 1)
            cv2.putText(vis, f"x={x}", (x + 2, 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (200, 255, 180), 1, cv2.LINE_AA)
        path = OUT_DIR / f"fm2_t40min_{name}_und_gridded.jpg"
        cv2.imwrite(str(path), vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"wrote {path}")

    # Also save a big zoom of the center-ish region where the yardlines are
    # Top: the "30" and "40" yard numbers are near the center (x ~700-1200,
    # y ~400-500). Widen to capture 20 through 50 yard lines.
    top_zoom = top[300:700, 100:1800]
    # Add ruler grid
    vis = top_zoom.copy()
    H, W = vis.shape[:2]
    for y in range(0, H + 1, 25):
        cv2.line(vis, (0, y), (W - 1, y), (70, 70, 70), 1)
    for x in range(0, W + 1, 50):
        cv2.line(vis, (x, 0), (x, H - 1), (70, 70, 70), 1)
    for y in range(0, H + 1, 100):
        cv2.putText(vis, f"y={y + 300}", (4, y + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (120, 200, 255), 1, cv2.LINE_AA)
    for x in range(0, W + 1, 200):
        cv2.putText(vis, f"x={x + 100}", (x + 2, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (200, 255, 180), 1, cv2.LINE_AA)
    cv2.imwrite(str(OUT_DIR / "fm2_t40min_top_zoom.jpg"),
                vis, [cv2.IMWRITE_JPEG_QUALITY, 92])

    # Bot: similar crop of the mid-field
    bot_zoom = bot[400:900, 100:1900]
    vis = bot_zoom.copy()
    H, W = vis.shape[:2]
    for y in range(0, H + 1, 25):
        cv2.line(vis, (0, y), (W - 1, y), (70, 70, 70), 1)
    for x in range(0, W + 1, 50):
        cv2.line(vis, (x, 0), (x, H - 1), (70, 70, 70), 1)
    for y in range(0, H + 1, 100):
        cv2.putText(vis, f"y={y + 400}", (4, y + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (120, 200, 255), 1, cv2.LINE_AA)
    for x in range(0, W + 1, 200):
        cv2.putText(vis, f"x={x + 100}", (x + 2, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (200, 255, 180), 1, cv2.LINE_AA)
    cv2.imwrite(str(OUT_DIR / "fm2_t40min_bot_zoom.jpg"),
                vis, [cv2.IMWRITE_JPEG_QUALITY, 92])

    print("wrote zoom crops")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
