#!/usr/bin/env python3
"""Grab sample frames from full_match2.mp4 (American-football field with
lots of known-straight yardlines) and save raw + undistorted per-lens
versions so we can check how well the current K+D flattens the image.

Sample several times across the match so we can pick a clean empty-field
frame.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent))
from preview_undistort_split import variant_whole  # noqa: E402


CLIP = "data/clips/full_match2.mp4"
CALIB = "data/calibration/match.json"
OUT_DIR = Path("data/outputs/football")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(CALIB) as f:
        calib = json.load(f)
    K_top = np.array(calib["cameras"]["top"]["lens"]["K"], dtype=np.float64)
    D_top = np.array(calib["cameras"]["top"]["lens"]["D"], dtype=np.float64)
    K_bot = np.array(calib["cameras"]["bot"]["lens"]["K"], dtype=np.float64)
    D_bot = np.array(calib["cameras"]["bot"]["lens"]["D"], dtype=np.float64)

    cap = cv2.VideoCapture(CLIP)
    fps = cap.get(cv2.CAP_PROP_FPS) or 29.97
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur_min = n / fps / 60
    print(f"clip: {n} frames, {dur_min:.1f} min @ {fps:.2f} fps")

    # Sample at: 2 min, 20 min, 40 min (halftime-ish), 60 min, 80 min
    sample_mins = [2, 20, 40, 60, 80]
    saved = []
    for mm in sample_mins:
        t = mm * 60.0
        if t >= n / fps:
            continue
        frame_idx = int(t * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            print(f"  t={mm}min ({frame_idx}): failed to read")
            continue
        H, W = frame.shape[:2]
        mid = H // 2
        top_raw = frame[:mid]
        bot_raw = frame[mid:]
        top_und = variant_whole(top_raw, K_top, D_top)
        bot_und = variant_whole(bot_raw, K_bot, D_bot)

        # 2x2 comparison per lens (raw | undistort, with gridlines)
        def grid(img: np.ndarray) -> np.ndarray:
            out = img.copy()
            H_, W_ = out.shape[:2]
            for y in range(100, H_, 100):
                cv2.line(out, (0, y), (W_ - 1, y), (80, 80, 80), 1)
                cv2.putText(out, f"y={y}", (6, y - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (120, 200, 255), 1, cv2.LINE_AA)
            return out

        def label(img: np.ndarray, txt: str) -> np.ndarray:
            out = img.copy()
            cv2.rectangle(out, (6, 6), (6 + 16 * len(txt), 40),
                          (0, 0, 0), -1)
            cv2.putText(out, txt, (14, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 1, cv2.LINE_AA)
            return out

        gap_h = np.full((top_raw.shape[0], 8, 3), 40, dtype=np.uint8)
        gap_v = np.full((8, top_raw.shape[1] * 2 + 8, 3), 40, dtype=np.uint8)
        top_row = np.hstack([
            label(grid(top_raw), f"TOP raw  t={mm}min"),
            gap_h,
            label(grid(top_und), "TOP undistorted"),
        ])
        bot_row = np.hstack([
            label(grid(bot_raw), f"BOT raw  t={mm}min"),
            gap_h,
            label(grid(bot_und), "BOT undistorted"),
        ])
        combined = np.vstack([top_row, gap_v, bot_row])
        # Shrink for easy preview (max width 2400)
        if combined.shape[1] > 2400:
            s = 2400 / combined.shape[1]
            combined = cv2.resize(combined, None, fx=s, fy=s,
                                   interpolation=cv2.INTER_AREA)
        path = OUT_DIR / f"fm2_t{mm:02d}min_compare.jpg"
        cv2.imwrite(str(path), combined, [cv2.IMWRITE_JPEG_QUALITY, 88])
        saved.append(path)
        print(f"  t={mm:02d}min (frame {frame_idx}): wrote {path.name}")

        # Also save individual undistorted halves at full res for later analysis
        cv2.imwrite(str(OUT_DIR / f"fm2_t{mm:02d}min_top_und.jpg"),
                    top_und, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(OUT_DIR / f"fm2_t{mm:02d}min_bot_und.jpg"),
                    bot_und, [cv2.IMWRITE_JPEG_QUALITY, 92])

    cap.release()
    print("\ndone. Files saved:")
    for p in sorted(OUT_DIR.iterdir()):
        print(f"  {p.relative_to(Path('data/outputs'))}  "
              f"({p.stat().st_size // 1024} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
