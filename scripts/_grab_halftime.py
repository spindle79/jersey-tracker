#!/usr/bin/env python3
"""Grab the frame at t=59:26 (halftime — empty pitch) from the full match,
and save raw + undistorted versions for the top and bot halves."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from preview_undistort_split import variant_whole  # noqa: E402


def main() -> int:
    t_sec = 59 * 60 + 26
    cap = cv2.VideoCapture("data/clips/full_match.mp4")
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t_sec * fps))
    ok, frame = cap.read()
    cap.release()
    assert ok
    H_full, W_full = frame.shape[:2]
    mid = H_full // 2
    top_raw = frame[:mid]
    bot_raw = frame[mid:]

    with open("data/calibration/match.json") as f:
        calib = json.load(f)

    K_top = np.array(calib["cameras"]["top"]["lens"]["K"], dtype=np.float64)
    D_top = np.array(calib["cameras"]["top"]["lens"]["D"], dtype=np.float64)
    K_bot = np.array(calib["cameras"]["bot"]["lens"]["K"], dtype=np.float64)
    D_bot = np.array(calib["cameras"]["bot"]["lens"]["D"], dtype=np.float64)

    top_und = variant_whole(top_raw, K_top, D_top)
    bot_und = variant_whole(bot_raw, K_bot, D_bot)

    out = Path("data/outputs")
    out.mkdir(parents=True, exist_ok=True)

    # Save individual views
    cv2.imwrite(str(out / "halftime_raw_stacked.jpg"), frame,
                [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(out / "halftime_top_raw.jpg"), top_raw,
                [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(out / "halftime_bot_raw.jpg"), bot_raw,
                [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(out / "halftime_top_undist.jpg"), top_und,
                [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(out / "halftime_bot_undist.jpg"), bot_und,
                [cv2.IMWRITE_JPEG_QUALITY, 92])

    # Side-by-side compare per lens
    def label(img: np.ndarray, txt: str) -> np.ndarray:
        out = img.copy()
        cv2.rectangle(out, (6, 6), (6 + 14 * len(txt), 38),
                      (0, 0, 0), -1)
        cv2.putText(out, txt, (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 1, cv2.LINE_AA)
        return out

    gap = np.full((top_raw.shape[0], 8, 3), 40, dtype=np.uint8)
    top_row = np.hstack([label(top_raw, "top raw"), gap,
                         label(top_und, "top undistorted")])
    bot_row = np.hstack([label(bot_raw, "bot raw"), gap,
                         label(bot_und, "bot undistorted")])
    combined = np.vstack([top_row,
                          np.full((12, top_row.shape[1], 3), 40, np.uint8),
                          bot_row])
    if combined.shape[1] > 3600:
        s = 3600 / combined.shape[1]
        combined = cv2.resize(combined, None, fx=s, fy=s,
                              interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out / "halftime_compare.jpg"), combined,
                [cv2.IMWRITE_JPEG_QUALITY, 92])

    print("wrote:")
    for n in ["halftime_raw_stacked.jpg", "halftime_top_raw.jpg",
              "halftime_bot_raw.jpg", "halftime_top_undist.jpg",
              "halftime_bot_undist.jpg", "halftime_compare.jpg"]:
        p = out / n
        print(f"  {p}  ({p.stat().st_size // 1024} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
