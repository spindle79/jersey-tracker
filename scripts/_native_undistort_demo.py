#!/usr/bin/env python3
"""Grab a frame from the new native-4K left-lens mp4 and show before/after
undistortion side by side. Native intrinsics (fx≈2229, cx≈1953, cy≈1074)
apply directly without any scaling."""
from pathlib import Path
import cv2
import json
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VEO_JSON = ROOT / "data" / "calibration" / "veo_raw.json"
VIDEO = ROOT / "data" / "clips" / "full_match_left.mp4"
OUT = ROOT / "data" / "outputs" / "football" / "native_undist_demo.jpg"
FRAME_SEC = 60


def parse_mat(s, r=3, c=3):
    return np.array([float(x) for x in s.split(",")]).reshape(r, c)


def main():
    raw = json.loads(VEO_JSON.read_text())
    align = raw["alignment"]
    K = parse_mat(align["intrinsic_left"], 3, 3)
    D = np.array([float(x) for x in align["distortion_left"].split(",")])

    cap = cv2.VideoCapture(str(VIDEO))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(FRAME_SEC * fps))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("could not read frame")
    print(f"raw frame: {frame.shape}")

    H, W = frame.shape[:2]
    # alpha=0 crops to valid pixels, alpha=1 keeps all (with black borders)
    newK, _ = cv2.getOptimalNewCameraMatrix(K, D, (W, H), alpha=0, newImgSize=(W, H))
    und = cv2.undistort(frame, K, D, None, newK)

    # Label
    def label(img, text):
        cv2.rectangle(img, (20, 20), (780, 100), (0, 0, 0), -1)
        cv2.putText(img, text, (30, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 4,
                    cv2.LINE_AA)

    before = frame.copy()
    after = und.copy()
    label(before, "BEFORE (raw fisheye)")
    label(after,  "AFTER  (cv2.undistort)")

    # Side by side at reduced resolution
    h_out = 1080
    s = h_out / H
    before_s = cv2.resize(before, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    after_s  = cv2.resize(after,  None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    gap = np.full((before_s.shape[0], 10, 3), 30, dtype=np.uint8)
    combo = np.hstack([before_s, gap, after_s])

    OUT.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT), combo, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"wrote {OUT}  ({combo.shape[1]}×{combo.shape[0]})")


if __name__ == "__main__":
    main()
