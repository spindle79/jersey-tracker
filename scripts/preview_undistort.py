#!/usr/bin/env python3
"""
preview_undistort.py — sanity-check the lens undistortion in match.json.

Grabs a frame from the configured video, applies each camera's lens K+D,
and writes a side-by-side comparison image (raw | undistorted) so you can
eyeball whether the touchlines go straight after undistortion.

Usage:
    python scripts/preview_undistort.py                    # defaults
    python scripts/preview_undistort.py --frame-sec 180    # grab at t=180s
    python scripts/preview_undistort.py --alpha 0          # crop to valid pixels only
    python scripts/preview_undistort.py --alpha 1          # keep all source pixels (lots of black)

The output lands at data/outputs/undistort_preview.jpg.

Notes
-----
* Uses cv2.getOptimalNewCameraMatrix with `alpha` to compute a new K' that
  controls how much of the undistorted image is shown.  alpha=0 keeps only
  valid (non-black) pixels; alpha=1 keeps the full undistorted field with
  black borders where the lens didn't cover.  The default (0.3) is a
  compromise that usually keeps the touchlines visible.
* This does NOT change match.json. It's read-only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml


def split_halves(frame: np.ndarray, layout: str) -> dict[str, np.ndarray]:
    h, w = frame.shape[:2]
    if layout == "dual":
        mid = h // 2
        return {"top": frame[:mid, :], "bot": frame[mid:, :]}
    return {"full": frame}


def grab_frame(video_path: Path, at_sec: float) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(at_sec * fps)))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not read frame at t={at_sec}s")
    return frame


def undistort_half(img: np.ndarray, K: np.ndarray, D: np.ndarray,
                   model: str, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (undistorted image, new K used).

    For 'fisheye' uses cv2.fisheye.undistortImage. For 'rational' / 'plumb_bob'
    uses cv2.undistort, which dispatches on D length.
    """
    h, w = img.shape[:2]
    if model == "fisheye":
        new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            K, D, (w, h), np.eye(3), balance=float(alpha),
        )
        und = cv2.fisheye.undistortImage(img, K, D=D, Knew=new_K, new_size=(w, h))
        return und, new_K
    # plumb_bob / rational path
    new_K, _ = cv2.getOptimalNewCameraMatrix(K, D, (w, h), alpha, (w, h))
    und = cv2.undistort(img, K, D, None, new_K)
    return und, new_K


def stack_side_by_side(raw: np.ndarray, und: np.ndarray, label_raw: str,
                       label_und: str) -> np.ndarray:
    h = max(raw.shape[0], und.shape[0])
    # Normalize heights
    def pad(img: np.ndarray) -> np.ndarray:
        if img.shape[0] == h:
            return img
        out = np.zeros((h, img.shape[1], 3), dtype=img.dtype)
        out[:img.shape[0], :] = img
        return out

    raw = pad(raw)
    und = pad(und)
    gap = np.full((h, 8, 3), 40, dtype=raw.dtype)
    combined = np.hstack([raw, gap, und])

    # Overlay labels
    for text, x in [(label_raw, 10), (label_und, raw.shape[1] + 18)]:
        cv2.rectangle(combined, (x - 4, 8), (x + 220, 40), (0, 0, 0), -1)
        cv2.putText(combined, text, (x, 32), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return combined


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=Path("config.yaml"))
    ap.add_argument("--calibration", type=Path, default=None,
                    help="match.json (default: data/calibration/match.json)")
    ap.add_argument("--video", type=Path, default=None,
                    help="override source.video")
    ap.add_argument("--frame-sec", type=float, default=5.0, dest="frame_sec")
    ap.add_argument("--alpha", type=float, default=0.3,
                    help="new-K balance (0=crop to valid, 1=keep all source, default 0.3)")
    ap.add_argument("--output", type=Path, default=None,
                    help="output image (default: data/outputs/undistort_preview.jpg)")
    ap.add_argument("--per-camera", action="store_true",
                    help="also write per-camera files alongside the combined one")
    args = ap.parse_args()

    with args.config.open() as f:
        cfg = yaml.safe_load(f)
    root = args.config.resolve().parent
    resolve = lambda p: p if Path(p).is_absolute() else (root / p)

    calib_path = args.calibration or (root / "data" / "calibration" / "match.json")
    video_path = args.video or resolve(Path(cfg["source"]["video"]))
    layout = cfg["source"]["layout"]
    out_path = args.output or (root / "data" / "outputs" / "undistort_preview.jpg")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"preview_undistort.py")
    print(f"  calib: {calib_path}")
    print(f"  video: {video_path}")
    print(f"  frame at t={args.frame_sec}s,  alpha={args.alpha}")

    with open(calib_path) as f:
        calib = json.load(f)

    frame = grab_frame(video_path, args.frame_sec)
    halves = split_halves(frame, layout)
    print(f"  frame : {frame.shape[1]}x{frame.shape[0]}  halves: {list(halves.keys())}")

    per_cam_panels: list[np.ndarray] = []
    for cam_name, img in halves.items():
        cam_data = calib.get("cameras", {}).get(cam_name)
        if not cam_data:
            print(f"  [{cam_name}] no entry in match.json, skipping")
            continue
        lens = cam_data.get("lens")
        if not lens or not lens.get("K") or not lens.get("D"):
            print(f"  [{cam_name}] no lens block, copying raw")
            und = img.copy()
            model = "none"
        else:
            K = np.array(lens["K"], dtype=np.float64)
            D = np.array(lens["D"], dtype=np.float64)
            model = lens.get("model", "plumb_bob")
            print(f"  [{cam_name}] model={model}, |D|={len(D)}, "
                  f"fx={K[0,0]:.1f}, cx={K[0,2]:.1f}")
            und, new_K = undistort_half(img, K, D, model, args.alpha)

        panel = stack_side_by_side(
            img, und,
            label_raw=f"{cam_name}: raw",
            label_und=f"{cam_name}: undistorted ({model})",
        )
        per_cam_panels.append(panel)

        if args.per_camera:
            per_out = out_path.with_name(f"{out_path.stem}_{cam_name}{out_path.suffix}")
            cv2.imwrite(str(per_out), panel)
            print(f"    -> {per_out}")

    if not per_cam_panels:
        print("  no cameras produced output")
        return 1

    # Stack cameras vertically
    width = max(p.shape[1] for p in per_cam_panels)

    def pad_w(img: np.ndarray) -> np.ndarray:
        if img.shape[1] == width:
            return img
        pad = np.zeros((img.shape[0], width - img.shape[1], 3), dtype=img.dtype)
        return np.hstack([img, pad])

    combined = np.vstack([pad_w(p) for p in per_cam_panels])

    # Shrink if enormous
    max_width = 3200
    if combined.shape[1] > max_width:
        scale = max_width / combined.shape[1]
        combined = cv2.resize(combined, None, fx=scale, fy=scale,
                              interpolation=cv2.INTER_AREA)

    cv2.imwrite(str(out_path), combined, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"\n  wrote {out_path}  ({combined.shape[1]}x{combined.shape[0]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
