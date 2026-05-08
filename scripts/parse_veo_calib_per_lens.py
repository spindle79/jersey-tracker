#!/usr/bin/env python3
"""
parse_veo_calib_per_lens.py — emit match.json for the per-lens 4K layout.

Sibling of parse_veo_calib.py. The original one assumes Veo's stacked
2048×2048 dual format (top/bot halves of a single video). The NEW
inputs are two separate 3840×2160 per-lens mp4s. Same Veo calibration
underneath; the only things that change are:

  * image_size is [3840, 2160] for each camera (not 2048×1024)
  * K scales to 4K (trivially: s = 3840/3840 = 1, no crop)
  * H is refit at 3840×2160 against the dense pitch grid
  * layout = "per_lens" so downstream tools know `frame_bbox == bbox`
    (no stacking offset) and they should open video_left / video_right
    instead of one video.

Output schema (match.json):
  {
    "layout": "per_lens",
    "video_left": "<path>", "video_right": "<path>",
    "pitch":  { ... unchanged ... },
    "teams":  { ... unchanged ... },
    "cameras": {
       "top": { image_size: [3840,2160], H: [[...]], lens: { K, D, ... } },
       "bot": { image_size: [3840,2160], H: [[...]], lens: { K, D, ... } },
    }
  }

(Camera naming preserved: "top" = left lens, "bot" = right lens — matches
the existing downstream code and the convention used everywhere else.)

Usage:
    python scripts/parse_veo_calib_per_lens.py \\
        --video-left  data/clips/full_match_left.mp4 \\
        --video-right data/clips/full_match_right.mp4 \\
        --output      data/calibration/match_4k.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

# Reuse the parsing + H-fitting machinery from the original script so the two
# stay in sync — a drift here (different K-scale or different grid) would make
# downstream coords subtly wrong.
sys.path.insert(0, str(Path(__file__).parent))
from parse_veo_calib import (  # noqa: E402
    VeoCalib,
    build_homography_for_lens,
    sanity_check,
    scale_K_uniform_cropped,
)


def video_dimensions(video_path: Path) -> tuple[int, int, float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video_path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.release()
    return w, h, fps


def build_match_json_per_lens(
    veo: VeoCalib,
    video_left: Path,
    video_right: Path,
    w_left: int, h_left: int,
    w_right: int, h_right: int,
    cfg_teams: dict,
) -> dict:
    """Fit H at per-lens resolution and assemble match.json.

    Both lenses typically share the same frame size (3840×2160) — if not,
    we fit each independently at its own resolution. No assumption of
    stacking; frame_bbox == bbox downstream.
    """
    K_L, H_L, n_L, err_L = build_homography_for_lens(
        veo, "left", w_left, h_left
    )
    K_R, H_R, n_R, err_R = build_homography_for_lens(
        veo, "right", w_right, h_right
    )
    print(f"  [top/left]  H fit: {n_L} grid points, max residual {err_L:.3f} m")
    print(f"  [bot/right] H fit: {n_R} grid points, max residual {err_R:.3f} m")

    return {
        "video_path": None,              # not a single file — see video_left/right
        "video_left":  str(video_left),
        "video_right": str(video_right),
        "layout": "per_lens",
        "source": "veo_calibration_json (per_lens 4K)",
        "pitch": {
            "length_m": veo.field_length_m,
            "width_m":  veo.field_width_m,
            "periods": [],
        },
        "teams": {
            tid: {
                "display_name": t.get("display_name", tid),
                "jersey_color": t.get("jersey_color"),
                "goalkeeper_color": None,
            }
            for tid, t in cfg_teams.items()
        },
        "cameras": {
            "top": {
                "image_size": [w_left, h_left],
                "H": H_L.tolist(),
                "keypoints": [],
                "lens": {
                    "model": "rational",
                    "K": K_L.tolist(),
                    "D": veo.D_left.tolist(),
                    "P_undistorted": K_L.tolist(),
                    "rms_px": None,
                    "lens2camera":  veo.lens_left2camera.tolist(),
                    "camera2world": veo.camera2world.tolist(),
                    "yflip_lens": False,
                    "source": "veo",
                },
            },
            "bot": {
                "image_size": [w_right, h_right],
                "H": H_R.tolist(),
                "keypoints": [],
                "lens": {
                    "model": "rational",
                    "K": K_R.tolist(),
                    "D": veo.D_right.tolist(),
                    "P_undistorted": K_R.tolist(),
                    "rms_px": None,
                    "lens2camera":  veo.lens_right2camera.tolist(),
                    "camera2world": veo.camera2world.tolist(),
                    "yflip_lens": True,
                    "source": "veo",
                },
            },
        },
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--config",   type=Path, default=Path("config.yaml"))
    p.add_argument("--veo-json", type=Path, default=None,
                   help="path to Veo calibration JSON "
                        "(default: data/calibration/veo_raw.json)")
    p.add_argument("--video-left",  type=Path,
                   default=Path("data/clips/full_match_left.mp4"))
    p.add_argument("--video-right", type=Path,
                   default=Path("data/clips/full_match_right.mp4"))
    p.add_argument("--output", type=Path,
                   default=Path("data/calibration/match_4k.json"))
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    root = args.config.resolve().parent
    def resolve(p: Path) -> Path:
        p = Path(p)
        return p if p.is_absolute() else (root / p)

    veo_path = args.veo_json or (root / "data" / "calibration" / "veo_raw.json")
    out_path = resolve(args.output)
    video_left  = resolve(args.video_left)
    video_right = resolve(args.video_right)

    print("parse_veo_calib_per_lens.py")
    print(f"  veo json    : {veo_path}")
    print(f"  video left  : {video_left}")
    print(f"  video right : {video_right}")
    print(f"  output      : {out_path}")

    if not veo_path.exists():
        print(f"ERROR: {veo_path} not found.")
        return 1

    with open(veo_path) as f:
        raw = json.load(f)
    veo = VeoCalib.from_json(raw)

    # Resolve per-lens dimensions — if a file is missing, fall back to 3840×2160.
    def _dims(path: Path, label: str) -> tuple[int, int]:
        if path.exists():
            w, h, fps = video_dimensions(path)
            print(f"  {label}: {w}×{h} @ {fps:.2f} fps")
            return w, h
        print(f"  {label}: (file not found, assuming 3840×2160)")
        return 3840, 2160

    w_L, h_L = _dims(video_left,  "left ")
    w_R, h_R = _dims(video_right, "right")

    # Sanity check against Veo's own 4 selected_corners — at 4K the pixel
    # residual will scale roughly 1.9× vs the 2K stacked number. Acceptable
    # baseline given memory notes; bundle-fit deltas can be applied later.
    NATIVE_W, NATIVE_H = 3840.0, 2160.0
    K_L_v = scale_K_uniform_cropped(veo.K_left_native,  NATIVE_W, NATIVE_H, w_L, h_L)
    K_R_v = scale_K_uniform_cropped(veo.K_right_native, NATIVE_W, NATIVE_H, w_R, h_R)
    sanity_check(veo, w_L, h_L, K_L_v, K_R_v)  # uses w_L/h_L for normalized→px

    match_json = build_match_json_per_lens(
        veo, video_left, video_right, w_L, h_L, w_R, h_R,
        cfg_teams=cfg.get("teams", {}),
    )

    # Preserve existing periods block if the file exists.
    if out_path.exists():
        try:
            with open(out_path) as f:
                prior = json.load(f)
            prior_periods = prior.get("pitch", {}).get("periods")
            if prior_periods:
                match_json["pitch"]["periods"] = prior_periods
            prior_teams = prior.get("teams")
            if prior_teams:
                match_json["teams"] = prior_teams
        except Exception as e:
            print(f"  (could not read existing {out_path}: {e} — overwriting)")
    else:
        # Copy periods from any existing stacked match.json at a sibling path
        # so the 4K calib inherits the already-entered half boundaries.
        sibling = out_path.parent / "match.json"
        if sibling.exists():
            try:
                with open(sibling) as f:
                    prior = json.load(f)
                prior_periods = prior.get("pitch", {}).get("periods")
                if prior_periods:
                    match_json["pitch"]["periods"] = prior_periods
                    print(f"  imported {len(prior_periods)} periods from {sibling}")
            except Exception:
                pass

    if args.dry_run:
        print("\n[dry-run] match_4k.json preview:")
        preview = json.dumps(match_json, indent=2)
        print(preview[:1200] + ("\n... (truncated)" if len(preview) > 1200 else ""))
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(match_json, f, indent=2)
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
