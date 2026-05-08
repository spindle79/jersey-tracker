#!/usr/bin/env python3
"""
project_to_pitch.py — map person + ball detections to pitch meters (Stage C).

For every sampled frame in the window, emits one JSONL record with
  { frame, time_s, ball: {...} | null, players: [ {...}, ... ] }
projecting each detection via the per-camera homography collected by
`calibrate_match.py`.

This is the canonical input for the downstream possession + events stages:
once we're in pitch coordinates the geometry is trivial (x is along pitch
length, y across width, both in meters; origin at center spot).

Design notes
------------
* **Person anchor point.** We project the *bottom-center* of the person
  bbox, not the centroid. In a fixed camera, the foot point is the one
  that actually lies on the pitch plane; centroid would give us
  systematically-biased positions for tall players near the sideline.
* **Ball anchor point.** The bbox center. Ball rarely sits perfectly on
  the grass, but the ground-plane assumption is close enough for
  possession attribution; in-air shots will show slightly distorted
  positions and that's acceptable for v0.
* **Ball source.** Prefers `ball_smoothed.jsonl` (Kalman-filled, dense).
  Falls back to the raw `ball.jsonl` if smoothed isn't present. If
  neither exists, emits `ball: null` on every frame.
* **Team labels.** Reads `team_labels.json` and attaches
  `team` + `confidence` to each projected player. Tracks without a team
  assignment get `team: "unknown"`.
* **Frame union.** We emit one record per sampled frame seen in *either*
  the person detections or the ball stream. Missing sides are represented
  as empty `players` list / null ball respectively.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml


# ---------------------------------------------------------------------------
# Homography helpers
# ---------------------------------------------------------------------------

def project_point(H: np.ndarray, x: float, y: float) -> tuple[float, float]:
    """Apply a 3x3 homography to image point (x, y) → pitch (x_m, y_m)."""
    p = H @ np.array([x, y, 1.0], dtype=np.float64)
    if abs(p[2]) < 1e-9:
        return float("nan"), float("nan")
    return float(p[0] / p[2]), float(p[1] / p[2])


# ---------------------------------------------------------------------------
# Lens-undistortion helpers
# ---------------------------------------------------------------------------
#
# When match.json has a `lens` block per camera, we undistort image pixels
# *before* applying the homography. The homography was fit on the
# undistorted view (calibrate_match.py shows undistorted frames when lens
# calib is present), so chaining undistort → H is the correct pipeline.

@dataclass
class CameraLens:
    model: str            # "fisheye" | "plumb_bob" | "rational" | "none"
    K: np.ndarray         # (3,3); identity-ish placeholder when model="none"
    # Distortion coefficients — length depends on model:
    #   fisheye:    (4,)  k1..k4 (Kannala-Brandt)
    #   plumb_bob:  (5,)  k1,k2,p1,p2,k3
    #   rational:   (8,) or (12,) or (14,)  OpenCV rational model
    #                   (k1..k6, p1, p2 [, s1..s4 [, τx, τy]]) — used by Veo
    #   none:       ignored
    D: np.ndarray
    # Projection matrix (P) for undistortPoints. When calibrate_match.py
    # ran the click UI against an undistorted view, it chose a new K
    # ("P_undistorted" in match.json) so the undistorted FoV fits in the
    # frame; H was then fit on pixel coords relative to that P. We must
    # pass the same P here so chaining undistort → H lands in the
    # coordinate frame H expects.
    P: np.ndarray         # (3,3); falls back to K if no P_undistorted was stored


def _identity_lens() -> CameraLens:
    """Pass-through lens: undistort_pixel returns its input unchanged."""
    K = np.eye(3, dtype=np.float64)
    return CameraLens(model="none", K=K, D=np.zeros(4, dtype=np.float64), P=K)


def undistort_pixel(lens: CameraLens, x: float, y: float) -> tuple[float, float]:
    """Apply lens.model to (x, y) → undistorted pixel coords in lens.P frame.

    For model='none' this is a no-op.
    """
    if lens.model == "none":
        return x, y
    pts = np.array([[[x, y]]], dtype=np.float64)
    if lens.model == "fisheye":
        out = cv2.fisheye.undistortPoints(pts, lens.K, lens.D, P=lens.P)
    else:
        # plumb_bob (5 coefs) and rational (8/12/14 coefs) both dispatch
        # through cv2.undistortPoints — OpenCV selects the model from D's
        # length automatically.
        out = cv2.undistortPoints(pts, lens.K, lens.D, P=lens.P)
    ux, uy = out[0, 0]
    return float(ux), float(uy)


def load_calibration(calib_path: Path) -> tuple[dict[str, np.ndarray],
                                                 dict[str, CameraLens],
                                                 dict]:
    """Return ({camera → H}, {camera → lens}, raw_calib)."""
    with open(calib_path) as f:
        calib = json.load(f)
    homographies: dict[str, np.ndarray] = {}
    lenses: dict[str, CameraLens] = {}
    for cam_name, cam_data in calib.get("cameras", {}).items():
        H = cam_data.get("H")
        if H is None:
            continue
        homographies[cam_name] = np.array(H, dtype=np.float64)
        lens_data = cam_data.get("lens")
        if lens_data and lens_data.get("K") and lens_data.get("D"):
            K = np.array(lens_data["K"], dtype=np.float64)
            # P_undistorted is set by calibrate_match.py when it undistorts
            # the frame for keypoint clicking. If absent, H was fit on raw
            # pixels and we use K as P (a no-op projection change).
            P = np.array(
                lens_data.get("P_undistorted", lens_data["K"]),
                dtype=np.float64,
            )
            lenses[cam_name] = CameraLens(
                model=lens_data.get("model", "fisheye"),
                K=K,
                D=np.array(lens_data["D"], dtype=np.float64),
                P=P,
            )
        else:
            lenses[cam_name] = _identity_lens()
    if not homographies:
        raise RuntimeError(
            f"No usable homographies in {calib_path} — did calibrate_match.py "
            "complete with at least 4 clicks per camera?"
        )
    return homographies, lenses, calib


# Back-compat alias used by the smoke test.
def load_homographies(calib_path: Path) -> tuple[dict[str, np.ndarray], dict]:
    homographies, _lenses, calib = load_calibration(calib_path)
    return homographies, calib


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_jsonl(path: Path) -> list[dict]:
    out: list[dict] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def load_team_labels(path: Path | None) -> dict[str, dict]:
    if path is None or not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Projection
# ---------------------------------------------------------------------------

def person_foot(frame_bbox: list[float], cam_split: dict[str, int]) -> tuple[float, float, str]:
    """Return (x_img, y_img, camera) for the foot point in CAMERA-LOCAL coords.

    `cam_split[camera]` is the y-offset of that camera half within the full
    frame (0 for "top", height/2 for "bot", 0 for "full"). The homography
    was collected against the camera-local image, so we need to subtract
    the offset before projecting.
    """
    x1, y1, x2, y2 = frame_bbox
    x = (x1 + x2) / 2.0
    y = y2  # bottom of bbox
    # Determine which half the foot point is in. Because players cross the
    # midline, frame_bbox can straddle halves, but the foot point is
    # unambiguous.
    if "bot" in cam_split and y >= cam_split["bot"]:
        return x, y - cam_split["bot"], "bot"
    return x, y, "top" if "top" in cam_split else "full"


def ball_center_local(frame_bbox: list[float], cam_split: dict[str, int]) -> tuple[float, float, str]:
    """Return (x_img, y_img, camera) for the ball centroid in CAMERA-LOCAL coords."""
    x1, y1, x2, y2 = frame_bbox
    x = (x1 + x2) / 2.0
    y = (y1 + y2) / 2.0
    if "bot" in cam_split and y >= cam_split["bot"]:
        return x, y - cam_split["bot"], "bot"
    return x, y, "top" if "top" in cam_split else "full"


def image_size_split(calib: dict) -> dict[str, int]:
    """Return {camera → y-offset of that half in the full-frame image}.

    The calibration file records per-camera image_size (which is the size
    of the *half*, not the full frame). For "dual" we assume top above
    bot with top.height as the divider.
    """
    cams = calib.get("cameras", {})
    if "top" in cams and "bot" in cams:
        top_h = int(cams["top"].get("image_size", [0, 0])[1])
        return {"top": 0, "bot": top_h}
    if "full" in cams:
        return {"full": 0}
    # Best-effort fallback
    return {name: 0 for name in cams}


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

@dataclass
class ProjectionConfig:
    detections_path: Path
    ball_smoothed_path: Path | None
    ball_raw_path: Path | None
    team_labels_path: Path | None
    calibration_path: Path
    output_path: Path


def run(cfg: ProjectionConfig) -> None:
    if not cfg.calibration_path.exists():
        raise FileNotFoundError(
            f"{cfg.calibration_path} not found — run calibrate_match.py first."
        )
    if not cfg.detections_path.exists():
        raise FileNotFoundError(
            f"{cfg.detections_path} not found — run detect_track.py first."
        )

    homographies, lenses, calib = load_calibration(cfg.calibration_path)
    cam_split = image_size_split(calib)
    pitch = calib.get("pitch", {})
    half_L = pitch.get("length_m", 100.0) / 2.0
    half_W = pitch.get("width_m", 64.0) / 2.0

    team_labels = load_team_labels(cfg.team_labels_path)
    persons = load_jsonl(cfg.detections_path)

    # Prefer smoothed ball when available.
    ball_records: list[dict] = []
    ball_mode = "none"
    if cfg.ball_smoothed_path and cfg.ball_smoothed_path.exists():
        ball_records = load_jsonl(cfg.ball_smoothed_path)
        ball_mode = "smoothed"
    elif cfg.ball_raw_path and cfg.ball_raw_path.exists():
        ball_records = load_jsonl(cfg.ball_raw_path)
        ball_mode = "raw"

    print(f"project_to_pitch — Stage C")
    print(f"  calibration  : {cfg.calibration_path}")
    print(f"  pitch        : {pitch.get('length_m')}m × {pitch.get('width_m')}m")
    print(f"  cameras      : {list(homographies.keys())} "
          f"(splits {cam_split})")
    for cam_name, lens in lenses.items():
        print(f"    lens[{cam_name}]: model={lens.model}")
    print(f"  persons      : {len(persons)} detections")
    print(f"  team labels  : {len(team_labels)} tracks")
    print(f"  ball source  : {ball_mode} ({len(ball_records)} records)")
    print(f"  → {cfg.output_path}")

    # Index by frame. Keep time_s alongside because different streams may
    # have minor float differences; prefer person time_s when both present.
    by_frame_persons: dict[int, list[dict]] = {}
    for p in persons:
        by_frame_persons.setdefault(int(p["frame"]), []).append(p)

    by_frame_ball: dict[int, dict] = {}
    for b in ball_records:
        by_frame_ball[int(b["frame"])] = b  # last-write-wins; smoothed is dense

    all_frames = sorted(set(by_frame_persons) | set(by_frame_ball))

    cfg.output_path.parent.mkdir(parents=True, exist_ok=True)
    n_out = 0
    n_ball_in_pitch = 0
    n_players_in_pitch = 0

    def in_pitch(x_m: float, y_m: float, margin: float = 5.0) -> bool:
        return (-half_L - margin <= x_m <= half_L + margin
                and -half_W - margin <= y_m <= half_W + margin)

    with open(cfg.output_path, "w") as out_f:
        for frame in all_frames:
            frame_persons = by_frame_persons.get(frame, [])
            ball_rec = by_frame_ball.get(frame)

            # Prefer time_s from the person stream; fall back to ball.
            time_s = (
                frame_persons[0]["time_s"] if frame_persons
                else (ball_rec["time_s"] if ball_rec else frame / 30.0)
            )

            record: dict = {
                "frame": frame,
                "time_s": round(float(time_s), 3),
                "ball": None,
                "players": [],
            }

            # --- Ball projection ---
            if ball_rec is not None:
                cam = ball_rec.get("camera", "full")
                H = homographies.get(cam)
                if H is not None:
                    # Smoothed records carry (xy) in full-frame coords; raw
                    # records carry frame_bbox. Handle both.
                    if "xy" in ball_rec:
                        x_full, y_full = ball_rec["xy"]
                        # Convert full-frame → camera-local
                        y_off = cam_split.get(cam, 0)
                        x_local, y_local = x_full, y_full - y_off
                    else:
                        x_local, y_local, _ = ball_center_local(
                            ball_rec["frame_bbox"], cam_split
                        )
                    # Undistort BEFORE applying the homography. The H was fit
                    # on the undistorted view, so we must match.
                    lens = lenses.get(cam, _identity_lens())
                    x_local, y_local = undistort_pixel(lens, x_local, y_local)
                    x_m, y_m = project_point(H, x_local, y_local)
                    if in_pitch(x_m, y_m, margin=10.0):
                        n_ball_in_pitch += 1
                    record["ball"] = {
                        "xy_m": [round(x_m, 3), round(y_m, 3)],
                        "camera": cam,
                        "confidence": round(float(ball_rec.get("confidence", 0.0)), 4),
                        "observed": bool(ball_rec.get("observed", True)),
                    }

            # --- Person projection ---
            for p in frame_persons:
                cam = p["camera"]
                H = homographies.get(cam)
                if H is None:
                    continue
                # Person bbox can be CAMERA-LOCAL or frame-based depending on
                # the detect_track schema. We have both in the jsonl — use
                # camera-local `bbox` directly (simpler + already aligned to
                # the homography's input space).
                x1, y1, x2, y2 = p["bbox"]
                x_img = (x1 + x2) / 2.0
                y_img = y2  # foot point
                # Undistort BEFORE applying H (chain: raw pixel → undist → meters)
                lens = lenses.get(cam, _identity_lens())
                x_img, y_img = undistort_pixel(lens, x_img, y_img)
                x_m, y_m = project_point(H, x_img, y_img)
                if in_pitch(x_m, y_m, margin=5.0):
                    n_players_in_pitch += 1

                track_key = f"{cam}:{p['track_id']}" if p.get("track_id") is not None else None
                team_info = team_labels.get(track_key, {}) if track_key else {}

                record["players"].append({
                    "track_key": track_key,
                    "team": team_info.get("label", "unknown"),
                    "team_confidence": round(float(team_info.get("confidence", 0.0)), 4),
                    "xy_m": [round(x_m, 3), round(y_m, 3)],
                    "confidence": round(float(p.get("confidence", 0.0)), 4),
                    "camera": cam,
                })

            out_f.write(json.dumps(record) + "\n")
            n_out += 1

    print(f"  wrote {n_out} frame records")
    print(f"    ball in-pitch  : {n_ball_in_pitch}")
    print(f"    player in-pitch: {n_players_in_pitch}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    p.add_argument("--calibration", type=Path,
                   help="override output.calibration_json")
    p.add_argument("--detections", type=Path,
                   help="override output.detections_jsonl")
    p.add_argument("--ball-smoothed", type=Path,
                   help="override output.ball_smoothed_jsonl")
    p.add_argument("--ball-raw", type=Path,
                   help="override output.ball_jsonl (raw)")
    p.add_argument("--team-labels", type=Path,
                   help="team_labels.json path (default data/detections/team_labels.json)")
    p.add_argument("--output", type=Path,
                   help="override output.pitch_tracks_jsonl")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    with open(args.config) as f:
        raw = yaml.safe_load(f)
    out_cfg = raw.get("output", {})

    cfg = ProjectionConfig(
        detections_path=args.detections or Path(
            out_cfg.get("detections_jsonl", "data/detections/detections.jsonl")),
        ball_smoothed_path=args.ball_smoothed or Path(
            out_cfg.get("ball_smoothed_jsonl", "data/detections/ball_smoothed.jsonl")),
        ball_raw_path=args.ball_raw or Path(
            out_cfg.get("ball_jsonl", "data/detections/ball.jsonl")),
        team_labels_path=args.team_labels or Path("data/detections/team_labels.json"),
        calibration_path=args.calibration or Path(
            out_cfg.get("calibration_json", "data/calibration/match.json")),
        output_path=args.output or Path(
            out_cfg.get("pitch_tracks_jsonl", "data/detections/pitch_tracks.jsonl")),
    )

    print("project_to_pitch.py — Stage C")
    print(f"  detections   : {cfg.detections_path}")
    print(f"  ball (smooth): {cfg.ball_smoothed_path}")
    print(f"  ball (raw)   : {cfg.ball_raw_path}")
    print(f"  team labels  : {cfg.team_labels_path}")
    print(f"  calibration  : {cfg.calibration_path}")
    print(f"  output       : {cfg.output_path}")

    if args.dry_run:
        print("  [dry-run] exiting without projecting")
        return 0

    run(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
