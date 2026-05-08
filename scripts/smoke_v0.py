#!/usr/bin/env python3
"""
smoke_v0.py — end-to-end smoke test of the v0 data-contract chain.

Synthesizes fixture files, invokes stages B.5 → C → D → F3 as library calls,
and asserts the pipeline produces the expected outputs with the expected
schemas. Skips stage A (interactive) and stage B (needs YOLO + a real video).
Catches regressions where one script starts emitting a slightly-different
JSON shape than the next one expects.

Run from the repo root:
    python scripts/smoke_v0.py
Exits 0 on success, 1 on any assertion failure.
"""

from __future__ import annotations

import json
import sys
import tempfile
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cv2                                                            # noqa: E402
import numpy as np                                                    # noqa: E402

from ball_track import smooth_ball_stream, SmoothConfig               # noqa: E402
from project_to_pitch import run as project_run, ProjectionConfig     # noqa: E402
from possession import run as possession_run, PossessionConfig        # noqa: E402
from tactical_view import PitchDraw, run as tactical_run              # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def build_calibration(tmp: Path) -> Path:
    """Identity-ish homography that maps 1024x512 camera-local image to a
    100x64m pitch centered at origin."""
    src = np.array([[0, 0], [1024, 0], [1024, 512], [0, 512]], dtype=np.float32)
    dst = np.array([[-50, -32], [50, -32], [50, 32], [-50, 32]], dtype=np.float32)
    H, _ = cv2.findHomography(src, dst, method=0)
    calib = {
        "pitch": {"length_m": 100.0, "width_m": 64.0, "periods": []},
        "teams": {
            "home": {"display_name": "Home", "jersey_color": "#1f8a3a",
                     "goalkeeper_color": None},
            "away": {"display_name": "Away", "jersey_color": "#c0392b",
                     "goalkeeper_color": None},
        },
        "cameras": {
            "top": {"image_size": [1024, 512], "H": H.tolist(), "keypoints": []},
            "bot": {"image_size": [1024, 512], "H": H.tolist(), "keypoints": []},
        },
    }
    path = tmp / "match.json"
    path.write_text(json.dumps(calib))
    return path


def build_detections(tmp: Path, n_frames: int = 20, step: int = 5) -> Path:
    """A handful of tracks walking across the pitch on the top camera."""
    path = tmp / "detections.jsonl"
    lines = []
    for i in range(n_frames):
        frame = i * step
        t = frame / 30.0
        # Home #1 at (~-30 + i, 2 m).
        # Away #2 at (~-15 + i*0.5, -4 m).
        # Home #3 at (~-45 + i*0.3, 10 m) — farther from ball.
        for tid, x_m, y_m in [(1, -30 + i, 2), (2, -15 + i * 0.5, -4), (3, -45 + i * 0.3, 10)]:
            x_img = 512 + x_m * 1024 / 100.0
            y_img = 256 + y_m * 512 / 64.0
            lines.append(json.dumps({
                "frame": frame,
                "time_s": round(t, 3),
                "camera": "top",
                "track_id": tid,
                "bbox": [x_img - 10, y_img - 40, x_img + 10, y_img],   # foot at (x_img, y_img)
                "frame_bbox": [x_img - 10, y_img - 40, x_img + 10, y_img],
                "confidence": 0.9,
            }))
    path.write_text("\n".join(lines))
    return path


def build_ball(tmp: Path, n_frames: int = 20, step: int = 5) -> Path:
    """Ball moving in a straight line, detected every other sampled frame."""
    path = tmp / "ball.jsonl"
    lines = []
    for i in range(n_frames):
        if i % 2 == 1:
            continue
        frame = i * step
        t = frame / 30.0
        # Ball position in pitch meters, then projected into image.
        ball_x_m = -30 + i
        ball_y_m = 2
        x_img = 512 + ball_x_m * 1024 / 100.0
        y_img = 256 + ball_y_m * 512 / 64.0
        lines.append(json.dumps({
            "frame": frame,
            "time_s": round(t, 3),
            "camera": "top",
            "bbox": [x_img - 4, y_img - 4, x_img + 4, y_img + 4],
            "frame_bbox": [x_img - 4, y_img - 4, x_img + 4, y_img + 4],
            "confidence": 0.4,
            "source": "yolo26",
        }))
    path.write_text("\n".join(lines))
    return path


def build_team_labels(tmp: Path) -> Path:
    """Assign team labels for tracks 1, 2, 3."""
    path = tmp / "team_labels.json"
    path.write_text(json.dumps({
        "top:1": {"label": "home", "confidence": 0.9, "samples": 40,
                  "on_field_samples": 40, "off_field_samples": 0,
                  "mean_lab": [50, -30, 20]},
        "top:2": {"label": "away", "confidence": 0.85, "samples": 40,
                  "on_field_samples": 40, "off_field_samples": 0,
                  "mean_lab": [45, 30, 10]},
        "top:3": {"label": "home", "confidence": 0.88, "samples": 40,
                  "on_field_samples": 40, "off_field_samples": 0,
                  "mean_lab": [51, -29, 22]},
    }))
    return path


# ---------------------------------------------------------------------------
# Stage runners
# ---------------------------------------------------------------------------

def run_b5_ball_smooth(tmp: Path) -> Path:
    """Invoke ball_track's smoothing core, write ball_smoothed.jsonl."""
    from ball_track import load_ball_detections  # local import ok
    dets = load_ball_detections(tmp / "ball.jsonl")
    cfg = SmoothConfig(dt_s=5 / 30.0, gate_px=150, max_coast_frames=10)
    smoothed = smooth_ball_stream(dets, cfg)
    path = tmp / "ball_smoothed.jsonl"
    with open(path, "w") as f:
        for rec in smoothed:
            f.write(json.dumps(rec) + "\n")
    return path


def run_c_project(tmp: Path, det: Path, ball_smoothed: Path,
                   team: Path, calib: Path) -> Path:
    out = tmp / "pitch_tracks.jsonl"
    project_run(ProjectionConfig(
        detections_path=det,
        ball_smoothed_path=ball_smoothed,
        ball_raw_path=tmp / "ball.jsonl",
        team_labels_path=team,
        calibration_path=calib,
        output_path=out,
    ))
    return out


def run_d_possession(tmp: Path, pitch_tracks: Path) -> Path:
    out = tmp / "possession.jsonl"
    possession_run(pitch_tracks, out, PossessionConfig(
        on_ball_distance_m=2.0, contested_distance_m=3.0,
        loose_distance_m=5.0, smoothing_window_s=1.0,
    ))
    return out


def run_f3_tactical(tmp: Path, pitch_tracks: Path, possession: Path) -> Path:
    out = tmp / "tactical.mp4"
    pitch = PitchDraw(length_m=100.0, width_m=64.0, width_px=800, height_px=512)
    tactical_run(pitch_tracks, possession, out, pitch, output_fps=30, hud=True)
    return out


# ---------------------------------------------------------------------------
# Assertions
# ---------------------------------------------------------------------------

def assert_jsonl_nonempty(path: Path, label: str) -> list[dict]:
    assert path.exists(), f"{label} missing: {path}"
    text = path.read_text().strip()
    assert text, f"{label} is empty: {path}"
    records = [json.loads(line) for line in text.split("\n")]
    assert records, f"{label} has no records"
    return records


def assert_pitch_tracks_schema(records: list[dict]) -> None:
    first = records[0]
    for key in ("frame", "time_s", "ball", "players"):
        assert key in first, f"pitch_tracks missing key '{key}': {first}"
    assert isinstance(first["players"], list), "players must be a list"
    if first["ball"] is not None:
        assert "xy_m" in first["ball"], "ball.xy_m missing"
        assert len(first["ball"]["xy_m"]) == 2


def assert_possession_schema(records: list[dict]) -> None:
    first = records[0]
    for key in ("frame", "time_s", "state", "team", "possessor",
                "distance_m", "ball_xy_m"):
        assert key in first, f"possession missing key '{key}': {first}"
    for r in records:
        assert r["state"] in ("possession", "contested", "loose"), \
            f"bad state {r['state']!r}"


def assert_tactical_valid(path: Path) -> None:
    assert path.exists(), f"tactical.mp4 missing: {path}"
    sz = path.stat().st_size
    assert sz > 0, f"tactical.mp4 is empty ({sz} bytes)"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="smoke_v0_"))
    print(f"smoke_v0.py — running in {tmp}")

    try:
        calib = build_calibration(tmp)
        det = build_detections(tmp)
        ball = build_ball(tmp)
        team = build_team_labels(tmp)
        print(f"  fixtures OK (calib, {sum(1 for _ in open(det))} person dets, "
              f"{sum(1 for _ in open(ball))} ball dets)")

        ball_smoothed = run_b5_ball_smooth(tmp)
        smoothed_records = assert_jsonl_nonempty(ball_smoothed, "ball_smoothed.jsonl")
        print(f"  B.5 ball_track: {len(smoothed_records)} smoothed records")

        pitch_tracks = run_c_project(tmp, det, ball_smoothed, team, calib)
        pt_records = assert_jsonl_nonempty(pitch_tracks, "pitch_tracks.jsonl")
        assert_pitch_tracks_schema(pt_records)
        # Sanity: first frame should have 3 projected players (all fixtures
        # are on-pitch).
        first = pt_records[0]
        assert len(first["players"]) == 3, \
            f"expected 3 players frame 0, got {len(first['players'])}"
        print(f"  C   project:    {len(pt_records)} frames, "
              f"players={len(first['players'])}, ball={first['ball'] is not None}")

        possession_path = run_d_possession(tmp, pitch_tracks)
        p_records = assert_jsonl_nonempty(possession_path, "possession.jsonl")
        assert_possession_schema(p_records)
        # Home #1 is right next to the ball; expect home possession on first frame.
        assert p_records[0]["team"] == "home", \
            f"expected home possession frame 0, got {p_records[0]}"
        print(f"  D   possession: {len(p_records)} records, "
              f"frame-0 team={p_records[0]['team']}, state={p_records[0]['state']}")

        tactical = run_f3_tactical(tmp, pitch_tracks, possession_path)
        assert_tactical_valid(tactical)
        print(f"  F3  tactical:   {tactical} ({tactical.stat().st_size} bytes)")

        print("\nsmoke_v0 OK — data contracts hold end-to-end.")
        return 0

    except AssertionError as e:
        print(f"\nASSERTION FAILED: {e}", file=sys.stderr)
        return 1
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
