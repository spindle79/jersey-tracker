#!/usr/bin/env python3
"""
pan_controller.py — Phase 2: generate a per-frame (yaw, pitch, fov) track
that aims the virtual camera at the ball.

Reads ball pitch coords from Phase 1's `ball_pitch.parquet` (or JSONL) and
writes a `pan_track.csv` with columns:

    frame,time_s,yaw_deg,pitch_deg,fov_x_deg,fov_y_deg,state

`stitch_pano_video.py --pan-csv` consumes this to render the auto-pan match.

## Pipeline

    ball (x_m, y_m)  ──▶  aim_angles(ball → camera_frame)
                          └── yaw_raw_deg
                          └── pitch_raw_deg
                     ──▶  smooth(raw_angles)        # 2-rate low-pass
                     ──▶  decide_fov(zoom_demand)   # hysteresis
                     ──▶  fallback(ball_confidence) # >2s drop → widen

The key geometry is in `aim_angles`. Everything else is a 1-D controller
over time that keeps the camera from snapping around on ball-tracker noise.

## Design notes

**Aim reference frame.** `stitch_pano_video.py` builds a virtual camera
whose 0° yaw is the rig's camera-frame +Z axis (forward). Yaw rotates
about world +Y (gravity), pitch tilts about camera +X. Reading the stitch
code, `cylindrical`/`panini`/`pinhole` all share this convention — `lon`
is yaw in the rig frame, `lat` is pitch. So aim_angles returns values
that can be passed straight to stitch_pano_video.

**Two-rate smoother.** The ball tracker has both high-frequency jitter
(~1-3 m RMS per sample from YOLO center-jitter + H residual) AND
occasional fast real-world motion (a shot crosses the pitch in <1s). A
single LPF can't do both. We use two cascaded first-order lowpasses with
different time constants:
  - fast: τ = 0.3 s — removes sample-to-sample jitter
  - slow: τ = 2.0 s — sets the "how fast should the camera follow"
gate.
After the slow stage, we add a small amount of the fast residual back in
so single shots don't feel sluggish. This is an approximation of what
broadcast cameras do naturally through the operator's hand.

**FOV hysteresis.** We don't want the zoom to pump. Rule:
  - If ball has been within ±15 m of its 5-s-smoothed position →
    TIGHT FOV (50° × 28°), matching the RIGHT preset.
  - If ball motion is larger (transition play) →
    WIDE FOV (100° × 35°), matching CENTER.
  - State change only after 3 s in the new regime.

**Fallback.** When ball confidence < 0.1 for >2 s:
  - Camera holds last smoothed yaw, 0 pitch offset
  - FOV widens to "search" (120° × 60°)
  - Resumes on next confident ball
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import trackio  # noqa: E402


# ---------------------------------------------------------------------------
# Geometry — world point → virtual-camera yaw/pitch
# ---------------------------------------------------------------------------

def world_to_camera(
    x_m: float, y_m: float, z_m: float,
    camera2world: np.ndarray,
) -> np.ndarray:
    """Apply inverse camera2world to a world point.

    `camera2world` is the 4×4 rigid transform that maps camera-frame points
    INTO the world frame. To go the other way, we need the inverse.
    """
    p_w = np.array([x_m, y_m, z_m, 1.0])
    # Inverse of a rigid transform: R^T, -R^T·t
    R = camera2world[:3, :3]
    t = camera2world[:3, 3]
    R_inv = R.T
    t_inv = -R_inv @ t
    p_c = R_inv @ p_w[:3] + t_inv
    return p_c


def aim_angles(
    ball_x_m: float, ball_y_m: float,
    camera2world: np.ndarray,
    ball_height_m: float = 0.0,
) -> tuple[float, float]:
    """Return (yaw_deg, pitch_deg) the virtual camera should aim at.

    Conventions (matched to stitch_pano_video.gen_rays):
      * yaw = 0 → camera-frame +Z (forward)
      * +yaw → camera-frame +X (to camera's right)
      * pitch = 0 → horizontal; +pitch = up

    Pitch convention: project_to_pitch uses x_m=world X (length) and
    y_m=world Z (width). Ball height lives on world +Y (but with Veo's
    convention Y=down, so a ball at ground-level is Y=0 and airborne is Y<0).
    For now we set ball_height_m=0.
    """
    # project_to_pitch convention: pitch-coord (x_m, y_m) ↦ world (X, 0, Z)
    world_y = -ball_height_m  # Veo: Y is gravity-down
    p_cam = world_to_camera(ball_x_m, world_y, ball_y_m, camera2world)
    x_c, y_c, z_c = p_cam
    # Rotation about +Y (camera-frame Y is close to world gravity by
    # construction for Veo) gives yaw:
    yaw_rad = math.atan2(x_c, z_c)
    # Pitch is how far below the horizontal the ray is. stitch uses
    # `-sin(lat) = ray_cam[1]` so positive lat = up = camera Y negative.
    hxz = math.hypot(x_c, z_c)
    pitch_rad = math.atan2(-y_c, hxz)
    return math.degrees(yaw_rad), math.degrees(pitch_rad)


# ---------------------------------------------------------------------------
# Two-rate smoothing
# ---------------------------------------------------------------------------

class LowPass1D:
    """Scalar first-order lowpass: y[n] = y[n-1] + α·(x - y[n-1])"""

    def __init__(self, tau_s: float, init: float | None = None) -> None:
        self.tau_s = tau_s
        self.y: float | None = init

    def step(self, x: float, dt_s: float) -> float:
        if self.y is None:
            self.y = x
            return x
        alpha = 1.0 - math.exp(-dt_s / max(self.tau_s, 1e-6))
        self.y = self.y + alpha * (x - self.y)
        return self.y

    def set(self, x: float) -> None:
        self.y = x


@dataclass
class PanState:
    yaw_deg: float
    pitch_deg: float
    fov_x_deg: float
    fov_y_deg: float
    state: str     # "track" | "search"


@dataclass
class PanConfig:
    # Smoothing time constants (seconds)
    tau_fast_s: float = 0.3
    tau_slow_s: float = 2.0
    fast_bleed: float = 0.3       # how much fast residual to add back
    # FOV hysteresis thresholds
    tight_fov_x: float = 55.0     # tight (broadcast close-up): yaw FOV
    tight_fov_y: float = 31.0
    wide_fov_x: float = 100.0
    wide_fov_y: float = 35.0
    search_fov_x: float = 120.0
    search_fov_y: float = 60.0
    # Motion magnitude (deg/s of yaw change over 2s) below which we go tight
    tight_motion_thresh_deg_s: float = 8.0
    hysteresis_s: float = 3.0
    # Fallback
    min_confidence: float = 0.1
    search_after_s: float = 2.0


def generate_pan_track(
    ball_rows: list[dict],
    camera2world: np.ndarray,
    cfg: PanConfig = PanConfig(),
) -> list[dict]:
    """Walk the ball trajectory at sample cadence and emit a pan row per sample.

    Per-row schema:
        { frame, time_s, yaw_deg, pitch_deg, fov_x_deg, fov_y_deg,
          state, ball_x_m, ball_y_m, observed }

    `time_s` is carried through exactly from the input so downstream can
    join per-frame. We DO NOT re-interpolate to source-video fps — that's
    the renderer's job (the pan track is sparse, at fps_sample cadence,
    and stitch_pano_video will linearly interp between adjacent rows).
    """
    out: list[dict] = []
    if not ball_rows:
        return out

    # Pre-compute aim angles for every row. We'll smooth afterwards.
    rows = sorted(ball_rows, key=lambda r: r["time_s"])
    aim_yaw = []
    aim_pitch = []
    for r in rows:
        x_m, y_m = r["xy_m"]
        yd, pd = aim_angles(float(x_m), float(y_m), camera2world)
        aim_yaw.append(yd)
        aim_pitch.append(pd)
    aim_yaw = np.array(aim_yaw)
    aim_pitch = np.array(aim_pitch)

    # --- 1) Smooth yaw and pitch with the two-rate structure ---
    lp_yaw_fast = LowPass1D(cfg.tau_fast_s, init=aim_yaw[0])
    lp_yaw_slow = LowPass1D(cfg.tau_slow_s, init=aim_yaw[0])
    lp_pitch_fast = LowPass1D(cfg.tau_fast_s, init=aim_pitch[0])
    lp_pitch_slow = LowPass1D(cfg.tau_slow_s, init=aim_pitch[0])

    yaw_smooth = np.zeros_like(aim_yaw)
    pitch_smooth = np.zeros_like(aim_pitch)

    # Track lost state for the fallback pass
    last_seen_t = rows[0]["time_s"]
    last_seen_yaw = aim_yaw[0]
    was_in_search = False  # reset filters cleanly when we come out of search

    # FOV hysteresis: state transitions only after `hysteresis_s` in a regime.
    regime = "tight"
    regime_entered_t = rows[0]["time_s"]

    for i, r in enumerate(rows):
        t = r["time_s"]
        # dt from previous sample. For the first sample, dt=0 which sets the
        # filter to the initial value (already done above).
        dt = t - rows[i-1]["time_s"] if i > 0 else 0.0

        confident = (
            bool(r.get("observed", True))
            and float(r.get("confidence", 0)) >= cfg.min_confidence
        )

        if confident:
            # If we're resuming after a long search, teleport the filters to
            # the current aim rather than letting them catch up with one big
            # lurch. Broadcast cameras do exactly this — when the operator
            # re-acquires the ball after losing it, the pan snaps to the new
            # position rather than sweeping through everywhere they were
            # while lost.
            if was_in_search:
                lp_yaw_slow.set(aim_yaw[i])
                lp_yaw_fast.set(aim_yaw[i])
                lp_pitch_slow.set(aim_pitch[i])
                lp_pitch_fast.set(aim_pitch[i])
                was_in_search = False
            last_seen_t = t
            last_seen_yaw = aim_yaw[i]
            # 2-stage: slow filter is the camera's "intent" trajectory; fast
            # adds a small amount of the quick residual back in.
            y_slow = lp_yaw_slow.step(aim_yaw[i], dt)
            y_fast = lp_yaw_fast.step(aim_yaw[i], dt)
            p_slow = lp_pitch_slow.step(aim_pitch[i], dt)
            p_fast = lp_pitch_fast.step(aim_pitch[i], dt)
            yaw_smooth[i] = y_slow + cfg.fast_bleed * (y_fast - y_slow)
            pitch_smooth[i] = p_slow + cfg.fast_bleed * (p_fast - p_slow)
        else:
            # Coast: hold slow filter, no input.  `step(x=prev, dt)` keeps it flat.
            y_slow = lp_yaw_slow.y if lp_yaw_slow.y is not None else 0.0
            p_slow = lp_pitch_slow.y if lp_pitch_slow.y is not None else 0.0
            yaw_smooth[i] = y_slow
            pitch_smooth[i] = p_slow
            # Fast filter decays toward slow
            if lp_yaw_fast.y is not None:
                lp_yaw_fast.step(y_slow, dt)
            if lp_pitch_fast.y is not None:
                lp_pitch_fast.step(p_slow, dt)
            if (t - last_seen_t) > cfg.search_after_s:
                was_in_search = True

        # --- 2) Decide FOV state ---
        # yaw motion magnitude over the last 2s — approximate from the
        # filtered signals' short-term derivative.
        if i >= 2:
            dt_window = rows[i]["time_s"] - rows[max(0, i-6)]["time_s"]
            if dt_window > 0.5:
                dyaw = yaw_smooth[i] - yaw_smooth[max(0, i-6)]
                motion_deg_s = abs(dyaw) / dt_window
            else:
                motion_deg_s = 0.0
        else:
            motion_deg_s = 0.0

        want_tight = motion_deg_s < cfg.tight_motion_thresh_deg_s
        want_regime = "tight" if want_tight else "wide"

        # Hysteresis: switch only after the new regime has been wanted for
        # `hysteresis_s`
        if want_regime != regime:
            if (t - regime_entered_t) >= cfg.hysteresis_s:
                regime = want_regime
                regime_entered_t = t
        else:
            regime_entered_t = t  # reset on agreement

        # --- 3) Search-mode fallback when we've lost the ball too long ---
        if not confident and (t - last_seen_t) > cfg.search_after_s:
            state_label = "search"
            fov_x = cfg.search_fov_x
            fov_y = cfg.search_fov_y
            yaw_out = last_seen_yaw  # hold last known, no pitch offset
            pitch_out = 0.0
        else:
            state_label = regime
            if regime == "tight":
                fov_x, fov_y = cfg.tight_fov_x, cfg.tight_fov_y
            else:
                fov_x, fov_y = cfg.wide_fov_x, cfg.wide_fov_y
            yaw_out = float(yaw_smooth[i])
            pitch_out = float(pitch_smooth[i])

        out.append({
            "frame": int(r["frame"]),
            "time_s": round(float(t), 3),
            "yaw_deg": round(yaw_out, 3),
            "pitch_deg": round(pitch_out, 3),
            "fov_x_deg": round(float(fov_x), 2),
            "fov_y_deg": round(float(fov_y), 2),
            "state": state_label,
            "ball_x_m": round(float(r["xy_m"][0]), 3),
            "ball_y_m": round(float(r["xy_m"][1]), 3),
            "observed": bool(r.get("observed", True)),
            "aim_yaw_deg": round(float(aim_yaw[i]), 3),
            "aim_pitch_deg": round(float(aim_pitch[i]), 3),
        })
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def load_camera2world(calib_path: Path) -> np.ndarray:
    with open(calib_path) as f:
        calib = json.load(f)
    cams = calib.get("cameras", {})
    for cam in cams.values():
        c2w = cam.get("lens", {}).get("camera2world")
        if c2w:
            return np.array(c2w, dtype=np.float64)
    raise RuntimeError(f"No camera2world in {calib_path}")


def write_pan_csv(rows: list[dict], path: Path) -> None:
    """CSV for stitch_pano_video consumption — header as documented above."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "frame", "time_s", "yaw_deg", "pitch_deg", "fov_x_deg", "fov_y_deg",
        "state", "ball_x_m", "ball_y_m", "observed",
        "aim_yaw_deg", "aim_pitch_deg",
    ]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fieldnames})


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--ball", type=Path,
                   default=Path("data/detections/ball_pitch.parquet"),
                   help="Phase-1 ball trajectory (Parquet or JSONL)")
    p.add_argument("--calibration", type=Path,
                   default=Path("data/calibration/match_4k.json"),
                   help="match.json with camera2world")
    p.add_argument("--output", type=Path,
                   default=Path("data/outputs/pan_track.csv"),
                   help="CSV for stitch_pano_video --pan-csv")
    p.add_argument("--tau-fast", type=float, default=0.3)
    p.add_argument("--tau-slow", type=float, default=2.0)
    p.add_argument("--tight-fov-x", type=float, default=55.0)
    p.add_argument("--wide-fov-x",  type=float, default=100.0)
    p.add_argument("--motion-thresh-deg-s", type=float, default=8.0)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    # Accept either the .parquet path or its .jsonl sibling (fallback when
    # pyarrow wasn't installed when ball_track_pitch ran).
    ball_resolved = trackio.resolve_existing(args.ball)
    if not ball_resolved.exists():
        print(f"[pan_controller] ball trajectory missing: {args.ball} "
              f"(also tried {ball_resolved})")
        return 1
    if not args.calibration.exists():
        print(f"[pan_controller] calibration missing: {args.calibration}")
        return 1

    ball_rows = trackio.read_all(ball_resolved)
    print(f"pan_controller: loaded {len(ball_rows)} ball rows from {ball_resolved}")

    c2w = load_camera2world(args.calibration)
    cfg = PanConfig(
        tau_fast_s=args.tau_fast, tau_slow_s=args.tau_slow,
        tight_fov_x=args.tight_fov_x, wide_fov_x=args.wide_fov_x,
        tight_motion_thresh_deg_s=args.motion_thresh_deg_s,
        # Wide is asymmetric ratio; keep the y in proportion.
        tight_fov_y=args.tight_fov_x * 9.0 / 16.0,
        wide_fov_y=35.0,
    )
    pan = generate_pan_track(ball_rows, c2w, cfg)
    write_pan_csv(pan, args.output)

    n_tight = sum(1 for r in pan if r["state"] == "tight")
    n_wide  = sum(1 for r in pan if r["state"] == "wide")
    n_srch  = sum(1 for r in pan if r["state"] == "search")
    print(f"  state counts: tight={n_tight}  wide={n_wide}  search={n_srch}")
    print(f"  wrote {len(pan)} rows → {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
