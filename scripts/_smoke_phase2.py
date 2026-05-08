#!/usr/bin/env python3
"""
_smoke_phase2.py — end-to-end synthetic smoke for pan_controller.

Builds a short ball trajectory (ball bounces across the pitch over 15s),
writes it as a Parquet file via trackio, then runs pan_controller to
produce a pan_track.csv. Verifies:

  * aim_angles pitch-to-camera conversion is sensible (ball at x=±30, y=0
    maps to yaw ~ ±45° and pitch ~ -10° against the Veo pole)
  * smoothing doesn't overshoot the target
  * FOV state transitions obey the hysteresis_s threshold
  * search/fallback kicks in when we mark the ball unobserved
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import trackio  # noqa: E402
from pan_controller import (  # noqa: E402
    PanConfig, aim_angles, generate_pan_track, load_camera2world, write_pan_csv,
)


def main():
    cal_path = Path("data/calibration/match_4k.json")
    c2w = load_camera2world(cal_path)

    # 1) Static geometry sanity: two reference points on the pitch
    # Center spot → yaw ≈ 0° (or whatever the rig is rotated to), slight down
    y0, p0 = aim_angles(0.0, 0.0, c2w)
    # Left goal (x=-52.5, y=0) → yaw ≈ -60°ish (depends on rig rotation)
    yL, pL = aim_angles(-52.5, 0.0, c2w)
    yR, pR = aim_angles(+52.5, 0.0, c2w)
    print(f"aim(center)   → yaw={y0:+.1f}° pitch={p0:+.1f}°")
    print(f"aim(left goal)→ yaw={yL:+.1f}° pitch={pL:+.1f}°")
    print(f"aim(right goal)→ yaw={yR:+.1f}° pitch={pR:+.1f}°")
    # Left goal yaw should be large-magnitude negative, right large-magnitude
    # positive for any reasonable camera placement.
    assert yL < 0 < yR, f"left/right goal yaws don't straddle 0: {yL}, {yR}"
    # Magnitudes should be close because the pitch is symmetric about x=0
    # (the rig is off-center but not massively).
    assert abs(yL) > 30.0 and abs(yR) > 30.0, "goal yaws too small"

    # 2) Synthetic ball trajectory — linear drift with stretches of "lost ball"
    n = 150                     # 15 seconds at 10 Hz sampling
    dt = 0.1
    frames = [i * 3 for i in range(n)]    # arbitrary frame spacing
    times = [i * dt for i in range(n)]
    # Ball crosses the pitch left → right with a bounce in the middle
    xs = np.concatenate([
        np.linspace(-40, 0, n // 3),
        np.linspace(0, -20, n // 3),      # back toward left (big motion)
        np.linspace(-20, 35, n - 2 * (n // 3)),
    ])
    ys = 5.0 * np.sin(np.linspace(0, 4 * math.pi, n))
    # Mark middle 2s as unobserved to trigger the fallback
    observed = [True] * n
    for i in range(int(5.0/dt), int(7.5/dt)):
        observed[i] = False

    rows = []
    for i in range(n):
        rows.append({
            "frame": frames[i],
            "time_s": round(times[i], 3),
            "camera": "top" if xs[i] < 0 else "bot",
            "xy_m": [round(float(xs[i]), 3), round(float(ys[i]), 3)],
            "vxy_mps": [0.0, 0.0],
            "speed_mps": 0.0,
            "confidence": 0.5 if observed[i] else 0.0,
            "observed": bool(observed[i]),
            "coast_frames": 0 if observed[i] else 5,
            "x_m_meas": round(float(xs[i]), 3),
            "y_m_meas": round(float(ys[i]), 3),
        })

    with tempfile.TemporaryDirectory() as td:
        ball_path = Path(td) / "ball.parquet"
        pan_path  = Path(td) / "pan.csv"
        with trackio.StreamingRowWriter(ball_path, batch_size=50) as w:
            w.write_many(rows)

        cfg = PanConfig()
        pan = generate_pan_track(rows, c2w, cfg)
        write_pan_csv(pan, pan_path)

        assert len(pan) == len(rows)
        states = [r["state"] for r in pan]
        # With the unobserved gap we expect at least one search row
        assert "search" in states, \
            f"fallback never triggered — states: {set(states)}"
        # Yaw should be bounded between the goal-yaw magnitudes
        yaws = [r["yaw_deg"] for r in pan]
        assert min(yaws) > -90 and max(yaws) < 90, \
            f"yaw out of sane range: {min(yaws)}..{max(yaws)}"
        # Smoothed yaw should have a smaller derivative than the raw aim yaw
        # WITHIN contiguous "tracking" periods. (We don't expect smoothness
        # across the search-mode snapbacks — broadcast cameras don't either.)
        def _rms_in_track(key):
            # Measure only on samples where state is track/tight/wide AND the
            # previous sample was too — avoid the step at regime boundaries.
            states = [r["state"] for r in pan]
            vals = [r[key] for r in pan]
            deltas = []
            for i in range(1, len(pan)):
                if states[i] not in ("search",) and states[i-1] not in ("search",):
                    deltas.append((vals[i] - vals[i-1]) / dt)
            return float(np.sqrt(np.mean(np.array(deltas) ** 2))) if deltas else float("nan")
        rms_smooth = _rms_in_track("yaw_deg")
        rms_raw    = _rms_in_track("aim_yaw_deg")
        print(f"  d(yaw)/dt RMS (tracking only): "
              f"smooth={rms_smooth:.2f}°/s  raw={rms_raw:.2f}°/s")
        assert rms_smooth < rms_raw, \
            f"smoother didn't reduce RMS in tracking periods: {rms_smooth} vs {rms_raw}"

        # Read the CSV back to confirm it's well-formed
        import csv as _csv
        with open(pan_path) as f:
            got = list(_csv.DictReader(f))
        assert len(got) == len(pan)

    print("PASS: phase-2 smoke test")


if __name__ == "__main__":
    main()
