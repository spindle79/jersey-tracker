#!/usr/bin/env python3
"""
_smoke_phase4.py — end-to-end synthetic exercise of analyze.py.

Builds a player_tracks.parquet + ball_pitch.parquet in a tmpdir, then
invokes each `--run` mode of analyze.py and checks the outputs exist and
have the right schema/contents.

Uses a simplified 22-player match over 30s. Player #9 (home) always
stays within 2 m of the ball, so off-ball distance should be near zero.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import trackio  # noqa: E402


def main():
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        player_path = tdp / "player_tracks.parquet"
        ball_path   = tdp / "ball_pitch.parquet"
        out_dir     = tdp / "analysis"
        cal_path    = tdp / "match.json"

        with open(cal_path, "w") as f:
            json.dump({"pitch": {"length_m": 100.0, "width_m": 64.0}}, f)

        # Build 22 players + 1 target attached to ball
        rng = np.random.default_rng(42)
        dt = 0.2
        T = np.arange(0, 30.01, dt)
        ball_x = -30 + 60 * (T / T[-1])
        ball_y = 5.0 * np.sin(2 * np.pi * T / 10.0)

        player_rows = []
        for team, pref in (("home", +0.0), ("away", +0.0)):
            for jersey in range(1, 12):
                uid = f"U{team}{jersey:02d}"
                x0 = rng.uniform(-40, 40)
                y0 = rng.uniform(-20, 20)
                # Players move slowly in a small circle around their rest position
                r = rng.uniform(3, 8)
                w = 2 * np.pi / rng.uniform(20, 40)
                for i, t in enumerate(T):
                    if team == "home" and jersey == 9:
                        # Target player: shadows the ball
                        x = ball_x[i] + rng.normal(0, 0.5)
                        y = ball_y[i] + rng.normal(0, 0.5)
                    else:
                        x = x0 + r * np.cos(w * t)
                        y = y0 + r * np.sin(w * t)
                    player_rows.append({
                        "time_s": round(float(t), 3),
                        "frame": int(i * 6),
                        "unified_id": uid,
                        "camera": "top" if x < 0 else "bot",
                        "raw_track_key": f"{team}:{jersey}",
                        "team": team,
                        "team_confidence": 0.85,
                        "jersey_num": jersey,
                        "jersey_confidence": 0.9,
                        "x_m": round(float(x), 3),
                        "y_m": round(float(y), 3),
                        "det_confidence": 0.7,
                    })
        with trackio.StreamingRowWriter(player_path, batch_size=1024) as w:
            w.write_many(player_rows)

        ball_rows = [
            {"frame": int(i*6), "time_s": round(float(t), 3), "camera": "top",
             "xy_m": [round(float(ball_x[i]),3), round(float(ball_y[i]),3)],
             "vxy_mps":[0.0,0.0], "speed_mps":2.0, "confidence":0.8,
             "observed":True, "coast_frames":0,
             "x_m_meas":round(float(ball_x[i]),3), "y_m_meas":round(float(ball_y[i]),3)}
            for i, t in enumerate(T)
        ]
        with trackio.StreamingRowWriter(ball_path, batch_size=1024) as w:
            w.write_many(ball_rows)

        def _run(*extra):
            r = subprocess.run(
                [sys.executable, str(HERE / "analyze.py"),
                 "--player-tracks", str(player_path),
                 "--ball-pitch",    str(ball_path),
                 "--calibration",   str(cal_path),
                 "--output-dir",    str(out_dir),
                 *extra],
                capture_output=True, text=True, check=False,
            )
            print(r.stdout.strip())
            if r.returncode != 0:
                print("STDERR:", r.stderr)
                raise SystemExit(f"analyze.py {extra} failed")

        _run("--run", "distance")
        dist_path = out_dir / "distance.parquet"
        assert dist_path.exists(), "distance output not written"
        dist_rows = trackio.read_all(dist_path)
        # 22 synthetic players; expect 22 rows
        assert len(dist_rows) == 22, f"expected 22, got {len(dist_rows)}"

        _run("--run", "heatmaps")
        heat_dir = out_dir / "heatmaps"
        # matplotlib may or may not be installed; either PNGs or npy files
        panels = list(heat_dir.rglob("*.png")) + list(heat_dir.rglob("*.npy"))
        assert panels, "no heatmap panels written"

        _run("--run", "offball", "--target-jersey", "9")
        ob_path = out_dir / "offball_9.parquet"
        assert ob_path.exists()
        ob_rows = trackio.read_all(ob_path)
        mean_dist = float(np.mean([r["dist_m"] for r in ob_rows]))
        assert mean_dist < 1.5, \
            f"target #9 should shadow ball; got mean off-ball dist {mean_dist:.2f}m"

        _run("--run", "events")
        ev_path = out_dir / "events.parquet"
        assert ev_path.exists()
        ev_rows = trackio.read_all(ev_path)
        # Ball moves steadily; at least one possession_start
        types = [r["type"] for r in ev_rows]
        assert "possession_start" in types, \
            f"expected a possession_start event; got types: {set(types)}"

        _run("--run", "formation")
        form_path = out_dir / "formations.json"
        assert form_path.exists()
        # Ball is always moving here so we won't hit quiescent windows;
        # just check the file is well-formed JSON.
        with open(form_path) as f:
            form = json.load(f)
        assert "majority" in form and "samples" in form

    print("PASS: phase-4 smoke test")


if __name__ == "__main__":
    main()
