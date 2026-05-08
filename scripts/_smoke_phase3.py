#!/usr/bin/env python3
"""
_smoke_phase3.py — synthetic test of cross_lens_merge + export_player_tracks.

Builds a pitch_tracks.jsonl where two raw track keys (`top:5` and `bot:12`)
represent the same player crossing from left to right; cross_lens_merge
should fuse them into one unified ID, and export_player_tracks should emit
a Parquet with the unified column and no duplication.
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
        pt_path = tdp / "pitch_tracks.jsonl"
        unify_path = tdp / "track_unification.json"
        teams_path = tdp / "team_labels.json"
        jerseys_path = tdp / "jersey_numbers.json"
        out_path = tdp / "player_tracks.parquet"

        # Build a synthetic pitch_tracks.jsonl
        # Player A: track_key top:5, moves from (-10, 0) to (+2, 0) over 0..5s
        # Player A: track_key bot:12, continues (+2, 0) to (+10, 0) over 5..10s
        #   (a handoff with <1.5s gap — should merge)
        # Player B: track_key top:7, sits at (-20, -20) for the whole 10s (no merge)
        records = []
        dt = 0.2
        for i in range(int(10.0/dt) + 1):
            t = i * dt
            players = []
            if t <= 5.0:
                x = -10 + 12 * (t / 5.0)
                players.append({
                    "track_key": "top:5",
                    "team": "home", "team_confidence": 0.8,
                    "xy_m": [round(x, 3), 0.0],
                    "confidence": 0.8, "camera": "top",
                })
            if t >= 5.1:
                x = 2 + 8 * ((t - 5.0) / 5.0)
                players.append({
                    "track_key": "bot:12",
                    "team": "home", "team_confidence": 0.8,
                    "xy_m": [round(x, 3), 0.0],
                    "confidence": 0.8, "camera": "bot",
                })
            # Player B
            players.append({
                "track_key": "top:7",
                "team": "away", "team_confidence": 0.9,
                "xy_m": [-20.0, -20.0],
                "confidence": 0.7, "camera": "top",
            })
            records.append({
                "frame": i * 6, "time_s": round(t, 3),
                "ball": None, "players": players,
            })

        with open(pt_path, "w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

        # Team labels (standard post-team_classify format)
        with open(teams_path, "w") as f:
            json.dump({
                "top:5":  {"label": "home", "confidence": 0.85, "samples": 12},
                "bot:12": {"label": "home", "confidence": 0.90, "samples": 9},
                "top:7":  {"label": "away", "confidence": 0.95, "samples": 10},
            }, f)

        # Jersey numbers (post jersey_ocr format)
        with open(jerseys_path, "w") as f:
            json.dump({
                "top:5":  {"number": 9,  "confidence": 0.82},
                "bot:12": {"number": 9,  "confidence": 0.75},
                "top:7":  {"number": 22, "confidence": 0.88},
            }, f)

        # Run cross_lens_merge
        r1 = subprocess.run(
            [sys.executable, str(HERE / "cross_lens_merge.py"),
             "--pitch-tracks", str(pt_path),
             "--output", str(unify_path)],
            capture_output=True, text=True, check=False,
        )
        print(r1.stdout)
        if r1.returncode != 0:
            print("STDERR:", r1.stderr)
            raise SystemExit("cross_lens_merge failed")

        with open(unify_path) as f:
            unification = json.load(f)
        print("  unification map:", unification["map"])
        # top:5 and bot:12 should have the same unified ID
        assert unification["map"]["top:5"] == unification["map"]["bot:12"], \
            "handoff didn't fuse top:5 and bot:12"
        assert unification["map"]["top:7"] != unification["map"]["top:5"], \
            "top:7 (different player) was wrongly merged"

        # Run export_player_tracks
        r2 = subprocess.run(
            [sys.executable, str(HERE / "export_player_tracks.py"),
             "--pitch-tracks", str(pt_path),
             "--unification", str(unify_path),
             "--team-labels", str(teams_path),
             "--jersey-numbers", str(jerseys_path),
             "--output", str(out_path)],
            capture_output=True, text=True, check=False,
        )
        print(r2.stdout)
        if r2.returncode != 0:
            print("STDERR:", r2.stderr)
            raise SystemExit("export_player_tracks failed")

        # Verify the Parquet schema/content
        rows = trackio.read_all(out_path)
        assert len(rows) > 0
        uids = {r["unified_id"] for r in rows}
        # There are two distinct players in total (A merged, B alone)
        assert len(uids) == 2, f"expected 2 unified IDs, got {len(uids)}: {uids}"
        # Verify jersey numbers came through
        a_rows = [r for r in rows if r["unified_id"] == unification["map"]["top:5"]]
        assert all(r["jersey_num"] == 9 for r in a_rows), \
            "player A's jersey number didn't transfer"
        b_rows = [r for r in rows if r["unified_id"] == unification["map"]["top:7"]]
        assert all(r["jersey_num"] == 22 for r in b_rows), \
            "player B's jersey number didn't transfer"
        print(f"  {len(rows)} rows, {len(uids)} unified IDs, jersey numbers joined ✓")

    print("PASS: phase-3 smoke test")


if __name__ == "__main__":
    main()
