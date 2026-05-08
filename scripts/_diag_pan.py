#!/usr/bin/env python3
"""
_diag_pan.py — figure out why the auto-pan looks frozen.

Reads the artifacts produced by the Phase 1 + Phase 2 pipeline (in whatever
combination of Parquet / JSONL they exist) and prints a one-screen
diagnosis. Four things can go wrong:

  1. Detector missed the ball almost entirely → ball.jsonl near-empty.
  2. Ball detections project off-pitch (extrinsics / H problem) → ball_pitch
     has observed=True rows but `xy_m` looks wrong.
  3. Too many coast rows → pan_controller went into `search` state and held
     last_seen_yaw for the duration.
  4. Yaw output is constant → controller logic bug or ball actually stayed
     in one place.

Usage:
    python scripts/_diag_pan.py
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import trackio  # noqa: E402


def _count_lines(p: Path) -> int:
    if not p.exists():
        return 0
    with open(p) as f:
        return sum(1 for line in f if line.strip())


def main():
    ball_jsonl = Path("data/detections/ball.jsonl")
    det_jsonl  = Path("data/detections/detections.jsonl")
    ball_pitch = Path("data/detections/ball_pitch.parquet")
    pan_csv    = Path("data/outputs/pan_track.csv")

    print("=" * 60)
    print("STAGE 0: detect_track outputs")
    print("=" * 60)
    print(f"  detections.jsonl : {_count_lines(det_jsonl):>8} rows")
    nb = _count_lines(ball_jsonl)
    print(f"  ball.jsonl       : {nb:>8} rows")
    if nb == 0:
        print("  DIAGNOSIS: YOLO saw no ball at all. Either:")
        print("    - the weights don't include COCO class 32, OR")
        print("    - ball_conf_threshold is too high (lower to 0.05 and retry), OR")
        print("    - the ball is smaller in 4K than the detector can handle.")
        print("    Confirm with: grep sports_ball data/logs/* (if detector logged it)")
        return

    # Inspect ball confidence distribution
    confs, cameras = [], Counter()
    with open(ball_jsonl) as f:
        for line in f:
            d = json.loads(line)
            confs.append(float(d.get("confidence", 0.0)))
            cameras[d.get("camera", "?")] += 1
    confs = np.array(confs)
    print(f"  ball confidence  : mean={confs.mean():.3f} "
          f"median={np.median(confs):.3f} max={confs.max():.3f}")
    print(f"  ball by camera   : {dict(cameras)}")

    print()
    print("=" * 60)
    print("STAGE 1: ball_track_pitch output")
    print("=" * 60)
    try:
        rows = trackio.read_all(ball_pitch)
    except Exception as e:
        print(f"  could not read {ball_pitch}: {e}")
        return
    if not rows:
        print("  ball_pitch is empty. Check ball_track_pitch's projection gate.")
        return
    n_obs  = sum(1 for r in rows if r.get("observed"))
    n_cst  = len(rows) - n_obs
    xs     = np.array([r["xy_m"][0] for r in rows])
    ys     = np.array([r["xy_m"][1] for r in rows])
    ts     = np.array([r["time_s"]   for r in rows])
    print(f"  rows             : {len(rows):>8}   observed: {n_obs}  coasted: {n_cst}")
    print(f"  time_s range     : [{ts.min():.2f}s .. {ts.max():.2f}s]")
    print(f"  x_m    range     : [{xs.min():.2f} .. {xs.max():.2f}]")
    print(f"  y_m    range     : [{ys.min():.2f} .. {ys.max():.2f}]")
    pct_obs = 100.0 * n_obs / len(rows)
    if pct_obs < 15:
        print(f"  FLAG: only {pct_obs:.0f}% of rows were observed — detector didn't")
        print(f"        find the ball often enough for the pan to lead the play.")
    if xs.max() - xs.min() < 5.0 and ys.max() - ys.min() < 5.0:
        print(f"  FLAG: ball xy_m barely moves (<5 m range). Either the projection")
        print(f"        pinned to one spot, or the ball truly sat still.")

    print()
    print("=" * 60)
    print("STAGE 2: pan_track.csv")
    print("=" * 60)
    if not pan_csv.exists():
        print(f"  {pan_csv} not found")
        return
    with open(pan_csv) as f:
        pan_rows = list(csv.DictReader(f))
    print(f"  rows             : {len(pan_rows)}")
    states = Counter(r["state"] for r in pan_rows)
    print(f"  state counts     : {dict(states)}")
    yaws = np.array([float(r["yaw_deg"])   for r in pan_rows])
    fovs = np.array([float(r["fov_x_deg"]) for r in pan_rows])
    aim_yaws = np.array([float(r["aim_yaw_deg"]) for r in pan_rows])
    print(f"  yaw_deg range    : [{yaws.min():+.2f} .. {yaws.max():+.2f}]   "
          f"(std={yaws.std():.2f})")
    print(f"  aim_yaw_deg range: [{aim_yaws.min():+.2f} .. {aim_yaws.max():+.2f}]   "
          f"(std={aim_yaws.std():.2f})")
    print(f"  fov_x_deg range  : [{fovs.min():.1f} .. {fovs.max():.1f}]")

    # Specific diagnosis
    if yaws.std() < 2.0 and aim_yaws.std() > 5.0:
        print("  FLAG: smoother flattened the yaw signal even though the raw aim")
        print("        yaw varied. Likely stuck in `search` state holding")
        print("        last_seen_yaw. Check state counts above.")
    if yaws.std() < 2.0 and aim_yaws.std() < 2.0:
        print("  FLAG: even raw aim_yaw barely moves. The ball is genuinely not")
        print("        moving in pitch coords — Stage-1 projection likely collapsed.")
    if states.get("search", 0) > 0.5 * len(pan_rows):
        print("  FLAG: >50% of rows are `search` state. Raise --search-after-s to")
        print("        something looser, or improve detector recall.")
    if states.get("search", 0) == 0 and yaws.std() < 2.0:
        print("  FLAG: yaw is flat but we're NOT in search mode. Controller bug.")
        print("        Inspect the first 20 rows of pan_track.csv by hand.")


if __name__ == "__main__":
    main()
