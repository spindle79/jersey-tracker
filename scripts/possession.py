#!/usr/bin/env python3
"""
possession.py — per-frame possession attribution (Stage D of gameplay analysis).

Reads `pitch_tracks.jsonl` (projected player + ball positions in meters)
and emits `possession.jsonl` — one record per sampled frame with:
  - state: "possession" | "contested" | "loose"
  - team: "home" | "away" | null
  - possessor: "camera:track_id" | null
  - distance_m: nearest-player-to-ball distance
  - ball_xy_m: ball position (passed through)

The rule is simple and explainable:
  1. No ball (null ball_xy_m) → state="loose", team=None.
  2. Nearest on-field player is within `on_ball_distance_m` → that player
     possesses; state="possession", team=that player's team.
  3. If two players of DIFFERENT teams are both within
     `contested_distance_m` → state="contested", team=None.
  4. If nearest player is farther than `loose_distance_m` → state="loose".
  5. In between on_ball and loose — treat as "possession" by nearest but
     with weaker confidence (kept simple for v0; no confidence field yet).

Then a median-filter smoothing pass over `smoothing_window_s` seconds
removes single-frame flickers between teams. This is crucial because ball
position jitters +/- 1–2m and a rule-based nearest-player has borderline
cases that would otherwise flip team possession every other frame.

Not here:
  - Goalkeeper weighting (GK is always near goal, shouldn't dominate
    possession stats)
  - Cross-camera continuity (track_key top:17 ≠ bot:17 even if same player
    — possession segments will break at the midline until re-ID lands)
  - Ball-motion-aware handoff (possessor changes only if new player stays
    within gate for N frames) — will add in v1 if flicker persists after
    median smoothing.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import yaml


# ---------------------------------------------------------------------------
# Distance helpers
# ---------------------------------------------------------------------------

def dist_m(a: list[float], b: list[float]) -> float:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    return (dx * dx + dy * dy) ** 0.5


# ---------------------------------------------------------------------------
# Rule engine
# ---------------------------------------------------------------------------

@dataclass
class PossessionConfig:
    on_ball_distance_m: float = 2.0
    contested_distance_m: float = 3.0
    loose_distance_m: float = 5.0
    smoothing_window_s: float = 1.0


def attribute_frame(
    ball_xy: list[float] | None,
    players: list[dict],
    cfg: PossessionConfig,
) -> dict:
    """Return a single possession record for one frame.

    `players` is the pitch_tracks record's players list — each has
    {track_key, team, xy_m, ...}. Players with team="sideline" or "ref"
    are ignored; team="unknown" is kept so we don't silently drop
    ambiguous players (they'll show up in possessor but team=None).
    """
    if ball_xy is None:
        return {
            "state": "loose",
            "team": None,
            "possessor": None,
            "distance_m": None,
            "ball_xy_m": None,
        }

    on_field = [
        p for p in players
        if p.get("team") not in ("sideline", "ref")
        and p.get("xy_m") is not None
    ]
    if not on_field:
        return {
            "state": "loose",
            "team": None,
            "possessor": None,
            "distance_m": None,
            "ball_xy_m": ball_xy,
        }

    # Precompute (player, distance) sorted ascending.
    ranked = sorted(
        ((p, dist_m(ball_xy, p["xy_m"])) for p in on_field),
        key=lambda pair: pair[1],
    )
    nearest, d_near = ranked[0]

    if d_near > cfg.loose_distance_m:
        return {
            "state": "loose",
            "team": None,
            "possessor": None,
            "distance_m": round(d_near, 2),
            "ball_xy_m": ball_xy,
        }

    # Contested check: look at second-nearest; if different team and within
    # contested_distance_m of the ball, call it contested.
    if len(ranked) > 1:
        second, d_second = ranked[1]
        if (d_second <= cfg.contested_distance_m
                and second.get("team") != nearest.get("team")
                and nearest.get("team") in ("home", "away")
                and second.get("team") in ("home", "away")):
            return {
                "state": "contested",
                "team": None,
                "possessor": None,
                "distance_m": round(d_near, 2),
                "ball_xy_m": ball_xy,
            }

    nearest_team = nearest.get("team")
    return {
        "state": "possession",
        "team": nearest_team if nearest_team in ("home", "away") else None,
        "possessor": nearest.get("track_key"),
        "distance_m": round(d_near, 2),
        "ball_xy_m": ball_xy,
    }


# ---------------------------------------------------------------------------
# Median smoothing
# ---------------------------------------------------------------------------

def smooth_team(
    records: list[dict],
    window_s: float,
    times_s: list[float],
) -> list[dict]:
    """Median-filter the `team` field over a +/- window_s/2 window.

    Only the team label is smoothed; state and possessor follow the
    smoothed team deterministically (state="possession" when team is
    non-null, otherwise keep the raw state).
    """
    if window_s <= 0 or not records:
        return records

    half_w = window_s / 2.0
    smoothed: list[dict] = []

    # Two-pointer window
    left = 0
    right = 0
    for i, (rec, t) in enumerate(zip(records, times_s)):
        while left < len(times_s) and times_s[left] < t - half_w:
            left += 1
        while right < len(times_s) and times_s[right] <= t + half_w:
            right += 1
        window = records[left:right]
        teams = [r["team"] for r in window if r["team"] in ("home", "away")]
        if not teams:
            smoothed.append(dict(rec))
            continue
        counts = Counter(teams)
        # If the majority team in the window is different from this frame's
        # raw label, override it. Otherwise leave the raw label alone.
        winner, win_count = counts.most_common(1)[0]
        # Require a genuine majority (>= half the team-labeled frames in
        # window). Ties break toward the raw label to avoid flip-flop.
        if win_count * 2 > len(teams):
            new = dict(rec)
            if winner != rec["team"]:
                new["team"] = winner
                # If the rule engine emitted "contested" but the window
                # consensus is a single team, promote to possession with
                # possessor=None (we don't have a specific possessor from
                # the smoothing layer).
                if new["state"] == "contested":
                    new["state"] = "possession"
                    new["possessor"] = None
            smoothed.append(new)
        else:
            smoothed.append(dict(rec))
    return smoothed


# ---------------------------------------------------------------------------
# I/O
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


def run(pitch_tracks_path: Path, out_path: Path, cfg: PossessionConfig) -> None:
    tracks = load_jsonl(pitch_tracks_path)
    if not tracks:
        print(f"[possession] {pitch_tracks_path} is empty")
        return

    raw_records: list[dict] = []
    times_s: list[float] = []
    for rec in tracks:
        ball = rec.get("ball")
        ball_xy = ball["xy_m"] if ball else None
        players = rec.get("players", [])
        poss = attribute_frame(ball_xy, players, cfg)
        poss["frame"] = rec["frame"]
        poss["time_s"] = rec["time_s"]
        raw_records.append(poss)
        times_s.append(float(rec["time_s"]))

    smoothed = smooth_team(raw_records, cfg.smoothing_window_s, times_s)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for rec in smoothed:
            # Write frame/time first for jq-friendliness.
            ordered = {
                "frame": rec["frame"],
                "time_s": rec["time_s"],
                "state": rec["state"],
                "team": rec["team"],
                "possessor": rec["possessor"],
                "distance_m": rec["distance_m"],
                "ball_xy_m": rec["ball_xy_m"],
            }
            f.write(json.dumps(ordered) + "\n")

    # Summary stats
    n = len(smoothed)
    n_home = sum(1 for r in smoothed if r["team"] == "home")
    n_away = sum(1 for r in smoothed if r["team"] == "away")
    n_contested = sum(1 for r in smoothed if r["state"] == "contested")
    n_loose = sum(1 for r in smoothed if r["state"] == "loose")

    print(f"possession.py — Stage D")
    print(f"  input         : {pitch_tracks_path}")
    print(f"  output        : {out_path}")
    print(f"  frames        : {n}")
    print(f"  home poss.    : {n_home} ({100*n_home/n:.1f}%)")
    print(f"  away poss.    : {n_away} ({100*n_away/n:.1f}%)")
    print(f"  contested     : {n_contested} ({100*n_contested/n:.1f}%)")
    print(f"  loose         : {n_loose} ({100*n_loose/n:.1f}%)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    p.add_argument("--input", type=Path,
                   help="override output.pitch_tracks_jsonl")
    p.add_argument("--output", type=Path,
                   help="override output.possession_jsonl")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    with open(args.config) as f:
        raw = yaml.safe_load(f)
    out_cfg = raw.get("output", {})
    poss_cfg = raw.get("possession", {})

    in_path = args.input or Path(
        out_cfg.get("pitch_tracks_jsonl", "data/detections/pitch_tracks.jsonl"))
    out_path = args.output or Path(
        out_cfg.get("possession_jsonl", "data/events/possession.jsonl"))

    cfg = PossessionConfig(
        on_ball_distance_m=float(poss_cfg.get("on_ball_distance_m", 2.0)),
        contested_distance_m=float(poss_cfg.get("contested_distance_m", 3.0)),
        loose_distance_m=float(poss_cfg.get("loose_distance_m", 5.0)),
        smoothing_window_s=float(poss_cfg.get("smoothing_window_s", 1.0)),
    )

    print(f"possession.py — Stage D")
    print(f"  input    : {in_path}")
    print(f"  output   : {out_path}")
    print(f"  on-ball  : {cfg.on_ball_distance_m} m")
    print(f"  contest  : {cfg.contested_distance_m} m")
    print(f"  loose    : {cfg.loose_distance_m} m")
    print(f"  smooth   : {cfg.smoothing_window_s} s")

    if args.dry_run:
        return 0

    if not in_path.exists():
        print(f"[possession] input not found: {in_path}")
        return 1

    run(in_path, out_path, cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
