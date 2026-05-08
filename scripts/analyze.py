#!/usr/bin/env python3
"""
analyze.py — Phase 4 statistics from Phase-3 tracks.

Reads `player_tracks.parquet` (from export_player_tracks.py) and optionally
`ball_pitch.parquet` (from ball_track_pitch.py) and produces per-match
analytics:

  * **distance**   — meters covered per (unified_id / jersey_num) over the
                     match. Output: `data/analysis/distance.parquet`
  * **heatmaps**   — 2-D histogram of each player's pitch positions,
                     saved as a PNG panel per team. Output:
                     `data/analysis/heatmaps/<team>/#<num>.png`
  * **offball**    — for a specified --target-jersey, the time series of
                     (dx, dy) between the target player and the ball.
                     Output: `data/analysis/offball_#N.parquet`
  * **formation**  — at ball-out-of-play moments (coasting + speed < 0.5
                     m/s for >1s), cluster each team's player positions
                     into 4-3-3 / 4-4-2 / 3-5-2 best-fit templates.
                     Output: `data/analysis/formations.json`
  * **events**     — super-simple pass/turnover detection from possession
                     changes (ball "in hand" transitions between teams).
                     Output: `data/analysis/events.parquet`

Each analysis can be run independently:

    python scripts/analyze.py --run distance
    python scripts/analyze.py --run heatmaps --team home
    python scripts/analyze.py --run offball --target-jersey 15
    python scripts/analyze.py --run formation
    python scripts/analyze.py --run events
    python scripts/analyze.py --run all         # runs every analysis

The outputs are designed to be read by a notebook or a future dashboard.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import trackio  # noqa: E402


# ---------------------------------------------------------------------------
# Shared: resample a per-player trajectory to a uniform time grid
# ---------------------------------------------------------------------------

@dataclass
class PlayerTrajectory:
    unified_id: str
    team: str
    jersey_num: int | None
    t: np.ndarray          # (n,) seconds — sorted ascending
    x: np.ndarray          # (n,) meters
    y: np.ndarray          # (n,) meters


def load_player_trajectories(path: Path) -> dict[str, PlayerTrajectory]:
    """Bucket player_tracks.parquet rows into per-unified_id time series.

    When multiple raw cameras observed the same unified player on the same
    frame (overlap zone), we average their (x, y) — the discrepancy is at
    worst 2-3 m, well within tactical-analysis tolerance.
    """
    rows = trackio.read_all(path)
    by_id: dict[str, dict[float, list[tuple[float, float, str, int | None]]]] = \
        defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["x_m"] is None or r["y_m"] is None:
            continue
        uid = r["unified_id"]
        t = float(r["time_s"])
        by_id[uid][t].append((float(r["x_m"]), float(r["y_m"]),
                              r.get("team", "unknown"),
                              r.get("jersey_num")))

    out: dict[str, PlayerTrajectory] = {}
    for uid, by_t in by_id.items():
        ts = sorted(by_t)
        xs, ys, teams, nums = [], [], [], []
        for t in ts:
            sl = by_t[t]
            xs.append(float(np.mean([s[0] for s in sl])))
            ys.append(float(np.mean([s[1] for s in sl])))
            teams.append(sl[0][2])  # dominant team label from first obs
            nums.append(sl[0][3])
        # Team label per player: most common
        from collections import Counter
        team = Counter(teams).most_common(1)[0][0]
        num = Counter([n for n in nums if n is not None]).most_common(1)
        num = num[0][0] if num else None
        out[uid] = PlayerTrajectory(
            unified_id=uid, team=team, jersey_num=num,
            t=np.array(ts), x=np.array(xs), y=np.array(ys),
        )
    return out


def load_ball_trajectory(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (t, x_m, y_m) arrays from Phase-1 ball output."""
    rows = trackio.read_all(path)
    t = np.array([float(r["time_s"]) for r in rows])
    x = np.array([float(r["xy_m"][0]) for r in rows])
    y = np.array([float(r["xy_m"][1]) for r in rows])
    order = np.argsort(t)
    return t[order], x[order], y[order]


# ---------------------------------------------------------------------------
# Distance covered
# ---------------------------------------------------------------------------

def run_distance(trajectories: dict[str, PlayerTrajectory],
                 output: Path) -> dict[str, float]:
    """Total pitch distance covered per player.

    Implementation: sum Euclidean step distances along each trajectory.
    We cap per-sample velocity at 12 m/s — anything faster is detector
    noise (player bboxes sometimes flicker by a few meters between
    frames as the detector hops between the jersey and a teammate
    passing close by).
    """
    MAX_V_MPS = 12.0
    results: list[dict] = []
    totals: dict[str, float] = {}
    for uid, tr in trajectories.items():
        if len(tr.t) < 2:
            totals[uid] = 0.0
            continue
        dt = np.diff(tr.t)
        dx = np.diff(tr.x)
        dy = np.diff(tr.y)
        step = np.hypot(dx, dy)
        v = step / np.maximum(dt, 1e-3)
        step = np.where(v > MAX_V_MPS, MAX_V_MPS * dt, step)
        dist = float(np.sum(step))
        totals[uid] = dist
        results.append({
            "unified_id": uid,
            "team": tr.team,
            "jersey_num": tr.jersey_num,
            "n_samples": int(len(tr.t)),
            "duration_s": float(tr.t[-1] - tr.t[0]),
            "total_m": round(dist, 2),
            "avg_speed_mps": round(dist / max(tr.t[-1] - tr.t[0], 1e-3), 2),
        })
    with trackio.StreamingRowWriter(output, batch_size=256) as w:
        w.write_many(sorted(results, key=lambda r: -r["total_m"]))
    print(f"  distance: {len(results)} players → {output}")
    if results:
        top = sorted(results, key=lambda r: -r["total_m"])[:5]
        for r in top:
            num_s = f"#{r['jersey_num']}" if r['jersey_num'] is not None else r["unified_id"]
            print(f"    {num_s:<10s} {r['team']:<8s} {r['total_m']:.0f} m "
                  f"(avg {r['avg_speed_mps']:.1f} m/s)")
    return totals


# ---------------------------------------------------------------------------
# Heatmaps
# ---------------------------------------------------------------------------

def run_heatmaps(trajectories: dict[str, PlayerTrajectory],
                 pitch_length_m: float, pitch_width_m: float,
                 output_dir: Path, cell_m: float = 1.5) -> None:
    """One PNG per player showing occupancy density over the pitch.

    Depends on matplotlib lazily — only import it when this analysis
    actually runs so the rest of the pipeline doesn't pay the cost.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")  # no display needed
        import matplotlib.pyplot as plt
    except ImportError:
        print("  heatmaps: matplotlib unavailable — writing raw grids instead")
        plt = None  # type: ignore

    nx = int(round(pitch_length_m / cell_m))
    ny = int(round(pitch_width_m / cell_m))
    x_edges = np.linspace(-pitch_length_m/2, pitch_length_m/2, nx + 1)
    y_edges = np.linspace(-pitch_width_m/2,  pitch_width_m/2,  ny + 1)

    output_dir.mkdir(parents=True, exist_ok=True)
    summary: list[dict] = []
    for uid, tr in trajectories.items():
        if len(tr.x) < 20:
            continue  # not enough data for a meaningful heatmap
        h, _, _ = np.histogram2d(tr.x, tr.y, bins=[x_edges, y_edges])
        # Normalize to probability density for comparability across players
        total = h.sum()
        if total <= 0:
            continue
        h = h / total

        team_dir = output_dir / (tr.team or "unknown")
        team_dir.mkdir(parents=True, exist_ok=True)
        label = f"#{tr.jersey_num}" if tr.jersey_num is not None else tr.unified_id
        out_png = team_dir / f"{label}.png"

        if plt is not None:
            fig, ax = plt.subplots(figsize=(7, 4.4))
            ax.imshow(h.T, origin="lower", aspect="equal",
                      extent=(x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]),
                      cmap="hot")
            ax.set_title(f"{tr.team} {label}  ({len(tr.x)} samples)")
            ax.set_xlabel("pitch length (m)")
            ax.set_ylabel("pitch width (m)")
            # Draw touchlines / halfway line as a minimal pitch overlay
            for y in (y_edges[0], y_edges[-1]):
                ax.axhline(y, color="white", lw=0.5, alpha=0.5)
            for x in (x_edges[0], 0.0, x_edges[-1]):
                ax.axvline(x, color="white", lw=0.5, alpha=0.5)
            fig.tight_layout()
            fig.savefig(out_png, dpi=110)
            plt.close(fig)
        else:
            # Fallback: raw 2D grid to a .npy
            np.save(out_png.with_suffix(".npy"), h)

        summary.append({
            "unified_id": uid, "team": tr.team, "jersey_num": tr.jersey_num,
            "n_samples": int(len(tr.x)),
            "entropy": float(-np.sum(h[h>0] * np.log(h[h>0]))),
            "path": str(out_png),
        })
    print(f"  heatmaps: {len(summary)} panels written under {output_dir}")


# ---------------------------------------------------------------------------
# Off-ball behavior
# ---------------------------------------------------------------------------

def run_offball(trajectories: dict[str, PlayerTrajectory],
                ball_t: np.ndarray, ball_x: np.ndarray, ball_y: np.ndarray,
                target_jersey: int, output: Path) -> None:
    """Emit per-sample (dx_m, dy_m, dist_m) between target player and ball.

    The target is picked by jersey_num (so it's stable across unified_id
    re-assignment runs). If multiple players share the same number
    (different teams), we pick the one with the most samples.
    """
    candidates = [t for t in trajectories.values()
                  if t.jersey_num == target_jersey]
    if not candidates:
        print(f"  offball: no player with jersey #{target_jersey}")
        return
    candidates.sort(key=lambda t: -len(t.x))
    tr = candidates[0]
    print(f"  offball: target = {tr.team} #{target_jersey} "
          f"({len(tr.x)} samples)")

    rows: list[dict] = []
    # Resample ball onto player timestamps with nearest-neighbor (ball has
    # denser sampling than players).
    bidx = np.searchsorted(ball_t, tr.t)
    bidx = np.clip(bidx, 0, len(ball_t) - 1)
    bx = ball_x[bidx]
    by = ball_y[bidx]
    for i in range(len(tr.t)):
        dx = tr.x[i] - bx[i]
        dy = tr.y[i] - by[i]
        rows.append({
            "time_s": round(float(tr.t[i]), 3),
            "player_x_m": round(float(tr.x[i]), 3),
            "player_y_m": round(float(tr.y[i]), 3),
            "ball_x_m":   round(float(bx[i]),    3),
            "ball_y_m":   round(float(by[i]),    3),
            "dx_m":       round(float(dx),       3),
            "dy_m":       round(float(dy),       3),
            "dist_m":     round(float(np.hypot(dx, dy)), 3),
        })
    with trackio.StreamingRowWriter(output, batch_size=4096) as w:
        w.write_many(rows)
    print(f"  offball: wrote {len(rows)} rows → {output}")


# ---------------------------------------------------------------------------
# Formation detection
# ---------------------------------------------------------------------------

FORMATION_TEMPLATES: dict[str, list[tuple[float, float]]] = {
    # Normalized team templates in (along-length 0..1 goal-to-opponent-goal,
    # across-width 0..1 sideline-to-sideline). y=0.5 is center of pitch.
    "4-4-2": [
        (0.00, 0.50),                               # GK
        (0.20, 0.15), (0.20, 0.38), (0.20, 0.62), (0.20, 0.85),   # back 4
        (0.45, 0.15), (0.45, 0.38), (0.45, 0.62), (0.45, 0.85),   # mid 4
        (0.70, 0.35), (0.70, 0.65),                                # front 2
    ],
    "4-3-3": [
        (0.00, 0.50),
        (0.20, 0.15), (0.20, 0.38), (0.20, 0.62), (0.20, 0.85),
        (0.45, 0.30), (0.45, 0.50), (0.45, 0.70),
        (0.70, 0.20), (0.70, 0.50), (0.70, 0.80),
    ],
    "3-5-2": [
        (0.00, 0.50),
        (0.20, 0.25), (0.20, 0.50), (0.20, 0.75),
        (0.40, 0.10), (0.45, 0.30), (0.45, 0.50), (0.45, 0.70), (0.40, 0.90),
        (0.70, 0.35), (0.70, 0.65),
    ],
}


def _normalize_positions(xs: np.ndarray, ys: np.ndarray,
                         pitch_L: float, pitch_W: float,
                         own_half: str) -> np.ndarray:
    """Map (-L/2..+L/2, -W/2..+W/2) → (0..1 along attack direction, 0..1 across).
    If own_half='left', the team's own GK is at x=-L/2; we flip so the team's
    own goal is at 0 on the normalized axis.
    """
    if own_half == "right":
        nx = 0.5 - xs / pitch_L
    else:  # left
        nx = 0.5 + xs / pitch_L
    ny = 0.5 + ys / pitch_W
    return np.stack([nx, ny], axis=-1)


def _match_template(positions: np.ndarray,
                    template: list[tuple[float, float]]) -> float:
    """Return sum-of-squared distances from the sorted-by-x template to the
    best 1-to-1 Hungarian-style matching with the given positions. For our
    purposes we approximate with greedy nearest-neighbor — formation match
    quality is a rough categorical score, not a precise position fit."""
    tmpl = np.array(template)
    pos = positions.copy()
    # Assign each template point to nearest unassigned position
    cost = 0.0
    used = np.zeros(len(pos), dtype=bool)
    for tp in tmpl:
        d2 = (pos[:, 0] - tp[0])**2 + (pos[:, 1] - tp[1])**2
        d2[used] = np.inf
        j = int(np.argmin(d2))
        used[j] = True
        cost += float(d2[j])
    return cost


def run_formation(trajectories: dict[str, PlayerTrajectory],
                  ball_t: np.ndarray, ball_x: np.ndarray, ball_y: np.ndarray,
                  pitch_length_m: float, pitch_width_m: float,
                  output: Path) -> None:
    """Snapshot each team at moments when the ball is slow/coasting and
    find the best-fit template.
    """
    # Find quiescent windows: ball speed < 0.5 m/s for >1s.
    if len(ball_t) < 3:
        print("  formation: too few ball samples; skipping")
        return
    bspeed = np.zeros_like(ball_t)
    bspeed[1:] = np.hypot(np.diff(ball_x), np.diff(ball_y)) / np.maximum(
        np.diff(ball_t), 1e-3)

    # Simple quiescence detection: center-bin of the speed signal
    quiet_mask = bspeed < 0.5
    # Group consecutive quiet samples
    quiet_windows: list[tuple[int, int]] = []
    i = 0
    while i < len(quiet_mask):
        if quiet_mask[i]:
            j = i
            while j + 1 < len(quiet_mask) and quiet_mask[j + 1]:
                j += 1
            if ball_t[j] - ball_t[i] > 1.0:
                quiet_windows.append((i, j))
            i = j + 1
        else:
            i += 1
    print(f"  formation: {len(quiet_windows)} quiescent windows ≥1s")

    samples: list[dict] = []
    for (i, j) in quiet_windows[:50]:  # cap for compute
        t_mid = 0.5 * (ball_t[i] + ball_t[j])
        # Gather each player's position at t_mid (nearest sample within 1s)
        positions_by_team: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for tr in trajectories.values():
            if tr.team not in ("home", "away"):
                continue
            k = int(np.searchsorted(tr.t, t_mid))
            k = max(0, min(len(tr.t) - 1, k))
            if abs(tr.t[k] - t_mid) > 1.0:
                continue
            positions_by_team[tr.team].append((tr.x[k], tr.y[k]))

        for team, pos in positions_by_team.items():
            if len(pos) < 7:
                continue
            arr = np.array(pos)
            # Normalize into 0..1 attack coords. Need to know own_half;
            # the match.json's `pitch.periods` has this per-period data.
            # We take a conservative approach: assume team "home" attacks
            # left at first-half (own_half=right), then swap. For the
            # smoke we just pick one and be consistent; real code should
            # look up the period.
            own = "right" if team == "home" else "left"
            norm = _normalize_positions(arr[:, 0], arr[:, 1],
                                        pitch_length_m, pitch_width_m,
                                        own_half=own)
            scores = {
                name: _match_template(norm, tmpl)
                for name, tmpl in FORMATION_TEMPLATES.items()
            }
            best = min(scores, key=scores.get)
            samples.append({
                "t_s": round(float(t_mid), 2),
                "team": team,
                "n_players": len(pos),
                "best_formation": best,
                "scores": {k: round(v, 3) for k, v in scores.items()},
            })

    # Majority vote per team over the match
    per_team: dict[str, list[str]] = defaultdict(list)
    for s in samples:
        per_team[s["team"]].append(s["best_formation"])
    summary = {
        team: (max(set(vs), key=vs.count),
               {f: vs.count(f) for f in set(vs)})
        for team, vs in per_team.items()
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump({
            "samples": samples[:100],
            "majority": {t: {"best": s[0], "counts": s[1]}
                         for t, s in summary.items()},
        }, f, indent=2)
    print(f"  formation: {summary}  → {output}")


# ---------------------------------------------------------------------------
# Simple event detection (possession change → pass/turnover)
# ---------------------------------------------------------------------------

def run_events(trajectories: dict[str, PlayerTrajectory],
               ball_t: np.ndarray, ball_x: np.ndarray, ball_y: np.ndarray,
               output: Path,
               on_ball_dist_m: float = 2.0) -> None:
    """Detect events from ball-possession transitions.

    At each ball sample, the player closest to the ball (within
    `on_ball_dist_m` across all teams) is the "owner". When the owner's
    team changes, we emit an event:
       - same_team: pass
       - diff_team: turnover
    Sequences of consecutive same-team owners become a possession chain;
    we attach a start→end summary to the chain.
    """
    events: list[dict] = []
    # Resample each player onto ball times (same nearest-neighbor approach
    # we used in offball).
    players = list(trajectories.values())
    players_by_team = defaultdict(list)
    for p in players:
        if p.team in ("home", "away"):
            players_by_team[p.team].append(p)

    owner_team_prev: str | None = None
    for i in range(len(ball_t)):
        t = ball_t[i]
        bx, by = ball_x[i], ball_y[i]
        best_team, best_dist = None, float("inf")
        for team, tplayers in players_by_team.items():
            for p in tplayers:
                k = int(np.searchsorted(p.t, t))
                k = max(0, min(len(p.t) - 1, k))
                if abs(p.t[k] - t) > 0.5:
                    continue
                d = float(np.hypot(p.x[k] - bx, p.y[k] - by))
                if d < best_dist:
                    best_dist = d
                    best_team = team
        if best_team is None or best_dist > on_ball_dist_m:
            continue
        if owner_team_prev is None:
            events.append({"t_s": round(float(t), 2), "type": "possession_start",
                           "team": best_team})
        elif best_team != owner_team_prev:
            events.append({"t_s": round(float(t), 2), "type": "turnover",
                           "from_team": owner_team_prev, "to_team": best_team})
        owner_team_prev = best_team

    with trackio.StreamingRowWriter(output, batch_size=256) as w:
        w.write_many(events)
    print(f"  events: {len(events)} possession-transition events → {output}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--player-tracks", type=Path,
                    default=Path("data/detections/player_tracks.parquet"))
    ap.add_argument("--ball-pitch", type=Path,
                    default=Path("data/detections/ball_pitch.parquet"))
    ap.add_argument("--calibration", type=Path,
                    default=Path("data/calibration/match_4k.json"))
    ap.add_argument("--output-dir", type=Path,
                    default=Path("data/analysis"))
    ap.add_argument("--run", required=True,
                    choices=["distance", "heatmaps", "offball",
                             "formation", "events", "all"])
    ap.add_argument("--target-jersey", type=int, default=None,
                    help="for --run offball: jersey number of the target player")
    args = ap.parse_args()

    # Accept either Parquet or JSONL (pyarrow-missing fallback).
    player_resolved = trackio.resolve_existing(args.player_tracks)
    if not player_resolved.exists():
        print(f"[analyze] missing {args.player_tracks} (also tried {player_resolved})")
        return 1
    trajectories = load_player_trajectories(player_resolved)
    print(f"analyze: {len(trajectories)} player trajectories loaded from {player_resolved}")

    ball_resolved = trackio.resolve_existing(args.ball_pitch)
    have_ball = ball_resolved.exists()
    if have_ball:
        ball_t, ball_x, ball_y = load_ball_trajectory(ball_resolved)
        print(f"analyze: {len(ball_t)} ball samples loaded from {ball_resolved}")
    else:
        ball_t = ball_x = ball_y = np.array([])

    with open(args.calibration) as f:
        pitch = json.load(f).get("pitch", {})
    pitch_L = float(pitch.get("length_m", 100.0))
    pitch_W = float(pitch.get("width_m", 64.0))

    args.output_dir.mkdir(parents=True, exist_ok=True)

    to_run = ["distance", "heatmaps", "offball", "formation", "events"] \
             if args.run == "all" else [args.run]
    for job in to_run:
        if job == "distance":
            run_distance(trajectories, args.output_dir / "distance.parquet")
        elif job == "heatmaps":
            run_heatmaps(trajectories, pitch_L, pitch_W,
                         args.output_dir / "heatmaps")
        elif job == "offball":
            if args.target_jersey is None:
                print("  offball: --target-jersey required; skipping")
                continue
            if not have_ball:
                print("  offball: ball_pitch missing; skipping")
                continue
            run_offball(trajectories, ball_t, ball_x, ball_y,
                        args.target_jersey,
                        args.output_dir / f"offball_{args.target_jersey}.parquet")
        elif job == "formation":
            if not have_ball:
                print("  formation: ball_pitch missing; skipping")
                continue
            run_formation(trajectories, ball_t, ball_x, ball_y,
                          pitch_L, pitch_W,
                          args.output_dir / "formations.json")
        elif job == "events":
            if not have_ball:
                print("  events: ball_pitch missing; skipping")
                continue
            run_events(trajectories, ball_t, ball_x, ball_y,
                       args.output_dir / "events.parquet")
    return 0


if __name__ == "__main__":
    sys.exit(main())
