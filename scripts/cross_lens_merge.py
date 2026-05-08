#!/usr/bin/env python3
"""
cross_lens_merge.py — unify track IDs across the left and right lenses
(Phase 3, step 3).

Background
----------
`detect_track.py --layout per_lens` runs two independent ByteTrack
instances — one per lens. A player walking across the mid-field overlap
zone will get one track_id in the left lens and a DIFFERENT track_id in
the right lens. Downstream joins (`top:12`, `bot:37`) see them as
separate people.

This stage detects those cases and writes a `track_unification.json`
map ({ "top:12": "U000042", "bot:37": "U000042" }) that the exporter
can consult to emit a single unified_id per player.

Algorithm
---------
Input is `pitch_tracks.jsonl` — one record per sampled frame, containing
each player projected into pitch meters. We don't work on pixels because
the overlap zone is where handoffs happen, and pitch coords let us
compare left and right lens detections of the same player directly.

Process:
  1. For each (camera, track_id), collect all (t, x_m, y_m) samples.
  2. A candidate merge exists when:
       - last frame of track A on camera X is ≤ 1.5 s before first frame
         of track B on camera Y, Y ≠ X  (soft gap)
       - OR tracks A and B overlap in time, with median pitch distance
         under 3 m for the overlap window  (simultaneous overlap zone)
  3. Merge track A into the union-find root of track B.
  4. Flatten the union-find into a per-key unified ID prefixed with "U".

Ambiguous merges (when a single track from one lens could merge with two
candidates on the other) are resolved by picking the closest in pitch
distance at the handoff time.

Output
------
`track_unification.json`:
    {
      "map": { "top:12": "U000042", "bot:37": "U000042", ... },
      "stats": { n_input_tracks, n_unified, n_merges }
    }

This is consumed by `export_player_tracks.py` which emits the final
`player_tracks.parquet` with `unified_id` as the canonical key.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# Union-find over track keys
# ---------------------------------------------------------------------------

class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def add(self, k: str) -> None:
        if k not in self.parent:
            self.parent[k] = k

    def find(self, k: str) -> str:
        self.add(k)
        r = k
        while self.parent[r] != r:
            r = self.parent[r]
        # path compression
        while self.parent[k] != r:
            nxt = self.parent[k]
            self.parent[k] = r
            k = nxt
        return r

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # Canonicalize toward the alphabetically-smaller root so results
            # are deterministic across reruns.
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb

    def groups(self) -> dict[str, list[str]]:
        groups: dict[str, list[str]] = defaultdict(list)
        for k in self.parent:
            groups[self.find(k)].append(k)
        return groups


# ---------------------------------------------------------------------------
# Track extraction
# ---------------------------------------------------------------------------

@dataclass
class TrackSamples:
    key: str                    # "top:12" or "bot:37"
    camera: str                 # "top" | "bot"
    t: np.ndarray               # (n,)  seconds
    x: np.ndarray               # (n,)  pitch meters
    y: np.ndarray               # (n,)  pitch meters

    @property
    def first_t(self) -> float:
        return float(self.t[0]) if len(self.t) else float("inf")

    @property
    def last_t(self) -> float:
        return float(self.t[-1]) if len(self.t) else float("-inf")


def extract_tracks(pitch_tracks: list[dict]) -> dict[str, TrackSamples]:
    """Turn per-frame player lists into per-track time series, sorted by time.

    Only players with a non-null `track_key` are considered (others are
    un-tracked detections that can't be unified).
    """
    bucket: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    for rec in pitch_tracks:
        t = float(rec["time_s"])
        for p in rec.get("players", []):
            k = p.get("track_key")
            if not k:
                continue
            xy = p.get("xy_m")
            if xy is None:
                continue
            bucket[k].append((t, float(xy[0]), float(xy[1])))

    out: dict[str, TrackSamples] = {}
    for k, samples in bucket.items():
        samples.sort(key=lambda s: s[0])
        t = np.array([s[0] for s in samples])
        x = np.array([s[1] for s in samples])
        y = np.array([s[2] for s in samples])
        camera = k.split(":", 1)[0]
        out[k] = TrackSamples(key=k, camera=camera, t=t, x=x, y=y)
    return out


# ---------------------------------------------------------------------------
# Merge detection
# ---------------------------------------------------------------------------

@dataclass
class MergeConfig:
    # Max soft gap (seconds) between one track ending and another starting
    # on the opposite lens — interpreted as a handoff.
    gap_s: float = 1.5
    # Max pitch distance (meters) for a handoff to be plausible.
    handoff_dist_m: float = 3.0
    # For simultaneous-overlap merges (both tracks alive at same time on
    # different cameras), require median pitch distance < this value.
    overlap_dist_m: float = 3.0
    # Minimum overlap window to consider a simultaneous merge.
    overlap_min_s: float = 0.3


def merge_pass(tracks: dict[str, TrackSamples],
               cfg: MergeConfig) -> tuple[UnionFind, list[dict]]:
    """Return (union-find, list of merge events with reason + distance).

    Two strategies:
      A. **Simultaneous overlap.** For every pair (top:X, bot:Y) whose
         time-ranges overlap for >`overlap_min_s`, compute the median
         pitch distance in the overlap. If below `overlap_dist_m`, merge.
      B. **Handoff.** For every pair where top:X ends before bot:Y starts
         (or vice-versa) by at most `gap_s`, and the distance between
         track X's last pos and track Y's first pos is below
         `handoff_dist_m`, merge.

    When a track has multiple candidate partners, we pick the closest
    in pitch distance — simplest greedy matching that works for the
    relatively small number of players on a field.
    """
    uf = UnionFind()
    for k in tracks:
        uf.add(k)

    tops = [t for t in tracks.values() if t.camera == "top"]
    bots = [t for t in tracks.values() if t.camera == "bot"]
    events: list[dict] = []

    # --- A: simultaneous overlap ---
    for a in tops:
        best: tuple[float, TrackSamples] | None = None
        for b in bots:
            # Compute time overlap
            lo = max(a.first_t, b.first_t)
            hi = min(a.last_t, b.last_t)
            if hi - lo < cfg.overlap_min_s:
                continue
            # Median pitch distance over the overlap window
            ma = (a.t >= lo) & (a.t <= hi)
            mb = (b.t >= lo) & (b.t <= hi)
            if not ma.any() or not mb.any():
                continue
            # Resample b onto a's timestamps in the overlap via nearest lookup
            idx_b = np.searchsorted(b.t, a.t[ma])
            idx_b = np.clip(idx_b, 0, len(b.t) - 1)
            bx = b.x[idx_b]
            by = b.y[idx_b]
            d = np.hypot(a.x[ma] - bx, a.y[ma] - by)
            med = float(np.median(d))
            if med < cfg.overlap_dist_m:
                if best is None or med < best[0]:
                    best = (med, b)
        if best is not None:
            med, b = best
            uf.union(a.key, b.key)
            events.append({
                "type": "overlap", "a": a.key, "b": b.key,
                "median_m": round(med, 3),
            })

    # --- B: handoff (gap window) ---
    # Do in both directions (top→bot and bot→top) since either can happen.
    def _find_handoff(src_list: list[TrackSamples],
                      dst_list: list[TrackSamples]) -> None:
        for a in src_list:
            # Only consider a track that ENDS; skip those still alive at
            # dst's start (those are overlap candidates handled above).
            best: tuple[float, TrackSamples] | None = None
            for b in dst_list:
                gap = b.first_t - a.last_t
                if gap <= 0 or gap > cfg.gap_s:
                    continue
                d = float(np.hypot(a.x[-1] - b.x[0], a.y[-1] - b.y[0]))
                if d < cfg.handoff_dist_m:
                    if best is None or d < best[0]:
                        best = (d, b)
            if best is not None:
                d, b = best
                if uf.find(a.key) != uf.find(b.key):
                    uf.union(a.key, b.key)
                    events.append({
                        "type": "handoff", "a": a.key, "b": b.key,
                        "dist_m": round(d, 3),
                        "gap_s": round(b.first_t - a.last_t, 3),
                    })

    _find_handoff(tops, bots)
    _find_handoff(bots, tops)

    return uf, events


def unified_id_map(uf: UnionFind) -> dict[str, str]:
    """Assign stable "U000042"-style IDs to each union-find root. Order is
    determined by the sorted root name so the assignment is deterministic
    across runs."""
    roots = sorted({uf.find(k) for k in uf.parent})
    id_for_root = {r: f"U{i:06d}" for i, r in enumerate(roots)}
    return {k: id_for_root[uf.find(k)] for k in uf.parent}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def load_pitch_tracks(path: Path) -> list[dict]:
    out: list[dict] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--pitch-tracks", type=Path,
                    default=Path("data/detections/pitch_tracks.jsonl"))
    ap.add_argument("--output", type=Path,
                    default=Path("data/detections/track_unification.json"))
    ap.add_argument("--gap-s", type=float, default=1.5)
    ap.add_argument("--handoff-dist-m", type=float, default=3.0)
    ap.add_argument("--overlap-dist-m", type=float, default=3.0)
    args = ap.parse_args()

    if not args.pitch_tracks.exists():
        print(f"[cross_lens_merge] {args.pitch_tracks} not found")
        return 1

    pitch = load_pitch_tracks(args.pitch_tracks)
    tracks = extract_tracks(pitch)
    print(f"cross_lens_merge: {len(tracks)} input tracks")

    cfg = MergeConfig(
        gap_s=args.gap_s,
        handoff_dist_m=args.handoff_dist_m,
        overlap_dist_m=args.overlap_dist_m,
    )
    uf, events = merge_pass(tracks, cfg)
    id_map = unified_id_map(uf)
    groups = uf.groups()
    print(f"  {len(events)} merges → {len(groups)} unified IDs")
    for ev in events[:10]:
        print(f"    {ev}")
    if len(events) > 10:
        print(f"    ... (+{len(events) - 10} more)")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump({
            "map": id_map,
            "stats": {
                "n_input_tracks": len(tracks),
                "n_unified":      len(groups),
                "n_merges":       len(events),
            },
            "events": events,
        }, f, indent=2)
    print(f"  wrote → {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
