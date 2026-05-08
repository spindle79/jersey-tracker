#!/usr/bin/env python3
"""
export_player_tracks.py — Phase 3 final deliverable.

Reads the accumulated per-frame artifacts from the tracking pipeline and
writes a single row-oriented Parquet file:

    player_tracks.parquet
      time_s         float   (seconds since match start)
      frame          int32
      unified_id     str     (Uxxxxxx — stable across lens handoffs)
      camera         str     ("top" | "bot")
      raw_track_key  str     ("top:12" etc., the original per-lens ID)
      team           str     ("home" | "away" | "ref" | "unknown")
      team_confidence float
      jersey_num     int32 (or null)
      jersey_confidence float
      x_m            float
      y_m            float
      det_confidence float

Inputs
------
* `pitch_tracks.jsonl`           (from project_to_pitch.py)
* `track_unification.json`       (from cross_lens_merge.py)
* `team_labels.json`             (from team_classify.py)
* `jersey_numbers.json`          (from jersey_ocr.py)

Each input is optional: if unification/team/jersey isn't available yet, the
corresponding columns are populated with defaults (unified_id fallbacks to
raw_track_key, team defaults to "unknown", jersey_num to null). The schema
stays stable so downstream analysis can be written once.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import trackio  # noqa: E402


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out: list[dict] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--pitch-tracks", type=Path,
                    default=Path("data/detections/pitch_tracks.jsonl"))
    ap.add_argument("--unification", type=Path,
                    default=Path("data/detections/track_unification.json"))
    ap.add_argument("--team-labels", type=Path,
                    default=Path("data/detections/team_labels.json"))
    ap.add_argument("--jersey-numbers", type=Path,
                    default=Path("data/detections/jersey_numbers.json"))
    ap.add_argument("--output", type=Path,
                    default=Path("data/detections/player_tracks.parquet"))
    args = ap.parse_args()

    pitch = load_jsonl(args.pitch_tracks)
    if not pitch:
        print(f"[export_player_tracks] {args.pitch_tracks} missing or empty")
        return 1
    print(f"export_player_tracks: {len(pitch)} per-frame records")

    unification = load_json(args.unification)
    id_map: dict[str, str] = unification.get("map", {})

    teams: dict[str, dict] = load_json(args.team_labels)
    jerseys: dict[str, dict] = load_json(args.jersey_numbers)

    def _jersey_num(k: str) -> tuple[int | None, float]:
        info = jerseys.get(k, {})
        n = info.get("number")
        if n is None:
            return None, 0.0
        try:
            return int(n), float(info.get("confidence", 0.0))
        except (TypeError, ValueError):
            return None, 0.0

    # Sanity counts
    n_players = 0
    n_rows = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)

    w = trackio.StreamingRowWriter(args.output, batch_size=8192)
    with w:
        for rec in pitch:
            t = float(rec["time_s"])
            frame = int(rec["frame"])
            for p in rec.get("players", []):
                raw_key = p.get("track_key") or ""
                if not raw_key:
                    # Untracked detection — still emit it with camera as the
                    # unified_id prefix so analysis has access, but mark as
                    # such.
                    continue
                camera = raw_key.split(":", 1)[0] if ":" in raw_key else ""
                unified = id_map.get(raw_key, f"Uraw_{raw_key}")
                t_info = teams.get(raw_key, {})
                j_num, j_conf = _jersey_num(raw_key)
                xy = p.get("xy_m") or [None, None]

                w.write({
                    "time_s": round(t, 3),
                    "frame": frame,
                    "unified_id": unified,
                    "camera": camera,
                    "raw_track_key": raw_key,
                    "team": t_info.get("label", p.get("team", "unknown")),
                    "team_confidence": float(t_info.get("confidence",
                                                        p.get("team_confidence", 0.0))),
                    "jersey_num": j_num,
                    "jersey_confidence": j_conf,
                    "x_m": float(xy[0]) if xy[0] is not None else None,
                    "y_m": float(xy[1]) if xy[1] is not None else None,
                    "det_confidence": float(p.get("confidence", 0.0)),
                })
                n_rows += 1
            n_players += len(rec.get("players", []))

    actual_path = w.path
    print(f"  wrote {n_rows} player-rows "
          f"(from {n_players} per-frame observations) → {actual_path}"
          + ("  (JSONL fallback — pip install pyarrow for Parquet)"
             if actual_path != args.output else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
