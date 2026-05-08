#!/usr/bin/env python3
"""
tactical_view.py — top-down match animation (Stage F3, v0 DoD).

Reads `pitch_tracks.jsonl` (+ optionally `possession.jsonl`) and renders
`data/outputs/tactical.mp4`: an 1000×640 top-down view of the pitch with
team-colored dots for each player, a white dot for the ball, and — if
possession data is available — a subtle ring highlighting the current
possessor.

This is the v0 "looks like soccer" checkpoint. If the dots move in a way
that resembles a soccer match (team shapes, ball flowing between players,
possession-colored ring tracking the player on the ball) then the
calibration + detection + tracking + projection chain is working.

Usage
-----
    python scripts/tactical_view.py --config config.yaml
    python scripts/tactical_view.py --output /tmp/tactical.mp4 --fps 30
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml


# ---------------------------------------------------------------------------
# Pitch renderer
# ---------------------------------------------------------------------------

@dataclass
class PitchDraw:
    length_m: float
    width_m: float
    width_px: int
    height_px: int
    margin_px: int = 30
    # Pitch background (dark green), lines (white), colors for teams.
    bg_color: tuple[int, int, int] = (28, 84, 28)      # BGR
    line_color: tuple[int, int, int] = (230, 230, 230)
    home_color: tuple[int, int, int] = (60, 160, 60)    # default green, overridden
    away_color: tuple[int, int, int] = (40, 40, 200)
    ref_color: tuple[int, int, int] = (40, 200, 220)
    unknown_color: tuple[int, int, int] = (128, 128, 128)
    ball_color: tuple[int, int, int] = (255, 255, 255)

    # Derived once in __post_init__
    scale: float = 0.0
    ox: int = 0
    oy: int = 0

    def __post_init__(self) -> None:
        # Fit the pitch into the canvas with margin. Width of canvas maps
        # to length of pitch (the "long" axis drawn left→right).
        usable_w = self.width_px - 2 * self.margin_px
        usable_h = self.height_px - 2 * self.margin_px
        self.scale = min(
            usable_w / self.length_m,
            usable_h / self.width_m,
        )
        self.ox = self.width_px // 2
        self.oy = self.height_px // 2

    def to_px(self, x_m: float, y_m: float) -> tuple[int, int]:
        """Pitch (x_m, y_m) → canvas (x_px, y_px). Origin at center spot."""
        x = int(round(self.ox + x_m * self.scale))
        y = int(round(self.oy + y_m * self.scale))
        return x, y

    def draw_pitch(self, canvas: np.ndarray) -> None:
        # Background
        canvas[:] = self.bg_color

        def line(p1, p2, thick=2):
            cv2.line(canvas, self.to_px(*p1), self.to_px(*p2), self.line_color, thick)

        def rect(p1, p2, thick=2):
            a, b = self.to_px(*p1), self.to_px(*p2)
            cv2.rectangle(canvas, a, b, self.line_color, thick)

        L, W = self.length_m / 2.0, self.width_m / 2.0

        # Outer boundary
        rect((-L, -W), (L, W))
        # Midline + center circle + center spot
        line((0, -W), (0, W))
        cv2.circle(canvas, self.to_px(0, 0), int(9.15 * self.scale), self.line_color, 2)
        cv2.circle(canvas, self.to_px(0, 0), 3, self.line_color, -1)

        # Penalty areas (40.32 × 16.5 m) and goal areas (18.32 × 5.5 m)
        for sign in (-1, 1):
            x_edge = sign * L
            # Penalty area
            rect(
                (x_edge - sign * 16.5, -40.32 / 2.0),
                (x_edge,                40.32 / 2.0),
            )
            # Goal area
            rect(
                (x_edge - sign * 5.5, -18.32 / 2.0),
                (x_edge,               18.32 / 2.0),
            )
            # Pen spot (11m from goal)
            cv2.circle(canvas, self.to_px(x_edge - sign * 11.0, 0),
                       3, self.line_color, -1)
            # Goal itself (7.32m wide, drawn as a short stub)
            cv2.line(
                canvas,
                self.to_px(x_edge, -7.32 / 2.0),
                self.to_px(x_edge,  7.32 / 2.0),
                self.line_color, 3,
            )

    def draw_player(
        self,
        canvas: np.ndarray,
        x_m: float, y_m: float,
        team: str,
        highlight: bool = False,
    ) -> None:
        color = {
            "home": self.home_color,
            "away": self.away_color,
            "ref": self.ref_color,
        }.get(team, self.unknown_color)
        px, py = self.to_px(x_m, y_m)
        # Clip to canvas so off-pitch players (misprojections) don't cause
        # negative coordinates that OpenCV silently ignores.
        if not (0 <= px < self.width_px and 0 <= py < self.height_px):
            return
        if highlight:
            cv2.circle(canvas, (px, py), 10, (0, 255, 255), 2)
        cv2.circle(canvas, (px, py), 6, color, -1)
        cv2.circle(canvas, (px, py), 6, (20, 20, 20), 1)

    def draw_ball(
        self,
        canvas: np.ndarray,
        x_m: float, y_m: float,
        observed: bool,
    ) -> None:
        px, py = self.to_px(x_m, y_m)
        if not (0 <= px < self.width_px and 0 <= py < self.height_px):
            return
        # White filled circle, black edge. Coasted (Kalman-only) balls get a
        # dashed-looking edge.
        cv2.circle(canvas, (px, py), 5, self.ball_color, -1)
        edge = (20, 20, 20) if observed else (180, 180, 180)
        cv2.circle(canvas, (px, py), 5, edge, 1)


# ---------------------------------------------------------------------------
# Hex color helper
# ---------------------------------------------------------------------------

def hex_to_bgr(s: str, default: tuple[int, int, int]) -> tuple[int, int, int]:
    if not s:
        return default
    s = s.lstrip("#")
    if len(s) != 6:
        return default
    try:
        r = int(s[0:2], 16)
        g = int(s[2:4], 16)
        b = int(s[4:6], 16)
        return (b, g, r)
    except ValueError:
        return default


# ---------------------------------------------------------------------------
# Main render loop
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


def index_possession_by_frame(possession: list[dict]) -> dict[int, dict]:
    return {int(r["frame"]): r for r in possession}


def run(
    pitch_tracks_path: Path,
    possession_path: Path | None,
    output_path: Path,
    pitch: PitchDraw,
    output_fps: int,
    hud: bool = True,
) -> None:
    tracks = load_jsonl(pitch_tracks_path)
    if not tracks:
        raise RuntimeError(f"{pitch_tracks_path} is empty — nothing to render")

    possession = {}
    if possession_path and possession_path.exists():
        possession = index_possession_by_frame(load_jsonl(possession_path))

    # Writer — prefer avc1 (h.264) so it plays in QuickTime without re-encoding.
    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path), fourcc, output_fps,
        (pitch.width_px, pitch.height_px),
    )
    if not writer.isOpened():
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(output_path), fourcc, output_fps,
            (pitch.width_px, pitch.height_px),
        )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer: {output_path}")

    canvas = np.zeros((pitch.height_px, pitch.width_px, 3), dtype=np.uint8)

    # Infer sample dt from track timestamps so we can decide how many
    # duplicate frames to emit per sample (output_fps > sample rate).
    if len(tracks) >= 2:
        dt_sample = max(1e-3, float(tracks[1]["time_s"]) - float(tracks[0]["time_s"]))
    else:
        dt_sample = 1.0 / output_fps
    dups = max(1, int(round(output_fps * dt_sample)))

    n_rendered = 0
    for rec in tracks:
        pitch.draw_pitch(canvas)
        frame_idx = int(rec["frame"])
        poss = possession.get(frame_idx, {})
        possessor_key = poss.get("possessor")

        # Draw players
        for p in rec.get("players", []):
            xy = p.get("xy_m")
            if xy is None:
                continue
            highlight = (p.get("track_key") == possessor_key)
            pitch.draw_player(canvas, xy[0], xy[1], p.get("team", "unknown"), highlight)

        # Draw ball
        ball = rec.get("ball")
        if ball and ball.get("xy_m"):
            pitch.draw_ball(canvas, ball["xy_m"][0], ball["xy_m"][1],
                            bool(ball.get("observed", True)))

        if hud:
            t = rec.get("time_s", 0.0)
            team = poss.get("team")
            state = poss.get("state", "—")
            hud_text = f"t={t:6.2f}s   state={state:10s}   team={team or '—'}"
            cv2.putText(canvas, hud_text, (12, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1)

        for _ in range(dups):
            writer.write(canvas)
            n_rendered += 1

    writer.release()
    print(f"tactical_view.py — Stage F3")
    print(f"  pitch frames    : {len(tracks)}")
    print(f"  dup factor      : {dups} (sample dt={dt_sample:.3f}s @ {output_fps}fps)")
    print(f"  rendered frames : {n_rendered}")
    print(f"  → {output_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    p.add_argument("--input", type=Path,
                   help="override output.pitch_tracks_jsonl")
    p.add_argument("--possession", type=Path,
                   help="override output.possession_jsonl (optional)")
    p.add_argument("--output", type=Path,
                   help="override output.tactical_video")
    p.add_argument("--fps", type=int, default=None,
                   help="output video fps (default from tactical.output_fps)")
    p.add_argument("--no-hud", action="store_true",
                   help="skip the time/state HUD text")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    with open(args.config) as f:
        raw = yaml.safe_load(f)
    out_cfg = raw.get("output", {})
    pitch_cfg = raw.get("pitch", {})
    tac_cfg = raw.get("tactical", {})
    teams = raw.get("teams", {})

    in_path = args.input or Path(
        out_cfg.get("pitch_tracks_jsonl", "data/detections/pitch_tracks.jsonl"))
    poss_path = args.possession or Path(
        out_cfg.get("possession_jsonl", "data/events/possession.jsonl"))
    out_path = args.output or Path(
        out_cfg.get("tactical_video", "data/outputs/tactical.mp4"))

    size = tac_cfg.get("size") or [1000, 640]
    fps = args.fps or int(tac_cfg.get("output_fps", 30))

    pitch = PitchDraw(
        length_m=float(pitch_cfg.get("length_m", 100.0)),
        width_m=float(pitch_cfg.get("width_m", 64.0)),
        width_px=int(size[0]),
        height_px=int(size[1]),
        home_color=hex_to_bgr(
            teams.get("home", {}).get("jersey_color", ""), (60, 160, 60)),
        away_color=hex_to_bgr(
            teams.get("away", {}).get("jersey_color", ""), (40, 40, 200)),
    )

    print(f"tactical_view.py — Stage F3")
    print(f"  input   : {in_path}")
    print(f"  poss    : {poss_path} ({'found' if poss_path.exists() else 'missing'})")
    print(f"  output  : {out_path}")
    print(f"  canvas  : {pitch.width_px}x{pitch.height_px} @ {fps}fps")
    print(f"  pitch   : {pitch.length_m}x{pitch.width_m} m (scale {pitch.scale:.2f} px/m)")

    if args.dry_run:
        # Render a single static frame to verify pitch drawing.
        canvas = np.zeros((pitch.height_px, pitch.width_px, 3), dtype=np.uint8)
        pitch.draw_pitch(canvas)
        pitch.draw_ball(canvas, 0, 0, observed=True)
        dry_png = out_path.with_suffix(".dry.png")
        dry_png.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dry_png), canvas)
        print(f"  [dry-run] wrote pitch preview → {dry_png}")
        return 0

    if not in_path.exists():
        print(f"[tactical_view] input not found: {in_path}")
        return 1

    poss = poss_path if poss_path.exists() else None
    run(in_path, poss, out_path, pitch, output_fps=fps, hud=not args.no_hud)
    return 0


if __name__ == "__main__":
    sys.exit(main())
