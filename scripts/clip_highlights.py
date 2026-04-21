#!/usr/bin/env python3
"""
clip_highlights.py — export per-player highlight clips using ffmpeg.

Stage 6. Reads segments.json (from find_player.py) and cuts those time ranges
out of the source video into individual highlight clips.

Not implemented yet.
"""

# TODO: implement after render_overlay.py.
#   - For each segment in segments.json, run ffmpeg -ss / -to to extract clip
#   - Optionally use the annotated overlay video as the source instead of raw
#   - Name clips like "player15_clip_0001_00-12-03_to_00-12-34.mp4"

if __name__ == "__main__":
    raise SystemExit("clip_highlights.py is a stub — coming in stage 6")
