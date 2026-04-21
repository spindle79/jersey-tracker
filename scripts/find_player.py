#!/usr/bin/env python3
"""
find_player.py — given a target jersey number, emit time ranges where that
player is visible in the video.

Stage 4. Reads detections.jsonl + track_numbers.json, identifies the track(s)
matching target_player.jersey_number from config, and clusters their frame
appearances into contiguous time segments (with configurable merge-gap).

Not implemented yet.
"""

# TODO: implement after jersey_ocr.py.
#   - Load config (target_player.jersey_number)
#   - Load track_numbers.json, find tracks with the target number
#   - From detections.jsonl, get every frame where one of those tracks appears
#   - Cluster contiguous frame runs; merge runs separated by < N seconds
#   - Output segments.json: [{ "start_s": 12.3, "end_s": 34.5, "track_ids": [...] }, ...]

if __name__ == "__main__":
    raise SystemExit("find_player.py is a stub — coming in stage 4")
