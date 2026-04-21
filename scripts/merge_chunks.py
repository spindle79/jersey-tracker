#!/usr/bin/env python3
"""
merge_chunks.py — merge per-chunk detections.jsonl files into one globally
consistent detections.jsonl.

Why this exists
---------------
The parallel orchestrator (run_parallel.py) invokes detect_track.py N times
on overlapping time windows of the same video. Each invocation runs its own
fresh ByteTrack instance, which means:

  - Chunk 0 assigns track IDs starting from 1, 2, 3, ...
  - Chunk 1 *also* assigns track IDs starting from 1, 2, 3, ... but for its
    own set of players (or, in the overlap zone, the SAME players with a
    different ID).

This script does two jobs:

  1. Globally unique track IDs. Every chunk's track IDs get offset into a
     disjoint numeric range so no two chunks share the same (camera, track_id).

  2. Stitch tracks across chunk boundaries. For each pair of consecutive
     chunks that overlap in time, we find detections for the same global
     frame index + camera in both chunks, match them by IoU, and rewrite
     the later chunk's track IDs to use the earlier chunk's IDs for any
     matched tracks. That way a player who spans the boundary ends up with
     one continuous ID in the merged output.

Detections inside the overlap zone are written only once (from the earlier
chunk) to avoid duplicate rows.

Limitations / where this can go wrong
-------------------------------------
  - IoU-only matching. If two players are very close to each other in the
    overlap zone AND the tracker flipped their IDs between chunks, the
    stitch is wrong. Appearance features (torso color, jersey OCR, etc.)
    would help but would be slower and more code. Long chunks (>10 min)
    minimize the number of boundaries, which is the right lever to pull.
  - Player occluded through the entire overlap zone. If a player is only
    visible on one side of the overlap, they can't be stitched across, so
    they get two global IDs. Team classification still works, OCR still
    works, but downstream logic that depends on a single continuous ID
    has to tolerate this.

Usage
-----
    python scripts/merge_chunks.py \\
        --chunks data/detections/chunks/chunk_000.jsonl data/detections/chunks/chunk_001.jsonl ... \\
        --overlaps 30,30,30,... \\
        --out data/detections/detections.jsonl

The --overlaps flag takes a comma-separated list of overlap seconds between
each pair of consecutive chunks (so len == n_chunks - 1).

In practice the orchestrator writes a manifest file describing the chunks
and their overlaps; we also accept --manifest data/detections/chunks/manifest.json
as an alternative input.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path


# ---------------------------------------------------------------------------
# IoU helpers
# ---------------------------------------------------------------------------

def iou(a: list[float], b: list[float]) -> float:
    """Axis-aligned IoU between two bboxes [x1,y1,x2,y2]."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    a_area = max(0.0, (ax2 - ax1)) * max(0.0, (ay2 - ay1))
    b_area = max(0.0, (bx2 - bx1)) * max(0.0, (by2 - by1))
    union = a_area + b_area - inter
    return inter / union if union > 0 else 0.0


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_chunk(path: Path) -> list[dict]:
    """Load all detection rows from one chunk jsonl."""
    rows: list[dict] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def chunk_time_range(rows: list[dict]) -> tuple[float, float]:
    """Return (min_time_s, max_time_s) over a chunk's detections."""
    if not rows:
        return (0.0, 0.0)
    times = [r["time_s"] for r in rows]
    return (min(times), max(times))


# ---------------------------------------------------------------------------
# Track stitching across a pair of chunks
# ---------------------------------------------------------------------------

def build_track_map(
    earlier: list[dict],
    later: list[dict],
    overlap_start_s: float,
    overlap_end_s: float,
    iou_threshold: float = 0.5,
    min_matched_frames: int = 2,
) -> dict[tuple[str, int], tuple[str, int]]:
    """Build a mapping from (camera, later_track_id) -> (camera, earlier_track_id).

    We look at detections inside the time overlap [overlap_start_s, overlap_end_s]
    and, for each (frame_idx, camera), greedy-match boxes between the two
    chunks by best IoU. Track-pairs that match in at least `min_matched_frames`
    frames get stitched. We require `min_matched_frames >= 2` to guard against
    single-frame false matches (e.g. two players briefly crossing paths).
    """
    # Bucket detections by (frame, camera) for O(1) lookup
    earlier_by_fc: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for det in earlier:
        if overlap_start_s <= det["time_s"] <= overlap_end_s:
            earlier_by_fc[(det["frame"], det["camera"])].append(det)

    later_by_fc: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for det in later:
        if overlap_start_s <= det["time_s"] <= overlap_end_s:
            later_by_fc[(det["frame"], det["camera"])].append(det)

    # Count (earlier_id, later_id) co-occurrences per-camera
    match_counts: dict[tuple[str, int, int], int] = defaultdict(int)

    keys = set(earlier_by_fc) & set(later_by_fc)
    for (frame_idx, camera) in keys:
        earlier_dets = earlier_by_fc[(frame_idx, camera)]
        later_dets = later_by_fc[(frame_idx, camera)]

        # Greedy: iterate earlier dets in order, pick best remaining later det
        used_later = set()
        for ed in earlier_dets:
            if ed.get("track_id") is None:
                continue
            best_i, best_iou = -1, iou_threshold
            for i, ld in enumerate(later_dets):
                if i in used_later or ld.get("track_id") is None:
                    continue
                score = iou(ed["bbox"], ld["bbox"])
                if score > best_iou:
                    best_iou = score
                    best_i = i
            if best_i >= 0:
                used_later.add(best_i)
                ld = later_dets[best_i]
                key = (camera, int(ed["track_id"]), int(ld["track_id"]))
                match_counts[key] += 1

    # Resolve to a one-to-one track map. A later_id may have matched multiple
    # earlier_ids across frames (if tracker jitter caused an ID switch); pick
    # the earlier_id with the most matches above the threshold.
    # Group by (camera, later_id) -> list of (earlier_id, count)
    by_later: dict[tuple[str, int], list[tuple[int, int]]] = defaultdict(list)
    for (camera, eid, lid), count in match_counts.items():
        if count >= min_matched_frames:
            by_later[(camera, lid)].append((eid, count))

    track_map: dict[tuple[str, int], tuple[str, int]] = {}
    for (camera, lid), candidates in by_later.items():
        candidates.sort(key=lambda x: -x[1])
        best_eid = candidates[0][0]
        track_map[(camera, lid)] = (camera, best_eid)
    return track_map


# ---------------------------------------------------------------------------
# Main merge
# ---------------------------------------------------------------------------

def merge(
    chunk_paths: list[Path],
    overlaps_sec: list[float],
    out_path: Path,
    id_stride: int = 100_000,
    iou_threshold: float = 0.5,
    min_matched_frames: int = 2,
) -> dict:
    """Merge chunks into one file, returning a small stats dict.

    Track ID space:
      Chunk k's raw track IDs are shifted by k * id_stride to make them
      globally unique. For chunk 0: IDs 1..N become 1..N. For chunk 1:
      IDs 1..M become 100001..100000+M. Etc.

      Then stitching remaps later-chunk IDs to earlier-chunk IDs where we
      have a high-confidence cross-chunk match. The resulting ID space is
      still guaranteed globally unique because remapping only shrinks the
      set of IDs in use.
    """
    assert len(overlaps_sec) == len(chunk_paths) - 1, \
        f"need {len(chunk_paths)-1} overlap values for {len(chunk_paths)} chunks, got {len(overlaps_sec)}"

    # Step 1: load all chunks and compute time ranges
    print(f"loading {len(chunk_paths)} chunks...", file=sys.stderr)
    chunks: list[list[dict]] = []
    ranges: list[tuple[float, float]] = []
    for path in chunk_paths:
        rows = load_chunk(path)
        chunks.append(rows)
        t0, t1 = chunk_time_range(rows)
        ranges.append((t0, t1))
        print(f"  {path.name}: {len(rows)} dets, t∈[{t0:.1f}, {t1:.1f}]s", file=sys.stderr)

    # Step 2: offset each chunk's IDs into a disjoint range
    # detection['track_id'] -> detection['track_id'] + k*id_stride for chunk k
    print("shifting track IDs...", file=sys.stderr)
    for k, rows in enumerate(chunks):
        shift = k * id_stride
        for det in rows:
            tid = det.get("track_id")
            if tid is not None:
                det["track_id"] = int(tid) + shift

    # Step 3: for each adjacent chunk pair, build a stitch map
    # Chunk k's tail overlaps with chunk k+1's head.
    # Overlap window: [start_of_k+1, end_of_k] approximately.
    print("stitching tracks across chunk boundaries...", file=sys.stderr)
    # global_map: (camera, raw_globally_offset_id_in_later) -> (camera, id_to_use_instead)
    # We apply it transitively so a track that spans 3+ chunks merges cleanly.
    global_map: dict[tuple[str, int], tuple[str, int]] = {}

    for k in range(len(chunks) - 1):
        earlier_rows = chunks[k]
        later_rows = chunks[k + 1]
        later_start_s, _ = ranges[k + 1]
        _, earlier_end_s = ranges[k]
        # Clamp to the actual overlap region (min of later_start and earlier_end)
        overlap_start = later_start_s
        overlap_end = earlier_end_s
        if overlap_end <= overlap_start:
            print(f"  boundary {k}→{k+1}: no temporal overlap found, skipping stitch", file=sys.stderr)
            continue

        pair_map = build_track_map(
            earlier=earlier_rows,
            later=later_rows,
            overlap_start_s=overlap_start,
            overlap_end_s=overlap_end,
            iou_threshold=iou_threshold,
            min_matched_frames=min_matched_frames,
        )
        # Transitive apply: if a later-id was already mapped earlier via a
        # prior stitch, chain through.
        for later_key, earlier_key in pair_map.items():
            chained = global_map.get(earlier_key, earlier_key)
            global_map[later_key] = chained

        print(f"  boundary {k}→{k+1}: stitched {len(pair_map)} tracks "
              f"(overlap={overlap_end-overlap_start:.1f}s)", file=sys.stderr)

    # Step 4: apply the global map to every row in chunks >= 1
    print("applying stitch map to all detections...", file=sys.stderr)
    n_remapped = 0
    for k, rows in enumerate(chunks):
        if k == 0:
            continue
        for det in rows:
            tid = det.get("track_id")
            if tid is None:
                continue
            key = (det["camera"], int(tid))
            remap = global_map.get(key)
            if remap is not None:
                det["track_id"] = remap[1]
                n_remapped += 1
    print(f"  remapped {n_remapped} detection rows", file=sys.stderr)

    # Step 5: write merged jsonl. Drop duplicates in overlap zones by
    # keeping only the earlier chunk's rows for frames inside the overlap.
    print(f"writing {out_path}...", file=sys.stderr)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_written = 0
    n_deduped = 0
    with out_path.open("w") as out:
        for k, rows in enumerate(chunks):
            if k == 0:
                keep_from_s = -float("inf")
            else:
                # Keep from the end of the overlap with the previous chunk
                # (i.e. we ALREADY wrote k-1's detections including the
                # overlap region).
                _, prev_end = ranges[k - 1]
                keep_from_s = prev_end
            for det in rows:
                if det["time_s"] <= keep_from_s and k > 0:
                    n_deduped += 1
                    continue
                out.write(json.dumps(det) + "\n")
                n_written += 1
    print(f"  wrote {n_written} detections, dropped {n_deduped} overlap dupes", file=sys.stderr)

    return {
        "chunks_merged": len(chunks),
        "detections_written": n_written,
        "detections_deduped": n_deduped,
        "tracks_stitched": len(global_map),
        "detections_remapped": n_remapped,
        "out_path": str(out_path),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Merge parallel-chunk detection jsonls into one.")
    p.add_argument("--manifest", type=Path, default=None,
                   help="path to chunks manifest JSON written by run_parallel.py. "
                        "If provided, --chunks and --overlaps are ignored.")
    p.add_argument("--chunks", type=Path, nargs="+",
                   help="per-chunk detection jsonls in time order.")
    p.add_argument("--overlaps", type=str, default=None,
                   help="comma-separated list of overlap seconds between each adjacent "
                        "chunk pair (len = n_chunks - 1). Only used as a sanity check; "
                        "actual overlap is derived from detection timestamps.")
    p.add_argument("--out", type=Path, required=True,
                   help="output merged detections jsonl")
    p.add_argument("--iou-threshold", type=float, default=0.5)
    p.add_argument("--min-matched-frames", type=int, default=2)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.manifest:
        with args.manifest.open() as f:
            manifest = json.load(f)
        chunk_paths = [Path(c["detections_path"]) for c in manifest["chunks"]]
        # overlaps from manifest (redundant since we derive from timestamps,
        # but kept for sanity logging)
        overlaps = [
            manifest["chunks"][k + 1]["start_sec"] - manifest["chunks"][k]["end_sec_exclusive_overlap_trim"]
            if "end_sec_exclusive_overlap_trim" in manifest["chunks"][k]
            else manifest.get("overlap_sec", 0.0)
            for k in range(len(manifest["chunks"]) - 1)
        ]
    else:
        if not args.chunks:
            print("ERROR: --chunks or --manifest required", file=sys.stderr)
            return 2
        chunk_paths = list(args.chunks)
        if args.overlaps:
            overlaps = [float(x) for x in args.overlaps.split(",")]
        else:
            overlaps = [0.0] * (len(chunk_paths) - 1)

    stats = merge(
        chunk_paths=chunk_paths,
        overlaps_sec=overlaps,
        out_path=args.out,
        iou_threshold=args.iou_threshold,
        min_matched_frames=args.min_matched_frames,
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
