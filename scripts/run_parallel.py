#!/usr/bin/env python3
"""
run_parallel.py — split the source video into N time chunks (with overlap)
and run detect_track.py on each in parallel, then merge the results.

Why this exists
---------------
On Apple Silicon we have one GPU but lots of CPU cores + Media Engine cycles
that go unused during single-process detect+track (video decode, preprocess,
ByteTrack's numpy work, JSONL I/O, Python overhead). Spawning 2-3 processes
that each run their own detect_track.py overlaps those non-GPU slices across
the inference work and reclaims much of that headroom. Don't expect Nx
speedup — the GPU is shared and will serialize at the Metal scheduler. In
practice: 2 parallel workers ≈ 1.5-1.8× speedup on an M5 Max, 3 workers
≈ 2× with diminishing returns beyond that.

Chunk design
------------
  - Each chunk covers [start_sec, end_sec + overlap_sec] of the source
    video (except the first chunk, which starts at 0, and the last, which
    ends at the video's duration).
  - overlap_sec is how much two adjacent chunks share. This shared region
    is what lets merge_chunks.py stitch track IDs across the boundary.
  - Long chunks mean fewer boundaries = fewer ID-stitch opportunities to
    get wrong. Default chunk_min=15 → 6 chunks on a 93-min match.
  - overlap_sec=30 is enough for stable IoU matching on slow-moving players
    without wasting too much duplicate compute.

Output
------
  data/detections/chunks/chunk_000.jsonl
  data/detections/chunks/chunk_001.jsonl
  ...
  data/detections/chunks/manifest.json      ← fed to merge_chunks.py
  data/detections/chunks/chunk_NNN.log      ← stdout+stderr of each worker
  data/detections/detections.jsonl          ← final merged output

Usage
-----
  python scripts/run_parallel.py --config config.yaml
  python scripts/run_parallel.py --config config.yaml --chunk-min 10 --overlap-sec 30 --max-parallel 3
  python scripts/run_parallel.py --config config.yaml --no-merge        # run chunks, don't merge
  python scripts/run_parallel.py --config config.yaml --merge-only      # skip detect, just merge existing chunks
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import yaml


# ---------------------------------------------------------------------------
# Chunk planning
# ---------------------------------------------------------------------------

@dataclass
class Chunk:
    index: int
    start_sec: float
    end_sec: float       # inclusive end of this chunk's processing window
    detections_path: str

    def duration_sec(self) -> float:
        return self.end_sec - self.start_sec


def probe_duration_sec(video_path: Path) -> float:
    """Use ffprobe (already installed with ffmpeg) to get the video duration."""
    try:
        out = subprocess.check_output(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(video_path),
            ],
            text=True,
        )
        return float(out.strip())
    except (subprocess.CalledProcessError, FileNotFoundError, ValueError) as e:
        raise RuntimeError(f"Could not probe video duration via ffprobe: {e}") from e


def plan_chunks(
    duration_sec: float,
    chunk_sec: float,
    overlap_sec: float,
    chunks_dir: Path,
) -> list[Chunk]:
    """Split [0, duration_sec] into overlapping chunks of length chunk_sec.

    Every chunk except the first and last has `overlap_sec` of shared time
    with each neighbor. Concretely chunk k covers
      [k * chunk_sec - overlap_sec, (k+1) * chunk_sec + overlap_sec]
    clamped to the video bounds. With chunk_sec=900 (15 min), overlap=30,
    and duration=5593s:
      chunk 0: [   0,  930]
      chunk 1: [ 870, 1830]
      chunk 2: [1770, 2730]
      ...
      chunk 5: [4470, 5400+ trimmed to 5593]
    """
    assert chunk_sec > overlap_sec * 2, \
        "chunk duration must be meaningfully larger than overlap"

    chunks: list[Chunk] = []
    k = 0
    cursor = 0.0
    while cursor < duration_sec:
        # Start of chunk k processing (minus overlap, clamped at 0)
        start = max(0.0, cursor - overlap_sec)
        end = min(duration_sec, cursor + chunk_sec + overlap_sec)
        chunks.append(Chunk(
            index=k,
            start_sec=start,
            end_sec=end,
            detections_path=str(chunks_dir / f"chunk_{k:03d}.jsonl"),
        ))
        cursor += chunk_sec
        k += 1
    return chunks


# ---------------------------------------------------------------------------
# Worker orchestration
# ---------------------------------------------------------------------------

def spawn_chunk(chunk: Chunk, config_path: Path, log_dir: Path, repo_root: Path) -> subprocess.Popen:
    """Start a detect_track.py subprocess for one chunk.

    We route stdout+stderr to a per-chunk log file so N workers don't
    interleave tqdm progress bars in the terminal, and so we have a
    durable record of what each chunk did.
    """
    log_path = log_dir / f"chunk_{chunk.index:03d}.log"
    log_f = open(log_path, "w")
    log_f.write(f"# chunk {chunk.index}: t∈[{chunk.start_sec:.1f}, {chunk.end_sec:.1f}]s\n")
    log_f.write(f"# detections_path: {chunk.detections_path}\n")
    log_f.flush()

    # Use the SAME python that's running us (likely the project .venv python).
    python_bin = sys.executable
    cmd = [
        python_bin,
        str(repo_root / "scripts" / "detect_track.py"),
        "--config", str(config_path),
        "--start-sec", f"{chunk.start_sec}",
        "--end-sec", f"{chunk.end_sec}",
        "--detections-output", chunk.detections_path,
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        cwd=repo_root,
    )
    # Stash the log handle on the process for later cleanup
    proc._log_f = log_f  # type: ignore[attr-defined]
    proc._log_path = log_path  # type: ignore[attr-defined]
    proc._chunk = chunk  # type: ignore[attr-defined]
    return proc


def run_chunks_parallel(
    chunks: list[Chunk],
    config_path: Path,
    log_dir: Path,
    repo_root: Path,
    max_parallel: int,
) -> list[Chunk]:
    """Run all chunks with at most `max_parallel` workers in flight. Returns
    the chunks that completed successfully.

    Failures (non-zero exit) are reported but don't abort the other chunks —
    merge_chunks.py just won't get that file and the final merged jsonl
    will have a hole. You can rerun individual chunks manually with
    detect_track.py --start-sec --end-sec --detections-output ... later.
    """
    in_flight: list[subprocess.Popen] = []
    pending: list[Chunk] = list(chunks)
    done: list[Chunk] = []
    failed: list[tuple[Chunk, int]] = []

    print(f"running {len(pending)} chunks, max {max_parallel} in parallel", file=sys.stderr)
    t0 = time.time()

    while pending or in_flight:
        # Fill up to max_parallel
        while pending and len(in_flight) < max_parallel:
            chunk = pending.pop(0)
            print(f"[{time.time()-t0:6.1f}s] starting chunk {chunk.index} "
                  f"(t∈[{chunk.start_sec:.1f},{chunk.end_sec:.1f}])", file=sys.stderr)
            proc = spawn_chunk(chunk, config_path, log_dir, repo_root)
            in_flight.append(proc)

        # Wait for at least one to finish
        still_running: list[subprocess.Popen] = []
        for proc in in_flight:
            rc = proc.poll()
            if rc is None:
                still_running.append(proc)
                continue
            chunk = proc._chunk  # type: ignore[attr-defined]
            proc._log_f.close()  # type: ignore[attr-defined]
            if rc == 0:
                done.append(chunk)
                print(f"[{time.time()-t0:6.1f}s] ✓ chunk {chunk.index} done "
                      f"({chunk.end_sec - chunk.start_sec:.0f}s window)", file=sys.stderr)
            else:
                failed.append((chunk, rc))
                log_path = proc._log_path  # type: ignore[attr-defined]
                print(f"[{time.time()-t0:6.1f}s] ✗ chunk {chunk.index} FAILED "
                      f"(rc={rc}) — see {log_path}", file=sys.stderr)
        in_flight = still_running

        if in_flight and not pending:
            # Avoid busy-wait when we're just waiting for last stragglers
            time.sleep(1.0)
        elif in_flight:
            # Fast poll when there's still pending work to dispatch
            time.sleep(0.2)

    total_s = time.time() - t0
    print(f"all chunks finished in {total_s:.1f}s "
          f"({len(done)} ok, {len(failed)} failed)", file=sys.stderr)
    return done


# ---------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------

def write_manifest(
    chunks: list[Chunk],
    overlap_sec: float,
    chunks_dir: Path,
    source_video: str,
) -> Path:
    manifest_path = chunks_dir / "manifest.json"
    manifest = {
        "source_video": source_video,
        "overlap_sec": overlap_sec,
        "chunks": [asdict(c) for c in chunks],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest_path


def run_merge(manifest_path: Path, out_path: Path, repo_root: Path) -> None:
    cmd = [
        sys.executable,
        str(repo_root / "scripts" / "merge_chunks.py"),
        "--manifest", str(manifest_path),
        "--out", str(out_path),
    ]
    print(f"\n=== merging chunks → {out_path} ===", file=sys.stderr)
    subprocess.check_call(cmd, cwd=repo_root)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    p.add_argument("--chunk-min", type=float, default=15.0,
                   help="chunk duration in minutes (default: 15)")
    p.add_argument("--overlap-sec", type=float, default=30.0,
                   help="seconds of overlap between adjacent chunks (default: 30)")
    p.add_argument("--max-parallel", type=int, default=2,
                   help="max concurrent chunk workers (default: 2). The M5 Max GPU "
                        "serializes inference, so values >3 give diminishing returns.")
    p.add_argument("--chunks-dir", type=Path, default=Path("data/detections/chunks"),
                   help="directory for per-chunk jsonls, logs, manifest")
    p.add_argument("--no-merge", action="store_true",
                   help="only run chunk workers, skip the final merge step")
    p.add_argument("--merge-only", action="store_true",
                   help="skip detect; just merge existing chunk jsonls described "
                        "by the manifest in --chunks-dir")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent.parent

    config_path = args.config if args.config.is_absolute() else (repo_root / args.config)
    with config_path.open() as f:
        config = yaml.safe_load(f)
    source_video_rel = config["source"]["video"]
    source_video = repo_root / source_video_rel if not Path(source_video_rel).is_absolute() else Path(source_video_rel)
    detections_out = repo_root / config["output"]["detections_jsonl"]

    chunks_dir = args.chunks_dir if args.chunks_dir.is_absolute() else (repo_root / args.chunks_dir)
    log_dir = chunks_dir  # colocate logs with the chunk files
    chunks_dir.mkdir(parents=True, exist_ok=True)

    if args.merge_only:
        manifest_path = chunks_dir / "manifest.json"
        if not manifest_path.exists():
            print(f"ERROR: no manifest at {manifest_path}", file=sys.stderr)
            return 2
        run_merge(manifest_path, detections_out, repo_root)
        return 0

    # Plan chunks from source duration
    duration = probe_duration_sec(source_video)
    chunk_sec = args.chunk_min * 60.0
    chunks = plan_chunks(
        duration_sec=duration,
        chunk_sec=chunk_sec,
        overlap_sec=args.overlap_sec,
        chunks_dir=chunks_dir,
    )
    print(f"source: {source_video} ({duration:.1f}s)", file=sys.stderr)
    print(f"planning {len(chunks)} chunks of ~{args.chunk_min:.1f} min with "
          f"{args.overlap_sec:.0f}s overlap", file=sys.stderr)
    for c in chunks:
        print(f"  chunk {c.index}: t∈[{c.start_sec:6.1f}, {c.end_sec:6.1f}]s "
              f"({c.duration_sec():.0f}s)", file=sys.stderr)

    # Write manifest up-front so crashes still leave a record
    manifest_path = write_manifest(chunks, args.overlap_sec, chunks_dir, str(source_video))

    # Run chunks
    done = run_chunks_parallel(
        chunks=chunks,
        config_path=config_path,
        log_dir=log_dir,
        repo_root=repo_root,
        max_parallel=args.max_parallel,
    )

    if len(done) != len(chunks):
        print(f"WARNING: only {len(done)}/{len(chunks)} chunks succeeded. "
              f"Merge will proceed with what we have.", file=sys.stderr)

    if args.no_merge:
        print("skipping merge (--no-merge set). Run later with --merge-only.", file=sys.stderr)
        return 0

    run_merge(manifest_path, detections_out, repo_root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
