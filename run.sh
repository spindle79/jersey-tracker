#!/usr/bin/env bash
# jersey-tracker runner — common commands for the project
#
# Usage:
#   ./run.sh setup          # create venv and install dependencies
#   ./run.sh validate       # check environment, deps, input video
#   ./run.sh test           # detect+track on the 2-minute test clip, render preview
#   ./run.sh full           # detect+track on full match (edit config.yaml first)
#   ./run.sh clean          # wipe data/outputs/ and data/detections/

set -euo pipefail
cd "$(dirname "$0")"

VENV_DIR=".venv"
PY="${VENV_DIR}/bin/python"

# Pick a Python version that ML packages actually support.
# Python 3.14 doesn't have prebuilt wheels for most ML libs yet (numpy, torch
# variants, etc.) and will try to compile from source and fail. Prefer 3.12
# or 3.13, falling back to whatever `python3` points to.
pick_python() {
  for candidate in python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
      ver=$("$candidate" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
      major=${ver%.*}; minor=${ver#*.}
      if [ "$major" = "3" ] && [ "$minor" -ge 10 ] && [ "$minor" -le 13 ]; then
        echo "$candidate"
        return 0
      fi
    fi
  done
  return 1
}

cmd="${1:-help}"

case "$cmd" in
  setup)
    if [ ! -d "$VENV_DIR" ]; then
      PYBIN=$(pick_python) || {
        echo "ERROR: could not find a compatible Python (3.10 - 3.13)." >&2
        echo "Install one with: brew install python@3.12" >&2
        exit 1
      }
      echo "Using $PYBIN ($("$PYBIN" --version))"
      "$PYBIN" -m venv "$VENV_DIR"
    fi
    "$VENV_DIR/bin/pip" install --upgrade pip
    "$VENV_DIR/bin/pip" install -r requirements.txt
    echo
    echo "Setup complete. Activate with:   source $VENV_DIR/bin/activate"
    ;;

  validate)
    "$PY" scripts/validate_env.py --config config.yaml
    ;;

  test)
    # Detect+track on the 2-minute test clip, render annotated preview.
    # Uses the nano model (yolo26n) and smaller imgsz to keep it fast on CPU
    # as a smoke test. For real quality, use `full` with yolo26m.
    "$PY" scripts/detect_track.py \
        --config config.yaml \
        --input data/clips/test_clip_120s.mp4 \
        --model yolo26n.pt \
        --imgsz 960 \
        --fps-sample 10 \
        --preview
    ;;

  full)
    # Detect+track on the full match as configured in config.yaml.
    # No --preview: software mp4v encoding of a 90+ minute annotated video is
    # wasted CPU on the full run. Use `./run.sh test` or `./run.sh classify`
    # (which renders preview_team.mp4) for visual sanity checks.
    "$PY" scripts/detect_track.py --config config.yaml
    ;;

  parallel)
    # Chunked parallel detect+track: splits the source video into time
    # chunks with overlap, runs N workers at once, then stitches track IDs
    # across chunk boundaries via IoU matching. Produces the same final
    # data/detections/detections.jsonl as `./run.sh full`.
    #
    # Usage:
    #   ./run.sh parallel                         # defaults: 15-min chunks, 30s overlap, 2 workers
    #   ./run.sh parallel 10 30 3                 # 10-min chunks, 30s overlap, 3 workers
    #   ./run.sh parallel <chunk_min> <overlap_sec> <max_parallel>
    chunk_min="${2:-15}"
    overlap_sec="${3:-30}"
    max_parallel="${4:-2}"
    "$PY" scripts/run_parallel.py \
        --config config.yaml \
        --chunk-min "$chunk_min" \
        --overlap-sec "$overlap_sec" \
        --max-parallel "$max_parallel"
    ;;

  parallel-merge)
    # Re-run just the merge step against the existing chunks directory.
    # Useful if one chunk got rerun manually and you want to rebuild
    # detections.jsonl without redoing all the detection work.
    "$PY" scripts/run_parallel.py --config config.yaml --merge-only
    ;;

  classify)
    # Stage 2: classify each track as home / away / sideline / unknown using
    # chroma-angle of the torso color. Reads the detections.jsonl produced
    # by `test` or `full`. Renders data/outputs/preview_team.mp4.
    "$PY" scripts/team_classify.py --config config.yaml --preview
    ;;

  ocr)
    # Stage 3: OCR jersey numbers on the target team's tracks (home by default).
    # Default backend: parseq. Override with: ./run.sh ocr easyocr
    # Reads data/detections/detections.jsonl + team_labels.json.
    # Writes data/detections/jersey_numbers.json.
    backend="${2:-parseq}"
    "$PY" scripts/jersey_ocr.py --config config.yaml --backend "$backend"
    ;;

  ocr-debug)
    # Same as `ocr`, but also dumps every OCR crop + its reads to
    # data/detections/ocr_crops/<backend>/ so we can eyeball misreads.
    # Default backend: parseq. Override with: ./run.sh ocr-debug easyocr
    backend="${2:-parseq}"
    "$PY" scripts/jersey_ocr.py --config config.yaml \
        --backend "$backend" \
        --dump-crops-dir "data/detections/ocr_crops/$backend"
    ;;

  clean)
    rm -rf data/outputs/* data/detections/*
    echo "cleaned data/outputs and data/detections"
    ;;

  dry)
    # Smoke-test without loading the model — verifies video I/O and split logic.
    "$PY" scripts/detect_track.py \
        --config config.yaml \
        --input data/clips/test_clip_120s.mp4 \
        --fps-sample 30 \
        --max-frames 20 \
        --dry-run
    ;;

  help|*)
    cat <<EOF
jersey-tracker — local soccer video analysis

Commands:
  ./run.sh setup      create venv + install deps (first-time setup)
  ./run.sh validate   verify torch/MPS, ultralytics, ffmpeg, input video
  ./run.sh dry        I/O + frame-split smoke test (no model)
  ./run.sh test       run detection on 2-minute test clip, render preview
  ./run.sh full       run detection on the full match (as configured, single process)
  ./run.sh parallel [chunk_min] [overlap_sec] [max_parallel]
                      chunked parallel detect+track across time slices
                      (defaults: 15 / 30 / 2). Stitches tracks across
                      boundaries on merge. ~1.5-2x faster than `full` on M5 Max.
  ./run.sh parallel-merge   rebuild detections.jsonl from existing chunks
  ./run.sh classify   run team-color classification on existing detections
  ./run.sh ocr        OCR jersey numbers on target-team tracks
  ./run.sh ocr-debug  same as ocr + dump every crop to disk for inspection
  ./run.sh clean      remove outputs

First-time setup on a fresh Mac:
  1. ./run.sh setup
  2. Point config.yaml at your match video
  3. ./run.sh validate
  4. ./run.sh test        # verify pipeline works
  5. ./run.sh classify    # assign home / away / sideline labels
  6. ./run.sh ocr         # OCR jersey numbers on home-team tracks
  7. ./run.sh full        # process full match
EOF
    ;;
esac
