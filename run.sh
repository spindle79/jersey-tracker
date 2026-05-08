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

  # -------------------------------------------------------------------------
  # v0 gameplay-analysis pipeline (stages A, B, B.5, C, D, F3)
  #
  # These commands are additive to the single-player pipeline above; they use
  # their own output files (ball.jsonl, pitch_tracks.jsonl, possession.jsonl,
  # tactical.mp4) so running them won't clobber detections.jsonl /
  # team_labels.json / jersey_numbers.json.
  #
  # Typical flow (first time on a new match):
  #   ./run.sh v0-lens                      # interactive — click points along straight lines (lens calib)
  #   ./run.sh v0-calibrate                 # interactive — click pitch keypoints (on undistorted view)
  #   ./run.sh v0-test                      # run on test clip end-to-end
  #   open data/outputs/tactical.mp4        # eyeball the top-down view
  #
  # Veo-camera shortcut (skips both interactive steps):
  #   ./run.sh v0-veo data/calibration/veo_raw.json
  #   # (optional) edit data/calibration/match.json to fill in periods + GK colors
  #   ./run.sh v0-test
  # -------------------------------------------------------------------------

  v0-lens)
    # Stage A.0 — lens self-calibration. Click 5+ points along known-
    # straight pitch lines (touchlines, midline) so we can fit fisheye
    # K, D and remove lens distortion. Writes K, D into match.json under
    # cameras.{top,bot}.lens. Run BEFORE v0-calibrate so the keypoint
    # clicker shows the undistorted view.
    input="${2:-data/clips/full_match.mp4}"
    model="${3:-fisheye}"
    "$PY" scripts/calibrate_lens.py --config config.yaml --video "$input" --model "$model"
    ;;

  v0-calibrate)
    # Stage A — interactive. Opens a window for clicking pitch keypoints on
    # each camera half, then prompts for period boundaries + GK colors.
    # Writes data/calibration/match.json. If a lens calib already exists
    # (from `v0-lens`), the click view will be undistorted automatically.
    input="${2:-data/clips/full_match.mp4}"
    "$PY" scripts/calibrate_match.py --config config.yaml --video "$input"
    ;;

  v0-undistort-preview)
    # Sanity-check: render raw | undistorted side-by-side using the lens
    # intrinsics currently in match.json. Lets you eyeball whether touchlines
    # go straight. Write data/outputs/undistort_preview.jpg.
    #   ./run.sh v0-undistort-preview              # defaults (t=5s, alpha=0.3)
    #   ./run.sh v0-undistort-preview 180 0        # t=180s, alpha=0 (crop to valid)
    frame_sec="${2:-5}"
    alpha="${3:-0.3}"
    "$PY" scripts/preview_undistort.py \
        --config config.yaml \
        --frame-sec "$frame_sec" \
        --alpha "$alpha"
    ;;

  v0-veo)
    # Stage A alternative — build match.json from Veo's factory calibration
    # JSON (scraped from the Veo network tab). No clicking required. Fills
    # in K, 14-coef rational D, per-lens extrinsics, and the per-camera
    # homography from the known pitch dimensions. Default path looks at
    # data/calibration/veo_raw.json; pass an explicit path as $2.
    veo_json="${2:-data/calibration/veo_raw.json}"
    input="${3:-data/clips/full_match.mp4}"
    if [ ! -f "$veo_json" ]; then
      echo "ERROR: Veo calibration JSON not found at $veo_json" >&2
      echo "Scrape it from the Veo app's network tab and save it there first." >&2
      exit 1
    fi
    "$PY" scripts/parse_veo_calib.py \
        --config config.yaml \
        --veo-json "$veo_json" \
        --video "$input"
    echo
    echo "match.json written from Veo calibration. Next:"
    echo "  ./run.sh v0-test    # (optional) edit match.json first to fill in periods + GK colors"
    ;;

  v0-detect)
    # Stage B on the 2-minute test clip — detects persons AND ball with a
    # single YOLO call (classes=[0, 32]). Emits detections.jsonl + ball.jsonl.
    # Uses the nano model for speed; swap to yolo26m.pt for quality.
    "$PY" scripts/detect_track.py \
        --config config.yaml \
        --input data/clips/test_clip_120s.mp4 \
        --model yolo26n.pt \
        --imgsz 960 \
        --fps-sample 5 \
        --with-ball \
        --preview
    ;;

  v0-detect-full)
    # Stage B on the full match. Uses the config-default model (yolo26m).
    "$PY" scripts/detect_track.py --config config.yaml --with-ball
    ;;

  v0-ball)
    # Stage B.5 — Kalman-smooth the sparse ball.jsonl into ball_smoothed.jsonl.
    "$PY" scripts/ball_track.py --config config.yaml
    ;;

  v0-project)
    # Stage C — apply per-camera homography; project persons + ball into
    # pitch meters. Requires `v0-calibrate` to have run first.
    "$PY" scripts/project_to_pitch.py --config config.yaml
    ;;

  v0-possession)
    # Stage D — attribute per-frame possession + smooth.
    "$PY" scripts/possession.py --config config.yaml
    ;;

  v0-tactical)
    # Stage F3 — render tactical.mp4 top-down view.
    "$PY" scripts/tactical_view.py --config config.yaml
    ;;

  v0-test)
    # Full v0 slice on the 2-minute test clip. Assumes v0-calibrate already
    # ran (calibration is interactive and can't be chained). Stops and
    # explains if the calibration file is missing.
    if [ ! -f "data/calibration/match.json" ]; then
      echo
      echo "ERROR: data/calibration/match.json not found."
      echo "Run ./run.sh v0-calibrate first (it's interactive — click pitch keypoints)."
      exit 1
    fi
    "$0" v0-detect
    "$0" v0-ball
    "$0" v0-project
    "$0" v0-possession
    "$0" v0-tactical
    echo
    echo "v0-test done. Output: data/outputs/tactical.mp4"
    ;;

  v0)
    # Full v0 slice on the full match video. Same prerequisites as v0-test.
    if [ ! -f "data/calibration/match.json" ]; then
      echo "ERROR: data/calibration/match.json not found. Run ./run.sh v0-calibrate first."
      exit 1
    fi
    "$0" v0-detect-full
    "$0" v0-ball
    "$0" v0-project
    "$0" v0-possession
    "$0" v0-tactical
    echo
    echo "v0 done. Output: data/outputs/tactical.mp4"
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
    cat <<'EOF'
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

v0 gameplay analysis pipeline (see GAMEPLAY_ANALYSIS.md):
  ./run.sh v0-lens [video] [model]
                             interactive — click points along straight pitch lines
                             to fit fisheye K, D (default model: fisheye)
  ./run.sh v0-calibrate      interactive — click pitch keypoints, set periods
  ./run.sh v0-veo [veo.json] [video]
                             non-interactive — build match.json from Veo's
                             factory calibration JSON (skips both v0-lens
                             and v0-calibrate; uses 14-coef rational lens model)
  ./run.sh v0-undistort-preview [t_sec] [alpha]
                             render raw | undistorted side-by-side for a frame
                             (sanity-check that touchlines go straight)
  ./run.sh v0-detect         person + ball detection on test clip (yolo26n)
  ./run.sh v0-detect-full    person + ball detection on full match
  ./run.sh v0-ball           Kalman-smooth ball detections
  ./run.sh v0-project        project persons + ball to pitch meters
  ./run.sh v0-possession     attribute per-frame possession + smooth
  ./run.sh v0-tactical       render top-down tactical.mp4
  ./run.sh v0-test           chain detect→ball→project→possession→tactical on test clip
  ./run.sh v0                same, on full match (after v0-calibrate)

First-time setup on a fresh Mac:
  1. ./run.sh setup
  2. Point config.yaml at your match video
  3. ./run.sh validate
  4. ./run.sh test        # verify pipeline works
  5. ./run.sh classify    # assign home / away / sideline labels
  6. ./run.sh ocr         # OCR jersey numbers on home-team tracks
  7. ./run.sh full        # process full match
  8. ./run.sh v0-calibrate && ./run.sh v0-test
                           # run the gameplay-analysis v0 slice
EOF
    ;;
esac
