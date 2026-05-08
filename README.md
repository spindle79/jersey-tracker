# jersey-tracker

> A computer-vision pipeline for analyzing youth-soccer match video — track a single player by jersey number, classify teams, OCR jersey numbers, project everything to pitch coordinates, and produce possession + tactical-view outputs.

[![Python](https://img.shields.io/badge/Python-3.10--3.13-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> **At a glance** — Python + PyTorch + Ultralytics YOLO26/11 + ByteTrack + OpenCV pipeline for processing a 90-minute Veo dual-camera youth-soccer match into a per-frame data record (player tracks → team labels → jersey numbers → pitch coordinates → ball trajectory → possession → tactical top-down view). Designed for an Apple-Silicon laptop using PyTorch's MPS backend; runs end-to-end in under 90 minutes with chunked parallel detection.
>
> **What this repo demonstrates**
>
> - **A real, working CV pipeline**, not a tutorial. Six production scripts (`detect_track.py`, `team_classify.py`, `jersey_ocr.py`, `ball_track.py`, `possession.py`, `tactical_view.py`) plus a phase-2 expansion that adds lens self-calibration, per-camera homography, ball Kalman smoothing, and a Veo factory-calibration parser.
> - **Engineering-grade design notes.** [`PLAN.md`](PLAN.md), [`GAMEPLAY_ANALYSIS.md`](GAMEPLAY_ANALYSIS.md), [`IMPLEMENTATION_NOTES.md`](IMPLEMENTATION_NOTES.md), and [`PIPELINE_AUDIT.md`](PIPELINE_AUDIT.md) document the actual decisions (ball+person fused into one YOLO call, 5-fps sampling, 14-coef rational lens model from Veo's calibration JSON, period-aware home-attack direction, etc.) and why each one was made.
> - **Two OCR backends** — PARSeq (transformer, default) and EasyOCR (CRNN), both wired through one `--backend` flag for easy A/B comparison on stylized jersey numbers.
> - **Honest exploration tree.** The `scripts/_*.py` files (60+) are real research scratch — panorama tile sweeps, fisheye-residual minimization, yardline kink sweeps, Veo solvePnP comparisons. Kept in tree so the build path is visible, not airbrushed.
> - **Reproducible environment.** `./run.sh setup` picks a compatible Python 3.10–3.13, builds `.venv`, installs pinned deps. `numpy<2.0` and the EasyOCR/scikit-image transitive ABI conflict are explicitly addressed in `requirements.txt`.
>
> **Quickstart**
>
> ```bash
> ./run.sh setup       # create .venv + install deps
> ./run.sh validate    # check torch/MPS, ultralytics, ffmpeg, input video
> ./run.sh test        # detection on the 2-min test clip + annotated preview
> ./run.sh classify    # team-color classification on existing detections
> ./run.sh ocr         # OCR jersey numbers on home-team tracks (PARSeq backend)
> ./run.sh full        # full-match detection (yolo26m, ~90 min on M-series)
> ```
>
> See **[`GAMEPLAY_ANALYSIS.md`](GAMEPLAY_ANALYSIS.md)** for the v0 gameplay-analysis pipeline (lens calibration → match calibration → ball detection → pitch projection → possession → tactical view) and **[`run.sh help`](run.sh)** for every command.

---

## Pipeline overview

The project started as a single-player tracker ("follow #15 through the whole match") and is being extended into match analysis (possession, tactical top-down view, future events/highlights).

```
Video (Veo dual-cam 2048×2048 OR per-lens 4K)
          │
          ▼
    detect_track.py                YOLO26m + ByteTrack
          │
          ├─ detections.jsonl      (persons + ball, @ 5 fps)
          │
          ▼
    team_classify.py               K-means on torso chroma
          │
          ├─ team_labels.json      (home / away / sideline / unknown)
          │
          ▼
    jersey_ocr.py                  PARSeq (default) or EasyOCR
          │
          └─ jersey_numbers.json   (per-track best read + confidence)

  -- gameplay analysis (v0) layer --

    calibrate_lens.py              fisheye self-calibration from straight pitch lines
    calibrate_match.py             pitch-keypoint clicker + period boundaries + GK colors
        OR
    parse_veo_calib.py             Veo factory calibration JSON → match.json (no clicking)

          │
          ▼
    project_to_pitch.py            per-camera homography → pitch meters
    ball_track.py                  Kalman smoothing on sparse ball detections
    possession.py                  on-ball / contested / loose attribution + temporal smoothing
    tactical_view.py               top-down 1000×640 mp4
```

## Repository layout

```
jersey-tracker/
├── run.sh                 # one runner for every command
├── config.yaml            # per-match config (video path, target player, pitch, model, etc.)
├── requirements.txt       # pinned Python deps (numpy<2.0 explicitly)
├── PLAN.md                # 4K per-lens + auto-pan plan
├── GAMEPLAY_ANALYSIS.md   # v0 gameplay-analysis design + locked decisions
├── IMPLEMENTATION_NOTES.md# what each new file does, mapped to PLAN phases
├── PIPELINE_AUDIT.md      # state-of-pipeline against the new 4K inputs
└── scripts/
    ├── detect_track.py        # Stage 1: YOLO + ByteTrack (persons + ball)
    ├── team_classify.py       # Stage 2: torso-color K-means
    ├── jersey_ocr.py          # Stage 3: PARSeq / EasyOCR
    ├── calibrate_lens.py      # Stage A.0: fisheye K, D from straight-line clicks
    ├── calibrate_match.py     # Stage A: pitch keypoint clicker + per-period directions
    ├── parse_veo_calib.py     # Stage A alt: build match.json from Veo's calibration JSON
    ├── project_to_pitch.py    # Stage C: pixels → pitch meters
    ├── ball_track.py          # Stage B.5: Kalman-smooth sparse ball
    ├── possession.py          # Stage D: on-ball attribution
    ├── tactical_view.py       # Stage F3: top-down render
    ├── run_parallel.py        # chunked parallel detection (15-min slices, IoU stitching)
    ├── analyze.py             # distance / heatmaps / off-ball / formation / events
    ├── trackio.py             # shared Parquet/JSONL writer + resumable progress sidecar
    ├── stitch_pano_video.py   # cylindrical / panini / pinhole panorama for the per-lens layout
    ├── undistort_video.py     # ffmpeg-encoded full-video undistortion (auto-picks hevc_videotoolbox on Mac)
    ├── ...                    # other production scripts: clip_highlights, validate_env, find_player, ...
    └── _*.py                  # exploration scripts — panorama-tile sweeps, fisheye-residual fits,
                               # yardline kink sweeps, Veo solvePnP comparisons, smoke tests, etc.
                               # Kept in-tree intentionally so the build path is visible.
```

## Inputs

The primary input is a **Veo dual-camera youth-soccer match video**. The pipeline supports three layouts (set in `config.yaml` under `source.layout`):

- `dual` — one stacked 2048×2048 mp4, top half = camera A, bottom half = camera B (legacy Veo export)
- `per_lens` — two separate 4K per-lens mp4s (`video_left`, `video_right`)
- `single` — single-camera director-cut mp4

For the **per_lens** path, Veo's factory calibration JSON (`data/calibration/veo_raw.json`, scrape-able from the Veo app's network tab) feeds `parse_veo_calib.py` and the pipeline skips both interactive calibration steps.

Source videos and detection outputs are gitignored — `data/` ships empty in this repo. Drop your own match video into `data/clips/` (or set `source.video` in `config.yaml`), then run `./run.sh setup` and `./run.sh test`.

## Configuration

`config.yaml` is the single source of truth. Highlights:

```yaml
source:
  video: "data/clips/full_match.mp4"
  layout: "dual"

target_player:
  jersey_number: 15
  team: "home"

teams:
  home:
    display_name: "Home"
    jersey_color: "#1f8a3a"   # green
  away:
    display_name: "Opponent"
    jersey_color: "#c0392b"   # red

detection:
  model: "yolo26m.pt"          # nano/small/medium/large all supported
  confidence_threshold: 0.35
  imgsz: 1280
  fps_sample: 5

ball_detection:
  class_id: 32                 # COCO sports-ball
  confidence_threshold: 0.15
  fps_sample: 5

pitch:
  length_m: 100.0
  width_m: 64.0

possession:
  on_ball_distance_m: 2.0
  contested_distance_m: 3.0
  loose_distance_m: 5.0
  smoothing_window_s: 1.0
```

See the file itself for the complete set of options including tactical-view canvas size, output file paths, and tracker config.

## Models

YOLO weights are not committed (gitignored as `*.pt`). They download on first use via Ultralytics. Recommended:

| Model | Use case |
|---|---|
| `yolo26n.pt` | Quick CPU smoke tests, `./run.sh test` |
| `yolo26m.pt` | Default for full match runs on M-series |
| `yolo26l.pt` | Highest quality, slower |
| `yolo11*` | Still supported as fallback |

YOLO26 (Jan 2026) added ProgLoss + STAL which specifically improves small-object recall — meaningful for distant players on the top-camera half (~30–60 px tall).

## Performance

On Apple Silicon (M-series with MPS):

- Detection on a 2-min test clip with `yolo26n` + `imgsz=960`: a few minutes
- Full-match (~93 min) with `yolo26m` + `imgsz=1280`: ~90 min single-process
- `./run.sh parallel` (15-min chunks, 30 s overlap, 2 workers): ~1.5–2× faster than `full`, with track IDs stitched across chunk boundaries via IoU matching

## OCR backends

Two backends, switchable via `--backend`:

- **PARSeq** (default) — transformer-based scene-text recognizer, runs on MPS, substantially better than CRNN on stylized jersey numbers.
- **EasyOCR** — CRNN + CRAFT detector, useful as a baseline for A/B comparison.

`./run.sh ocr-debug` dumps every OCR crop + its read into `data/detections/ocr_crops/<backend>/` so you can eyeball misreads.

## Development notes

- The `scripts/_*.py` files are intentional. They're scratch from working through panorama stitching, lens calibration residuals, Veo solvePnP comparisons, etc. Kept in tree because the half-finished investigations are part of the story; the production scripts that came out of them are everything not prefixed with `_`.
- Smoke tests for phases 1–4 of `PLAN.md` are in `scripts/_smoke_phase{1..4}.py`. They run without torch/YOLO using synthetic data, so they're useful as fast contract checks.
- `trackio.py` is shared infrastructure — Parquet/JSONL streaming writer with a resumable progress sidecar — used across the new 4K per-lens scripts.

## Status

Active personal project. Single-player pipeline (Stages 1–3) is solid; the v0 gameplay-analysis layer (calibration → ball → projection → possession → tactical view) ran end-to-end on the 2-minute test clip on `feature/gameplay-analysis` as of 2026-04-21. Stages D (events) and F1/F2 (highlight clips, metrics report) are scoped in `GAMEPLAY_ANALYSIS.md` but not yet implemented.

## License

[MIT](LICENSE) © Adam Harris

## Acknowledgments

- [Ultralytics](https://github.com/ultralytics/ultralytics) for YOLO26/11 + built-in ByteTrack
- [PARSeq](https://github.com/baudm/parseq) (Bautista & Atienza, ECCV 2022) for jersey-number OCR
- [EasyOCR](https://github.com/JaidedAI/EasyOCR) for the alternate OCR backend
- [OpenCV](https://opencv.org/) for everything image-processing
- [Veo](https://www.veo.co/) for the dual-camera youth-match capture format that started this whole thing
