# Phase 0 audit — pipeline vs. 4K per-lens inputs

Baseline audit of the existing scripts against the new inputs
(`full_match_left.mp4`, `full_match_right.mp4`, both 3840×2160 @ 30 fps,
and the already-produced undistorted variants `*_und.mp4`).

Inputs on disk today:

| file | dims | fps | dur | role |
|------|------|----:|----:|------|
| `full_match_left.mp4` / `full_match_right.mp4` | 3840×2160 | 30 | 93:12 | raw per-lens (fisheye) |
| `full_match_left_und.mp4` / `full_match_right_und.mp4` | 3840×2160 | 30 | 93:12 | already forward-remapped (undistorted) |
| `_smoke.mp4` | 3840×2160 | 30 | 10s | smoke-test clip (matches the 4K per-lens shape) |
| `full_match.mp4` / `full_match2.mp4` | 2048×2048 | 29.97 | 93:12 | legacy stacked dual — what current scripts are built around |
| `left.mp4` / `right.mp4` | 2048×1024 | 29.97 | 122s | legacy per-lens crops of the stacked layout |
| `test_clip_120s.mp4` | 2048×2048 | 29.97 | 122s | legacy 2-min smoke |
| `_bench_full4k.mp4` / `_bench_1080p.mp4` | 3840×2160 / 1920×1080 | 30 | — | detection benchmark clips |

## Stage-by-stage verdict

| stage | script | works on stacked 2048² | works on per-lens 4K | notes |
|-------|--------|:-------:|:-------:|------|
| calibration parse | `parse_veo_calib.py` | yes | **partial** — infers `W_half=W_full`, `H_half=H_full//2` from a stacked video; for per-lens we need to call `build_match_json(video_w=3840, video_h_per_half=2160)` directly or add a new CLI flag. |
| undistort | `undistort_video.py` | n/a | **yes** (already produced `*_und.mp4`) |
| stitch / virtual cam | `stitch_pano_video.py` | n/a | **yes** — already takes `--left` + `--right` per-lens, any W×H. Missing: per-frame dynamic (yaw, pitch, fov) input for auto-pan. |
| person det + track | `detect_track.py` | **yes** | **no** — layout is `dual` (stacked) or `single` (one full camera). Needs a `per_lens` layout that reads TWO videos in parallel and tags detections `camera: top`/`bot`. |
| ball det + smooth | `detect_track.py --with-ball` + `ball_track.py` | **yes** | **no** — same layout issue + smoother runs in pixel space and resets on camera change. Plan calls for pitch-space fusion so both lenses contribute. |
| project to pitch | `project_to_pitch.py` | **yes** | **yes** if `match.json` is regenerated at 3840×2160 AND per-camera `image_size[1]` + `cam_split` logic lets y-offset be 0 for both cams (i.e. each lens is its own full video). Needs a one-line change in `image_size_split()`. |
| team colors | `team_classify.py` | **yes** | **no** — opens ONE `source.video` and slices `frame_bbox` out of it. For per-lens it must open two videos and dispatch per `camera` field. |
| jersey OCR | `jersey_ocr.py` | **yes** | **no** — same single-video assumption. |
| possession | `possession.py` | **yes** | **yes** — reads `pitch_tracks.jsonl` only, no video. Unchanged. |
| tactical view | `tactical_view.py` | **yes** | **yes** — reads `pitch_tracks.jsonl` only. Unchanged. |

## What breaks first when you point the current scripts at the 4K files

1. `detect_track.py --input data/clips/full_match_left.mp4 --layout dual` would try to `split_dual` a 3840×2160 frame into two 3840×1080 halves and feed them to YOLO as if they were both cameras. Detections would land but be physically meaningless (the top half is the top half of ONE lens, not two lenses).
2. `project_to_pitch.py` would read the old `match.json` (image_size 2048×1024) and apply that `H` to 3840-wide pixels — every pitch coord off by a factor of ~1.9×.
3. `team_classify.py` and `jersey_ocr.py` would open the wrong video (e.g. `full_match_left.mp4`) for detections whose `camera` is `"bot"` (the right lens).

## What can be reused as-is

- `parse_veo_calib.py`'s `scale_K_uniform_cropped` handles 4K trivially (`s=1`, no crop).
  So producing a 4K per-lens `match.json` is a 10-line script.
- `project_to_pitch.py`'s lens undistort chain (`undistortPoints` with P_undistorted)
  works for any K/D.
- The ByteTrack config, YOLO model choice, and target-player pipeline are all
  lens-agnostic once `camera: top/bot` tagging survives the layout change.
- `stitch_pano_video.py`'s ray-generation + remap pipeline is the right primitive
  for the Phase-2 auto-pan — we just need to feed it a time-varying
  (yaw, pitch, fov) instead of one static set.

## Calibration residual status (from memory notes)

- Veo's factory extrinsics currently produce ~65 px mean residual on the 4 selected
  corners at 2048×1024. At 4K (3840×2160) the same error scales to ~122 px.
- `_veo_bundle_fit.py` found a 6-DOF delta (+1.92° X-rot, +2.75 m Y-trans on camera2world)
  that drops this to ~15 px at 2048×1024 — but the fit is overconstrained on 4 points.
- For Phase 1+ we ship the unmodified Veo extrinsics. At 35 m that's ~2 m of pitch
  error, which is acceptable for ball tracking + auto-pan but tight for offside/tactical.
- Revisit when we have more ground-truth correspondences.

## Recommended per-stage upgrades

1. **New `match_4k.json`** — call `parse_veo_calib.py` in a per-lens mode that
   writes image_size `[3840, 2160]`, `K = K_native` (no scale), and fits `H`
   against the 3840×2160 projection grid.
2. **New layout `per_lens`** — accept `video_left` + `video_right` in config;
   each detector opens one file; detections tag `camera` as `top` (left) or
   `bot` (right). `bbox == frame_bbox` in this mode (no stacking offset).
3. **Ball Kalman in pitch coords** — project per-lens candidates through `H`
   into meters, fuse with nearest-neighbor in pitch space, run the Kalman on
   `(x_m, y_m)`. Eliminates the "reset on camera change" artifact.
4. **Per-video crop dispatch** — `team_classify.py` + `jersey_ocr.py` learn
   `video_left`/`video_right` and open the correct file per `camera` field.
5. **Pan controller** — new `pan_controller.py` converts
   `(time, pitch_x, pitch_y) → (yaw, pitch, fov)` using the Veo
   camera2world matrix and a smoothing model.
6. **Stitch dynamic** — extend `stitch_pano_video.py` to accept a per-frame
   pan CSV (`frame, yaw_deg, pitch_deg, fov_x_deg`) and rebuild maps
   incrementally or interpolate between precomputed maps.

That list is what Phase 1+2+3 should deliver; each one is a local edit to
an existing script plus (in 2 places) a small new module.
