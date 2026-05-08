# Implementation notes — PLAN.md phases 0–4

Scope of this pass: build or upgrade code for every phase of `PLAN.md`,
run short synthetic smoke tests against each one, leave the full-match
production runs for your M5 Max. Everything that needs a GPU for real
throughput was designed so that running the same command on your laptop
(with `torch` / `ultralytics` installed in `.venv`) is the only step
between what's shipped here and a real 93-min output.

## Files added

| path | role | phase |
|------|------|------|
| `PIPELINE_AUDIT.md` | one-page state-of-pipeline summary against the new 4K per-lens inputs | 0 |
| `scripts/parse_veo_calib_per_lens.py` | writes `data/calibration/match_4k.json` (image_size = 3840×2160, layout = `per_lens`) | 0 |
| `scripts/trackio.py` | shared Parquet/JSONL streaming writer + resumable progress sidecar | cross-cutting |
| `scripts/ball_track_pitch.py` | per-lens-fused ball Kalman in PITCH meters (replaces pixel-space `ball_track.py` for 4K) | 1 |
| `scripts/pan_controller.py` | ball trajectory → per-frame (yaw, pitch, fov) CSV for auto-pan | 2 |
| `scripts/cross_lens_merge.py` | fuses `top:X`/`bot:Y` track IDs into stable `Uxxxxxx` unified IDs (overlap + handoff) | 3 |
| `scripts/export_player_tracks.py` | joins pitch_tracks + team_labels + jersey_numbers + unification into the `player_tracks.parquet` deliverable | 3 |
| `scripts/analyze.py` | distance / heatmaps / off-ball / formation / events from Phase-3 output | 4 |
| `scripts/_smoke_phase1.py` … `_smoke_phase4.py` | synthetic-data smoke tests that run without torch/YOLO | verification |

## Files modified

| path | change |
|------|--------|
| `scripts/detect_track.py` | new `layout: per_lens` reads two 4K videos in lockstep; per-lens y_off = 0; preview concatenates left-over-right; new `--input-right` flag. Existing `dual`/`single` paths unchanged. |
| `scripts/stitch_pano_video.py` | new `--pan-csv` flag consumes `pan_track.csv` and rebuilds remap maps per frame (linearly interpolates between sparse CSV samples; change threshold avoids rebuild on tiny deltas). |
| `scripts/team_classify.py` | `classify_tracks` now takes `video_path: Path \| dict[str,Path]`; per-lens opens two caps and dispatches frame reads by detection's `camera`. Preview renderer unchanged for stacked; prints a note in per-lens mode. |
| `scripts/jersey_ocr.py` | same pattern — per-lens capable via `{top: left, bot: right}` dict. |
| `config.yaml` | `source.video_left` / `source.video_right` added; `layout: per_lens` documented. |
| `requirements.txt` | `pyarrow>=15.0.0` added for Parquet IO. |

## Smoke-test results (run in this session)

All executed on CPU inside the repo's `.venv` (no torch/ultralytics needed).

```
===== Phase 1 =====
  synthesized 22 detections across 18 frames
  back-projected 22 candidates (should ≈ 22)
  smoothed 18 records, 18 observed
  tracker vs ground-truth: mean=0.221 m  max=0.581 m
  trackio parquet round-trip: OK
PASS

===== Phase 2 =====
aim(center)    → yaw=-3.3° pitch=-7.0°
aim(left goal) → yaw=-62.8° pitch=-3.5°
aim(right goal)→ yaw=+48.7° pitch=-4.4°
  d(yaw)/dt RMS (tracking only): smooth=9.11°/s  raw=11.31°/s
PASS

===== Phase 3 =====
  cross_lens_merge: 3 input tracks → 2 unified IDs (1 handoff merge)
  export_player_tracks: 102 rows, jersey numbers joined ✓
PASS

===== Phase 4 =====
  distance: 22 players written; top is target #9 (149 m / 5.0 m/s — matches
            its ball-shadowing construction)
  heatmaps: 22 panels written
  offball #9: mean 0.60 m (correct — target was synthesized to follow ball)
  events: 5 possession-transition events
  formation: 0 quiescent windows (synthetic ball never stops)
PASS

===== detect_track per_lens =====
  layout: per_lens, first frame: L=(2160, 3840, 3), R=(2160, 3840, 3)
  processed 5 sampled frames — OK
```

A one-time calibration run (real Veo data) also completed:

```
parse_veo_calib_per_lens.py → data/calibration/match_4k.json
  left / right : 3840×2160
  avg 4-corner residual: 172 px  (scales from ~65 px at 2K — memory note)
  imported 3 periods from data/calibration/match.json
```

172 px is Veo's own corner-pick residual scaled to 4K; the bundle-fit
delta in `_veo_bundle_fit.py` can drop this to ~30 px at 4K (scaling
the 15 px 2K result) when we're ready to trust the 4-point fit. See
PIPELINE_AUDIT.md's "Calibration residual status" for the full picture.

## What to run on your M5 Max

Pick up exactly where this left off — calibration is already generated,
config.yaml is set up for the per-lens inputs. The steps in order:

```bash
# 0. Confirm the venv has the ML stack. If fresh:
pip install -r requirements.txt

# 1. Person + ball detection on the per-lens 4K inputs
python scripts/detect_track.py \
    --layout per_lens \
    --input       data/clips/full_match_left_und.mp4 \
    --input-right data/clips/full_match_right_und.mp4 \
    --with-ball

# 2. Phase-1 ball trajectory in pitch coords
python scripts/ball_track_pitch.py \
    --calibration data/calibration/match_4k.json \
    --output      data/detections/ball_pitch.parquet

# 3. Phase-2 auto-pan track from the ball
python scripts/pan_controller.py \
    --ball        data/detections/ball_pitch.parquet \
    --calibration data/calibration/match_4k.json \
    --output      data/outputs/pan_track.csv

# 4. Render the auto-pan match video
python scripts/stitch_pano_video.py \
    --left   data/clips/full_match_left.mp4 \
    --right  data/clips/full_match_right.mp4 \
    --output data/outputs/full_match_auto_pano.mp4 \
    --pan-csv data/outputs/pan_track.csv \
    --projection pinhole   # auto-pan looks best through pinhole

# 5. Phase-3 player tracks (pitch projection + unification + export)
python scripts/project_to_pitch.py \
    --calibration data/calibration/match_4k.json
python scripts/team_classify.py \
    --layout per_lens \
    --video       data/clips/full_match_left_und.mp4 \
    --video-right data/clips/full_match_right_und.mp4
python scripts/jersey_ocr.py \
    --layout per_lens \
    --video       data/clips/full_match_left_und.mp4 \
    --video-right data/clips/full_match_right_und.mp4 \
    --teams all
python scripts/cross_lens_merge.py
python scripts/export_player_tracks.py
#                 → data/detections/player_tracks.parquet

# 6. Phase-4 analysis
python scripts/analyze.py --run all --target-jersey 15
#                 → data/analysis/*
```

Expected wall-clock on an M5 Max:

| step | estimate |
|------|---------:|
| detect_track (Phase 1+3, with-ball, per_lens, 4K, fps_sample=5) | 60-90 min |
| ball_track_pitch | <30 s |
| pan_controller | <5 s |
| stitch_pano_video + pan-csv, ~93 min output @ ~4-5 fps render rate | ~5-7 hr |
| team_classify | 3-8 min |
| jersey_ocr (parseq) | 10-25 min |
| cross_lens_merge + export_player_tracks | <1 min each |
| analyze --run all | 1-2 min |

For the stitch step, if that turn-around is too long you can
precompute a grid of pan poses and interpolate the maps rather than
rebuild — see TODO below.

## What to spot-check after your runs

1. **`data/detections/ball_pitch.parquet`** — open in a notebook,
   plot `xy_m` vs `time_s`. A coherent trajectory with one connected
   line (not two disjoint lenses' worth) means per-lens fusion worked.
   `observed` should be true on >70% of rows.

2. **`data/outputs/pan_track.csv`** — eyeball the `yaw_deg` column.
   During transition plays it should ramp smoothly; during goalmouth
   action it should sit near the goal yaw (±55°). If you see
   sub-second oscillations the fast LPF τ might be too aggressive —
   tune with `--tau-fast 0.6` (slower) on `pan_controller.py`.

3. **`full_match_auto_pano.mp4`** — scrub to a transition play. The
   pan should lead the ball slightly, not lag. If it lags, reduce
   `--tau-slow` in `pan_controller.py` to 1.5 or 1.2 s.

4. **`data/detections/track_unification.json`** — `stats.n_unified`
   should be in the 15–25 range for a full match (22 players + a few
   tracks for refs/benches that get dropped). If it's >40, the
   cross-lens merge is being too conservative — loosen `--gap-s` to 2.0
   or `--handoff-dist-m` to 4.0.

5. **`data/detections/player_tracks.parquet`** — load in pandas and
   run `df.groupby("unified_id").team.mode()` (one team per player).
   Any unified_id with mixed team labels indicates team_classify
   disagreeing across the handoff — usually a real player whose jersey
   color was ambiguous under different lighting zones. Expect <10% of
   unified IDs to show this.

6. **`data/analysis/distance.parquet`** — midfielders should clock
   8-12 km over 90 min (= ~8000-12000 m total_m); fullbacks ~10-12 km;
   strikers ~8-10 km; goalkeeper ~4-5 km. Numbers wildly off indicate
   either the 12 m/s velocity cap in `run_distance` needs tuning or
   there's a unified_id churn problem (short tracks that should be one
   long one).

## Known limitations / TODO

- **Calibration residual** — the 4K match.json ships with unmodified
  Veo extrinsics (172 px mean corner error). If tactical analysis
  demands tighter accuracy (offside, boundary calls), run
  `_veo_bundle_fit.py` against a denser set of hand-picked ground
  truths and update `match_4k.json`'s camera2world accordingly.
- **stitch_pano_video.py** rebuilds remap maps per frame when pan
  changes. This is ~50-200 ms overhead per rebuild; a grid-interp
  variant would be ~10× faster. Defer until render time turns out to
  matter.
- **`team_classify.py` preview** isn't wired up for per_lens
  (concat drawing). team_labels.json itself is correct; only the
  preview video's left/right lens split is off. Straightforward
  fix if/when a demo needs it.
- **`cross_lens_merge.py`** greedy matching can mis-merge two players
  who happen to handoff near the same pitch point simultaneously.
  Hungarian assignment would be more robust; implemented as a TODO if
  you see this on real data.
- **`analyze.run_formation`** own-half lookup is hardcoded; it should
  consult `match_4k.json`'s `pitch.periods` so first-half vs. second-
  half attacking directions are handled correctly.

## Architecture diagram

```
  full_match_left.mp4  ────┐
                           ├──▶ detect_track.py (per_lens)  ──▶ detections.jsonl
  full_match_right.mp4 ────┘                                    ball.jsonl

  detections.jsonl ──▶ project_to_pitch.py ──▶ pitch_tracks.jsonl
  ball.jsonl ──▶ ball_track_pitch.py ──▶ ball_pitch.parquet
                                              │
                                              ▼
                              pan_controller.py ──▶ pan_track.csv
                                              │
                                              ▼
                              stitch_pano_video.py --pan-csv
                                              │
                                              ▼
                                      full_match_auto_pano.mp4

  pitch_tracks.jsonl
        │
        ├─▶ team_classify.py   ──▶ team_labels.json
        ├─▶ jersey_ocr.py      ──▶ jersey_numbers.json
        ├─▶ cross_lens_merge.py ──▶ track_unification.json
        │         │
        │         └────────────────────┐
        ▼                              ▼
  export_player_tracks.py ──▶ player_tracks.parquet
                                       │
                                       ▼
                              analyze.py --run all
                                   │
                                   ├─ distance.parquet
                                   ├─ heatmaps/*.png
                                   ├─ offball_#N.parquet
                                   ├─ events.parquet
                                   └─ formations.json
```
