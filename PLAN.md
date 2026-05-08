# Jersey-tracker: plan for ball tracking, auto-panning, and player analysis

The project already has a substantial tracking pipeline (~3000 lines across
`detect_track.py`, `team_classify.py`, `jersey_ocr.py`, `ball_track.py`,
`possession.py`, `tactical_view.py`). The next steps aren't "build from
scratch" but "upgrade to the new 4K per-lens inputs" and "close the loop
back into the panning engine."

---

## Where we are today

**Inputs**
- `data/clips/full_match_left.mp4` — native 4K per-lens video (3840×2160 HEVC, hvc1-tagged for QuickTime)
- `data/clips/full_match_right.mp4` — same
- `data/calibration/veo_raw.json` — Veo factory calibration (K, D, extrinsics per lens)
- `data/calibration/match.json` — derived per-lens K/D + homography

**Scripts working on the new inputs**
- `scripts/undistort_video.py` — streams each lens through cv2.remap + ffmpeg encoder. Auto-picks the best hardware encoder on any platform (hevc_videotoolbox on Mac).
- `scripts/stitch_pano_video.py` — combines both lenses into one panorama video with configurable projection (cylindrical, panini, pinhole, zones) and aim (yaw/pitch/FOV).

**Pan presets locked in**

| Preset | Yaw | Pitch | FOV (x × y) | Notes |
|--------|----:|------:|------------:|-------|
| LEFT   | −76°|  −10° | 40° × 22.5° | 16:9. Left goal area + approach to near-left corner. Near-left corner itself is behind camera optically. |
| CENTER |  −5°|  −20° | 100° × 35°  | ~3:1 strip. Near-sideline + mid-field. Top 2/3 of far field intentionally out. |
| RIGHT  | +55°|  −10° | 50° × 28.1° | 16:9. Near-right corner IS visible + right goal area. Asymmetric with LEFT because the Veo pole is at world X=−3.46 (off-center by 3.46 m toward the −X side). |

**Calibration residual** is currently ~65 px on Veo's own 4 selected corners.
A 6-DOF bundle fit in `scripts/_veo_bundle_fit.py` reduces this to ~15 px
with a delta of (+1.92° X-rotation, +2.75 m Y-translation) but is overfit
to 4 points; not production-ready without more ground-truth.

**Known limits**
- Near-left corner at yaw=−95.5° is geometrically behind the camera's
  optical axis — no lens samples reach it. This is a mount-position
  limitation, not software.
- cv2.undistortPoints (inverse solver) only removes 58% of Veo's rational
  distortion — always use forward remap (cv2.remap + precomputed maps).

---

## Phase 0 — baseline audit (1-2 days)

Before changing anything, verify what of the existing pipeline already works
on the new 4K per-lens inputs.

**Tasks**
1. Run `detect_track.py` → `ball_track.py` → `tactical_view.py` against
   `full_match_left.mp4` + `full_match_right.mp4`. Document what breaks
   (paths, resolution assumptions, detector thresholds, calibration hooks).
2. Identify which scripts assume the old stacked 2048×2048 input vs.
   per-lens native. Likely: most of them assume stacked, because that's
   what `preview_undistort.py` etc. were built against.
3. Benchmark detection quality at 4K vs. downscaled. Does the detector
   gain meaningfully from 4K, or does its max effective resolution cap
   out at 1080p anyway?

**Deliverable**: a one-page "state of the pipeline at 4K" summary with
pass/fail per stage and a list of places that need per-lens-native ports.

---

## Phase 1 — ball tracking at 4K (1 week)

**Goal**: accurate `(time, pitch_x, pitch_y)` ball trajectory over the full
93-min match.

**Sub-steps**
1. **Detect** — per-lens detector on undistorted 4K. Ball at 35-60 m distance
   is 4-8 px, right at the edge of reliable detection. Use motion-based
   candidate generation (background subtraction + blob detection) plus a
   small CNN classifier to filter. Scaffolding is in `ball_track.py` but
   needs re-tuning for the new input resolution.
2. **Fuse per-lens** — each lens produces candidate ball positions in its
   undistorted pixel frame. Project both to world pitch plane via the `H`
   matrices in `match.json`. Overlap zone gets a dedupe step
   (nearest-neighbor in pitch coords).
3. **Temporal smoothing** — Kalman filter in pitch coords with a motion
   model that allows for sudden kicks (quick velocity change). The existing
   `ball_track.py` already implements this; revisit parameters.
4. **Validation** — plot ball trajectory on a tactical view and spot-check
   against the stitched pano. Measure % of frames with a confident ball
   position.

**Deliverable**: `data/ball_trajectory.csv` with
`(time, pitch_x_m, pitch_y_m, confidence)` for the whole match.

---

## Phase 2 — auto-panning driven by the ball (3-5 days)

**Goal**: make `stitch_pano_video.py` follow the ball automatically instead
of using one of the three fixed presets.

**Sub-steps**
1. **Pan controller** — given ball pitch coords at time `t`, compute
   target `(yaw, pitch_offset, fov)` for the virtual camera. Use the known
   camera2world + lens geometry to back out the angle from the camera to
   the ball's pitch position.
2. **Smoothing** — low-pass filter on the pan. Raw ball track is jittery;
   the camera should glide. Separate gains for short-range jitter (fast)
   vs. big-play movement (slow). Hysteresis on FOV so it doesn't pump in
   and out.
3. **Fallback** — when ball tracking is unconfident for >2 s, hold last
   pan and gradually widen FOV to "waiting" mode.
4. **Integrate** — extend `stitch_pano_video.py` to accept a per-frame
   `(yaw, pitch, fov)` CSV and render the full match with dynamic pan
   instead of a static preset.

**Deliverable**: `full_match_auto_pano.mp4` — the match presented through
a camera that follows the action, matching what Veo's AI camera does.

---

## Phase 3 — player tracking at 4K (1-2 weeks)

**Goal**: consistent track ID + team + jersey number for each player across
the full match.

**Sub-steps**
1. **Player detection** — YOLO v11 (or similar) on per-lens undistorted 4K.
   22 players split between 2 lenses, ~50-60 px tall at typical distances —
   comfortable for current detectors. Tune confidence threshold for the
   specific field colors.
2. **Per-lens tracking** — ByteTrack or OC-SORT to maintain IDs within each
   lens. Expect track breaks at mid-field where players cross the lens
   boundary.
3. **Cross-lens handoff** — when a player leaves one lens and appears in
   the other, merge IDs by nearest-neighbor in pitch coords + team color
   consistency.
4. **Team classification** — `team_classify.py` already exists; run it
   against the new tracks.
5. **Jersey number** — `jersey_ocr.py` already exists. 4K source should
   meaningfully improve OCR accuracy over the old 2048×1024 stacked input.
   This is the biggest quality upgrade from the new per-lens source.

**Deliverable**: `data/player_tracks.csv` with
`(time, track_id, team, jersey_num, pitch_x, pitch_y)` for every frame.

---

## Phase 4 — analysis (ongoing)

Once Phase 3 exists, analysis outputs are cheap to generate. Priority
order:

1. **Possession stats** — already partially built (`possession.py`).
   Team-level possession %, possession chain lengths, turnovers.
2. **Distance covered per player** — integrate velocity over time per
   track_id. Leaderboard per game.
3. **Heatmaps** — 2D histogram of each player's pitch positions. Reveals
   formation and preferred zones.
4. **Off-ball behavior** — for a specified player, plot their position
   relative to the ball over time. Does the striker make runs? Does the
   defender cover?
5. **Formation snapshots** — cluster player positions per team at
   ball-out-of-play moments to detect formation (4-4-2, 4-3-3, etc.).
6. **Event detection** — derive events (pass, shot, turnover) from ball +
   player trajectories + possession changes. Requires rules and likely
   some supervised labels.

---

## Cross-cutting concerns

- **Storage** — detection outputs per-frame at 30 fps for 93 min = ~167K
  frames. JSON-lines is OK but Parquet is much smaller and faster for
  post-processing.
- **Incremental compute** — each stage should be resumable so a crash
  doesn't lose hours of work. Checkpoint every N frames.
- **GPU utilization** — detection is the bottleneck. Needs CUDA or Apple
  Silicon MLX / CoreML. Without that, 4K detection is prohibitive on CPU.
- **Calibration trust** — extrinsics residual is ~65 px (or ~15 px with
  bundle-fit delta). At 35 m distance, 65 px ≈ 2 m of pitch error. Fine
  for heatmaps, too coarse for "did player X cross the offside line."
  Revisit by tightening extrinsics with more ground-truth points if
  downstream analysis demands it.

---

## Recommended starting point

1. **Phase 0 (baseline audit) this week.**
2. **Phase 1 (ball tracking at 4K) next week.**

That unblocks Phase 2 (auto-panning), which is the highest-visible-impact
deliverable — replacing the three static presets with one "ball follows
the play" video matching what Veo's AI camera does.

### Open questions before starting

- **Hardware target for detection**: GPU machine available (CUDA via
  Ultralytics YOLO), or Mac-only (CoreML / MLX)? Determines which detector
  we reach for.
- **Resolution tradeoff**: run detection on 4K natively, or downscale to
  1080p for speed? Depends on how small the ball is at 60 m in our
  detector's receptive field. Phase 0 benchmark will answer this.
- **Per-lens vs. stitched detection**: strongly prefer per-lens undistorted
  — clean pinhole geometry for world-coord projection. Stitched pano
  adds curvature/kinks that confuse detectors and complicate coord mapping.
