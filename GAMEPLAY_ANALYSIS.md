# Gameplay Analysis — Plan

Plan for extending `jersey-tracker` from "follow one player through a match"
into a match-analysis pipeline that produces both (a) auto-cut highlight /
lowlight clips and (b) a per-match metrics report (possession, passes,
shots, field tilt, etc.).

Status: **decisions locked in (2026-04-21), thin v0 ready to build.**
Reviewed data contracts against the existing scripts before writing;
file references below are verified.


## 0. Decisions (2026-04-21)

Answers to the open questions that were in sections 11 and 14 of the
original draft. These are now binding on the implementation.

1. **Camera sources: both, coupled.** Metrics come from the dual-cam
   raw video (full pitch visible, trivial homography); highlight /
   lowlight clips come from the director view at matching timestamps.
   Requires both video files per match and a small timestamp-sync step
   between them.
2. **Pitch: 11-a-side youth, 100 × 64 m.** Matches the draft config.
3. **Periods & side-switches: 3 periods, switches irregular.** This is
   youth thirds format — teams may or may not switch sides at each
   break. So `pitch.home_attacks` becomes a **per-period list** of
   `(start_s, end_s, direction)` tuples rather than a single value.
   Calibration gains a "mark period boundaries + home-attack direction
   for each period" sub-step.
4. **Goalkeeper colors: per-match calibration input.** GK colors vary
   match-to-match and aren't known up front. Calibration asks for
   `home.goalkeeper_color` and `away.goalkeeper_color` per match and
   they get added as extra centroids to the team-color palette.
5. **Ball sampling: `fps_sample: 5`, fused with person detection.**
   Same cadence as the person pass. This lets us run a single YOLO
   call per frame with `classes=[0, 32]` (person + sports-ball) instead
   of two passes. Cheaper and simpler. Kalman smoothing fills gaps
   between samples. If ball recall turns out poor, first move is to
   bump to `fps_sample: 3` *for ball only* with a separate pass —
   revisit only if needed.
6. **Build pace: thin v0 first.** See section 10.5 below. ~2–3 days
   to calibration + ball detection + possession + tactical top-down
   view. No events, metrics, or clips yet. Goal is to see the pipeline
   end-to-end on the real Veo video before investing in rules.
7. **Branching: feature branch off main.** `feature/gameplay-analysis`
   for the duration of the v0 build. Merge to main when v0 is running
   on a real match.

These decisions supersede sections 11 and 14 below; those sections are
kept for historical context.


## 1. Goal

Given a Veo dual-camera match video (2048×2048, top/bottom halves, fixed
camera) — or the Veo director view (single-view, AI-panned) — produce:

1. `data/events/events.jsonl` — every detected gameplay event (pass,
   turnover, shot, press, ball-in-final-third entry), with time, team,
   players involved (where cross-camera re-ID allows), and a confidence
   score.
2. `data/events/metrics.json` — team-level aggregates: possession %,
   passes attempted / completed / completion %, shots, turnovers, time in
   attacking third, field tilt.
3. `data/outputs/clips/highlights/` and `.../lowlights/` — ranked .mp4
   clips, ~10–20s each, cut from the source video around the highest /
   lowest-ranked events.
4. `data/outputs/tactical.mp4` — top-down animation of the match (ball +
   players projected onto a pitch diagram). Useful for eyeballing that
   the tracking and homography are correct.
5. `data/outputs/report.md` — human-readable match summary with the
   metrics + links to clips.

These must be **coupled** — they share the same event stream. Writing the
metrics report and cutting the clips are both downstream consumers of
`events.jsonl`.


## 2. What already exists (and how this builds on it)

From the existing scripts, these are the data contracts we can rely on:

**`data/detections/detections.jsonl`** — one line per person detection
per sampled frame. Written by `scripts/detect_track.py`. Fields:

```json
{
  "frame": int,
  "time_s": float,
  "camera": "top" | "bot" | "full",
  "track_id": int | null,
  "bbox":       [x1, y1, x2, y2],   // camera-local coords
  "frame_bbox": [x1, y1, x2, y2],   // full-frame coords
  "confidence": float
}
```

**`data/detections/team_labels.json`** — per-track team assignment.
Written by `scripts/team_classify.py`. Keyed `"{camera}:{track_id}"`:

```json
{
  "top:17": {
    "label": "home" | "away" | "ref" | "sideline" | "unknown",
    "confidence": 0.0..1.0,
    "samples": int,
    "on_field_samples": int,
    "off_field_samples": int,
    "mean_lab": [L, a, b]
  }
}
```

**`data/detections/jersey_numbers.json`** — jersey-number predictions
for tracks on the target team (default: home). Written by
`scripts/jersey_ocr.py`.

These three together are the **identity layer**: we know, per sampled
frame, which person-shaped boxes are on the field, which team they're
on, and — for some home-team tracks — their jersey number.

What's missing for gameplay analysis is the **event layer**: where is
the ball, where is the pitch, who has possession, and what happened.

Two known limitations of the existing layer to flag up front:

- **Cross-camera track re-ID is not solved.** Tracks are namespaced by
  camera (`top:17` ≠ `bot:17`). A player moving from one camera half to
  the other gets a new track ID. This is fine for team-level metrics
  (possession %, team passes) but blocks player-level metrics (passes
  by #15) until re-ID is added. **V1 targets team-level metrics only.**
- **Ball is not detected.** The YOLO calls in `detect_track.py` use
  `classes=[person_class_id]` — class 0 only. Ball will be added as a
  separate stage with its own detector config so it doesn't pollute the
  person-tracking path.


## 3. New stages

Numbered to continue the existing convention (stages 1–3 done, stages
4–6 are single-player stubs). Gameplay analysis is a parallel stage
tree — call it stages A–F.

| Stage | File                             | Purpose                                 |
|-------|----------------------------------|-----------------------------------------|
| A     | `scripts/calibrate_match.py`     | Per-match interactive setup: pitch keypoints per camera half + period boundaries + home-attack direction per period + home/away GK colors. Writes `data/calibration/match.json`. |
| B     | `scripts/ball_track.py`          | Ball detection + Kalman tracking. Fuses with the person pass via `classes=[0, 32]` on the existing `detect_track.py` (new `--with-ball` flag) rather than a separate YOLO call. Writes `data/detections/ball.jsonl`. |
| C     | `scripts/project_to_pitch.py`    | Map every person + ball detection to pitch (x, y) in meters using the homography. Writes `data/detections/pitch_tracks.jsonl`. |
| D     | `scripts/possession.py`          | Per-frame possession attribution + smoothing. Writes `data/events/possession.jsonl`. |
| E     | `scripts/events.py`              | Rule-based event extraction (passes, turnovers, shots, press, third-entries) from possession + ball-motion. Writes `data/events/events.jsonl`. |
| F1    | `scripts/metrics.py`             | Aggregate events → `data/events/metrics.json` and `data/outputs/report.md`. |
| F2    | `scripts/clip_events.py`         | Rank events, cut N highlights + N lowlights via ffmpeg. Writes to `data/outputs/clips/{highlights,lowlights}/`. Supersedes the `clip_highlights.py` stub for the gameplay path. |
| F3    | `scripts/tactical_view.py`       | Render a top-down match animation from `pitch_tracks.jsonl`. Writes `data/outputs/tactical.mp4`. |


## 4. Data contracts (new files)

### `data/calibration/homography.json`

Per-camera pitch homography + pitch geometry.

```json
{
  "pitch": {
    "length_m": 100.0,      // from config; Veo youth often 64–100
    "width_m":  64.0,
    "home_attacks": "right" // "right" means home goal is at x = length_m
  },
  "cameras": {
    "top": {
      "image_size": [2048, 1024],
      "H": [[...3x3 matrix...]],
      "keypoints": [
        {"image_xy": [512, 240], "pitch_xy": [0, 0], "label": "center_mark"},
        ...
      ]
    },
    "bot": { ... }
  }
}
```

### `data/detections/ball.jsonl`

One line per detected ball position. Sparse — ball is missed on many
frames and that's OK; smoothing happens downstream.

```json
{
  "frame": int,
  "time_s": float,
  "camera": "top" | "bot" | "full",
  "bbox":       [x1, y1, x2, y2],
  "frame_bbox": [x1, y1, x2, y2],
  "confidence": float,
  "source": "yolo26" | "yolo_soccer" | "tracknet"
}
```

### `data/detections/pitch_tracks.jsonl`

One line per frame, with every person + the ball projected onto pitch
coordinates. This is the canonical input for every downstream analysis.

```json
{
  "frame": int,
  "time_s": float,
  "ball": { "xy_m": [x, y], "speed_mps": float | null, "confidence": float } | null,
  "players": [
    {
      "track_key": "top:17",
      "team": "home" | "away" | "ref",
      "jersey_number": int | null,
      "xy_m": [x, y],
      "speed_mps": float | null,
      "confidence": float
    },
    ...
  ]
}
```

### `data/events/possession.jsonl`

Continuous possession track — one record per sampled frame.

```json
{
  "frame": int,
  "time_s": float,
  "state": "possession" | "contested" | "loose",
  "team": "home" | "away" | null,
  "possessor": "top:17" | null,
  "distance_m": float | null,
  "ball_xy_m": [x, y] | null
}
```

### `data/events/events.jsonl`

One record per discrete event. The metrics and clip cutters consume this.

```json
{
  "id": "evt_00042",
  "type": "pass" | "turnover" | "shot" | "third_entry" | "press" | "shot_on_goal",
  "start_s": float,
  "end_s": float,
  "team": "home" | "away",
  "from": "top:17" | null,
  "to":   "bot:9"  | null,
  "outcome": "complete" | "incomplete" | "out_of_play" | null,
  "xy_from_m": [x, y] | null,
  "xy_to_m":   [x, y] | null,
  "danger_score": float,      // 0..1, our xT-ish proxy
  "speed_mps": float | null,
  "confidence": float,        // how sure we are this is a real event
  "notes": string | null
}
```

### `data/events/metrics.json`

```json
{
  "match": {
    "source_video": "data/clips/full_match.mp4",
    "duration_s": float,
    "analyzed_from_s": float, "analyzed_to_s": float
  },
  "teams": {
    "home": {
      "possession_pct": float,
      "passes_attempted": int,
      "passes_completed": int,
      "pass_completion_pct": float,
      "shots": int,
      "shots_on_goal": int,
      "turnovers_committed": int,
      "time_in_attacking_third_s": float,
      "field_tilt_pct": float,
      "presses": int,
      "press_successes": int
    },
    "away": { ... }
  },
  "highlights_ranked": ["evt_00042", ...],
  "lowlights_ranked":  ["evt_00089", ...]
}
```


## 5. Algorithms (concrete, v1)

### 5A. Ball detection

V1 plan: start cheap, measure recall on a test clip, decide if we need
to upgrade. Three options in ascending cost:

1. **Reuse YOLO26, add COCO class 32 (sports ball).** Probably weak
   recall on the top camera (distant play) but free. Run at higher
   `imgsz` than the person pass (try 1920 or 2048) because the ball is
   small. Confidence threshold ~0.15 (ball is small and often low-conf).
2. **Roboflow soccer-ball model** (pretrained weights on SoccerNet or
   Roboflow Universe). Usually noticeably better than COCO. Adds a
   download + a dependency but no training.
3. **Fine-tune YOLO on ~100 hand-annotated ball frames from this
   match.** Bumps recall substantially on this specific camera setup.
   Budget 2 hrs of manual labeling + an hour of training.

Ship option 1 in v1. If test-clip evaluation shows > 30% of
possession-worthy frames have no ball detection, move to option 2. Keep
option 3 in reserve.

Track the ball across frames with a simple Kalman filter (constant
velocity model) initialized on the first high-confidence detection. The
filter gives us a ball position even on frames where the detector
missed, which is essential for continuous possession.

### 5B. Pitch calibration

One-time per camera half per venue. `calibrate_pitch.py` pops up a
window, displays a representative frame, and asks the user to click on
8–12 known pitch points (center mark, center circle intersections,
penalty-area corners, goal posts). We solve for the homography via
`cv2.findHomography` on the point correspondences.

For Veo's fixed camera, the homography is stable for the entire match —
we don't need per-frame keypoint detection. This is the single biggest
shortcut compared to broadcast-video analysis pipelines.

If a second match at the same venue uses the same camera position, the
calibration carries over. Keep one `homography.json` per match by
default.

### 5C. Project to pitch

Straightforward: for every detection, use the bottom-center of the bbox
(the player's feet) as the image point, and apply the camera half's
homography to get `(x, y)` in pitch meters. For the ball, use bbox
center.

Speed per track = finite difference of position between sampled frames,
smoothed over a 3-frame window.

### 5D. Possession attribution

For every sampled frame:

1. If no ball position (either detected or Kalman-predicted with recent
   confidence), state = `"loose"`.
2. Find nearest on-field player to ball. Let `d` be distance in meters.
3. If `d > 3.0 m`, state = `"loose"`, possessor = null.
4. If `d < 1.2 m` and nearest-of-other-team is > 2.0 m: state =
   `"possession"`, possessor = that player.
5. Else: state = `"contested"`.

Smooth the per-frame `state` / `possessor` with a 1-second majority
window to kill flicker from noisy ball detections.

### 5E. Events

Rule-based, built on top of the smoothed possession track.

- **Pass**: state transitions `possession(A, team=T) → loose → possession(B, team=T)` with
  total gap < 3.0 s and B ≠ A. `outcome = "complete"`.
- **Incomplete pass**: `possession(A, T) → loose → possession(X, T' ≠ T)`
  with gap < 3.0 s. Or `possession(A, T) → loose` with ball going out
  of bounds (ball `xy_m` outside pitch rectangle).
- **Turnover**: any `possession(*, T) → possession(*, T')` cross-team
  transition, whether via an incomplete pass or an unforced loss.
- **Third entry**: ball's `xy_m.x` crosses into the attacking third while
  under possession by the attacking team. Generates one event per
  crossing, not one per frame.
- **Shot**: ball speed > 15 m/s, direction pointed at goal, launch
  position within the attacking third. Confidence scaled by distance to
  goal and whether a defender is between ball and goal.
- **Shot on goal**: shot whose predicted trajectory intersects the
  goal-mouth rectangle within 1.5 s of launch.
- **Goal**: intentionally **not** auto-detected in v1 — too unreliable
  from Veo camera angles, especially when the net occludes. `events.py`
  flags shot events as `"shot_on_goal"` candidates; a human reviews the
  clips folder and confirms goals. A future `goal_review.py` can take
  confirmed goals and inject them as events.
- **Press**: opponent within 3.0 m of ball carrier while carrier is in
  their own defensive third. Press is `"successful"` if a turnover
  occurs within 2.0 s of the press event.

Every event gets a **`danger_score`** — a simple expected-threat proxy
computed from the ball's pitch position using a grid table. (Hardcode a
12×8 table to start; can be replaced with a real xT model later.) Shots
in the box get the highest danger; passes in your own half get low
danger. Used both for ranking clips and as a per-event weight in the
metrics.

### 5F. Metrics aggregation

Straight aggregation over the events stream with time-based weights
from the possession track. No tricks here.

Field tilt = (time ball is in home's attacking third) / (time ball in
either attacking third), per standard definition.

### 5G. Clip ranking

Per event, `interest = danger_score × speed_factor × outcome_weight`,
where:

- `speed_factor = min(1.0, speed_mps / 20)` — faster events are more
  watchable.
- `outcome_weight`: shots 1.0, turnovers 0.8, third entries 0.5,
  completed passes 0.2 (most passes are not highlights).

Pick top-N by `interest` for highlights. For lowlights, filter to
events where `team == "home"` and event is `turnover` or `incomplete`
in own half — rank by `danger_score × distance_from_home_goal_inv`.

Cut `[event.start_s − 4, event.end_s + 3]` from the source video with
ffmpeg `-ss`/`-to`. Use `-c copy` if the match is already in a web-
friendly codec, else re-encode with `libx264 -crf 20`.

### 5H. Tactical top-down view

Render a stylized 800×500 pitch diagram with home players as green
dots, away as red, ball as white, using the pitch coordinates from
`pitch_tracks.jsonl`. Write at `fps / fps_sample`. This is the single
best sanity check that the full pipeline is working — if the tactical
view looks like soccer, the pipeline is sound. If dots are floating
around randomly, something in the earlier stages is broken.


## 6. Config additions

Add to `config.yaml` (new top-level blocks — existing blocks untouched):

```yaml
pitch:
  length_m: 100.0
  width_m:   64.0
  # Periods with home-attack direction. Youth thirds format: sides may
  # or may not switch between periods. Resolved per-match at calibration
  # time and written into data/calibration/match.json; the values here
  # are just schema placeholders.
  periods:
    - { start_s:    0, end_s: 1200, home_attacks: "right" }
    - { start_s: 1260, end_s: 2460, home_attacks: "left"  }
    - { start_s: 2520, end_s: 3720, home_attacks: "right" }

teams:
  home:
    display_name: "Home"
    jersey_color:    "#1f8a3a"
    goalkeeper_color: null   # resolved per-match at calibration time
  away:
    display_name: "Opponent"
    jersey_color:    "#c0392b"
    goalkeeper_color: null   # resolved per-match at calibration time

ball_detection:
  # Fused single-pass: detect_track.py runs YOLO with classes=[0, 32].
  # No separate ball model invocation needed. The block below just
  # lets us override detector parameters for the ball class.
  coco_class: 32                   # "sports ball"
  confidence_threshold: 0.15       # lower than person (ball is small)
  # fps_sample is shared with person detection (detection.fps_sample).
  kalman:
    max_missing_frames: 30
    process_noise: 0.5
    measurement_noise: 2.0

possession:
  contact_distance_m: 1.2
  loose_distance_m:   3.0
  smoothing_window_s: 1.0

events:
  pass_max_gap_s:       3.0
  shot_min_speed_mps:  15.0
  press_distance_m:     3.0
  press_success_window_s: 2.0

clips:
  top_n_highlights: 15
  top_n_lowlights: 10
  pre_event_s:  4.0
  post_event_s: 3.0
```


## 7. Directory additions

```
data/
  calibration/
    homography.json
  detections/
    detections.jsonl          (already exists)
    team_labels.json          (already exists)
    jersey_numbers.json       (already exists)
    ball.jsonl                (NEW)
    pitch_tracks.jsonl        (NEW)
  events/                     (NEW folder)
    possession.jsonl
    events.jsonl
    metrics.json
  outputs/
    preview_annotated.mp4     (already)
    preview_team.mp4          (already)
    tactical.mp4              (NEW)
    report.md                 (NEW)
    clips/
      highlights/
      lowlights/
```


## 8. `run.sh` additions

```
./run.sh calibrate           # opens the click-tool on the first frame of the match
./run.sh ball                # run ball_track.py on the configured video
./run.sh project             # project detections + ball onto pitch coords
./run.sh events              # run possession + events stages
./run.sh metrics             # aggregate events → metrics.json + report.md
./run.sh clips               # cut highlights + lowlights
./run.sh tactical            # render tactical.mp4
./run.sh analyze             # convenience: ball → project → events → metrics → clips → tactical
```

The existing `full` + `classify` + `ocr` commands stay untouched. A
full gameplay-analysis run on a match would be:

```
./run.sh full           # stage 1: person detect+track
./run.sh classify       # stage 2: team labels
./run.sh calibrate      # stage A: one-off homography (skip if cached)
./run.sh analyze        # stages B–F end-to-end
```

`./run.sh ocr` is optional for gameplay — useful to get jersey numbers
in highlight clip overlays, but not required for team-level metrics.


## 9. Build order + effort

Best-case estimates assuming the quality of the existing codebase
holds and hardware is M-series with MPS.

| #   | Task                                     | Est. effort     | Risk |
|-----|------------------------------------------|-----------------|------|
| 1   | Pitch calibration tool (stage A)         | 0.5 – 1 day     | low  |
| 2   | Ball detection v1 (stage B, option 1)    | 1 – 2 days      | **high** (ball recall is the gating factor) |
| 3   | Ball-track Kalman smoothing              | 0.5 day         | low  |
| 4   | Project-to-pitch (stage C)               | 0.5 day         | low  |
| 5   | Possession attribution (stage D)         | 0.5 day         | low  |
| 6   | Event detection (stage E)                | 1 – 2 days      | med (rule tuning) |
| 7   | Metrics aggregation + report (F1)        | 0.5 day         | low  |
| 8   | Clip extractor (F2)                      | 0.5 day         | low  |
| 9   | Tactical top-down renderer (F3)          | 0.5 – 1 day     | low  |
| 10  | Integration + tuning on real Veo clip    | 1 – 2 days      | med  |
| 11  | Ball detection v2 (fine-tune) *if needed* | 1 day           | med  |

**Serial critical path**: 1 → 2 → 4 → 5 → 6 → 7 → 8, roughly 5–7 days.

Parallel-friendly pieces: 3, 9, 10, 11 can happen alongside the
critical path.

Realistic timeline for a working v1 end-to-end: **1 to 1.5 weeks** of
focused work. Ball detection quality (#2) is the single thing most
likely to blow that estimate.


## 10. Definition of done — v1

1. Running `./run.sh analyze` on a Veo full-match video produces, with
   no manual intervention beyond a one-time calibration:
   - `data/events/events.jsonl`
   - `data/events/metrics.json`
   - `data/outputs/report.md`
   - `data/outputs/tactical.mp4`
   - `data/outputs/clips/highlights/` with 10–15 clips
   - `data/outputs/clips/lowlights/` with 5–10 clips
2. On a 15-minute test clip, human eval confirms:
   - Ball is tracked (detected or Kalman-filled) on ≥ 80 % of frames
     during clear possession sequences.
   - Team possession % within ±10 points of a manual stopwatch count.
   - ≥ 70 % of detected passes are actually passes (no phantom events).
   - Tactical top-down view looks like soccer to the naked eye.
3. The clip folder is watchable end-to-end: highlight clips are
   interesting events, lowlight clips are own-team mistakes, no
   obvious junk clips at the top of the ranking.

Not included in v1 (explicit punts):

- **Goal auto-detection.** Flagged as `shot_on_goal` for human review.
- **Player-level metrics.** Blocked on cross-camera re-ID.
- **xG / real expected-threat model.** Using a hardcoded grid proxy.
- **Offside detection.** Requires ball + 22 players + line detection;
  out of scope.
- **Setpiece classification** (corner, throw-in, free-kick). Easy to
  add via ball-out-of-play detection in v1.1.


## 10.5 v0 scope — thin end-to-end slice (2–3 days)

Per decision #6, v0 is a narrow vertical slice that exercises the
whole pipeline on the real Veo video before we invest in event rules,
metrics, or clip extraction. What v0 includes:

1. **Stage A — `calibrate_match.py`** (fresh script).
   - Loads the first frame of the dual-cam video.
   - Prompts the user to click 8–12 pitch keypoints on each camera half
     (center mark, circle intersections, penalty-area corners, goals).
   - Prompts for period boundary timestamps + home-attack direction per
     period.
   - Prompts for home/away GK colors (eyedropper on a frame, or hex).
   - Solves `cv2.findHomography` per camera half; writes
     `data/calibration/match.json`.
2. **Stage B — fused ball detection.** Extend `detect_track.py` with a
   `--with-ball` flag that adds class 32 to the `classes=` list and
   lowers the per-detection confidence threshold for the ball class.
   Reuses the existing frame iterator, dual-cam split, ByteTrack (for
   people) and parallel/chunk infrastructure. Ball detections land in
   a sibling `ball.jsonl` via a small post-processor that splits the
   combined output by class.
3. **Stage B.5 — `ball_track.py`** (small script). Reads `ball.jsonl`,
   runs a constant-velocity Kalman filter per camera half to smooth
   missed frames, writes `ball_smoothed.jsonl`.
4. **Stage C — `project_to_pitch.py`.** Reads detections + ball +
   team_labels + calibration. For each sampled frame, projects every
   player and the ball into pitch `(x, y)` meters. Writes
   `pitch_tracks.jsonl`. No algorithmic complexity here — pure
   coordinate math, validated by the tactical view below.
5. **Stage D — `possession.py`.** Per-frame nearest-player-to-ball
   attribution with a 1-second majority smoothing window. Writes
   `possession.jsonl`. Basic version only — tune thresholds later.
6. **Stage F3 — `tactical_view.py`.** 800×500 top-down pitch diagram,
   home players as green dots, away as red, ball as white, per-frame
   animation from `pitch_tracks.jsonl`. Possession indicator: a ring
   around the current possessor.

**v0 definition of done**: `./run.sh v0` on a Veo dual-cam test clip
(15 min is enough) produces `data/outputs/tactical.mp4` where (a) the
players are in roughly the right positions on the pitch diagram,
(b) the ball is visible in most possession sequences, and (c) the
possession ring feels right to the eye during clear possessions.

**What v0 explicitly doesn't include**: event detection (stage E),
metrics aggregation (F1), clip extraction (F2), director-view coupling,
cross-camera re-ID, jersey-overlay rendering, any form of report
generation. Those all come in v1 after the v0 loop confirms the
foundation works.

**Not-a-goal for v0**: don't stage real matches yet. Run against one
test clip; iterate on that clip until v0 DoD is met; then turn around
to v1 planning with what we learned.


## 11. Open questions (resolved — see section 0)

1. **Which camera sources do we target first — dual-cam raw, director
   view, or both?** Strong preference: dual-cam raw for metrics (full
   pitch visible, homography is trivial), director view for highlight
   clips (better framing of the action). The pipeline can support
   both, but calibration and possession work best on dual-cam. V1
   should target dual-cam for analysis, with a small path that lets us
   export clips from the corresponding director view at the same
   timestamps if both videos are available.
2. **Pitch dimensions.** Is this full-size adult (105 × 68 m), 11-a-
   side youth (100 × 64 m), or smaller? Drives homography accuracy.
3. **Which half of the dual-cam panorama covers each half of the
   pitch?** I.e., does "top camera" look at home's defensive half or
   attacking half? Needed to set `home_attacks` correctly.
4. **Goalkeeper jersey color.** `team_classify.py` currently classifies
   by chroma angle across configured team colors. If the GK wears a
   color that angle-matches neither team, they'll end up
   `"unknown"` / `"sideline"`. Options: add GK colors as third/fourth
   entries in `config.yaml.teams`, or add a separate `goalkeeper`
   config block. Not urgent for possession (GK rarely has possession
   for long) but affects event correctness.
5. **What FPS does the ball pipeline need?** Person detection runs at
   ~6 fps effective (`fps_sample: 5` on 30 fps video). Ball moves
   much faster — proposing `fps_sample: 2` for ball (15 fps effective)
   but this doubles compute cost for a second full detector pass.
   Worth testing whether `fps_sample: 3` is enough.


## 12. What NOT to build

Things that are tempting but shouldn't happen in v1:

- **An ML-based event classifier.** Rule-based events are less
  impressive but debuggable; an ML classifier without training data
  specific to this level of play will be worse.
- **Cross-camera re-ID.** Hard, partially solved problem. Team-level
  metrics don't need it. Revisit in v1.1 if player-level metrics
  become a priority.
- **A web dashboard.** `report.md` renders in GitHub / any Markdown
  viewer; generating HTML or wiring up a live dashboard is an
  afternoon we can spend later, not now.
- **Cloud compute.** Everything runs locally on the M-series Mac. The
  existing parallel/chunk infrastructure handles match-length video.
  Don't paperwork-drive ourselves into a cloud deployment.


## 13. Integration notes with existing code

- **Reuse, don't fork, `detect_track.py`.** Ball detection runs as a
  separate invocation with its own `classes=[32]` and its own `imgsz`.
  Consider adding a `--mode ball` flag to `detect_track.py` rather
  than creating a new script, to share the frame iterator, dual-cam
  split, and parallel/chunk logic.
- **`team_classify.py`** stays unchanged. `pitch_tracks.jsonl` joins
  in the team label by `"{camera}:{track_id}"` key — the existing
  output format already supports this directly.
- **`clip_highlights.py`** is a stub for the single-player flow. The
  new `clip_events.py` covers the gameplay-analysis flow. Both can
  coexist — they answer different questions. The stub can be filled
  later without colliding.
- **Ultralytics' `model.track(persist=True)`** is what the person
  pipeline uses. For ball, we don't need ByteTrack's identity
  maintenance (there's only one ball); a plain Kalman filter is
  simpler and more robust to missed detections.


## 14. Decision points (resolved — see section 0)

All scoping decisions (build pace, branching) are captured in section 0
above. The original questions are preserved there for historical
context.
