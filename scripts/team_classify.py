#!/usr/bin/env python3
"""
team_classify.py — Stage 2.

Reads detections.jsonl + the source video, samples torso crops per track,
classifies each crop against the configured team colors (plus "referee" and
"unknown" fallbacks), votes per track, and writes team_labels.json.

Pipeline:
  1. Load detections, group by (camera, track_id), drop tracks with too few
     detections (one-shot noise).
  2. For each surviving track, pick up to N evenly-spaced, high-confidence
     detections as crop samples.
  3. Walk the video ONCE. For each frame in the sample plan, slice the
     torso region of every queued bbox.
  4. Mask out grass (green in HSV). Take the median LAB color of the
     remaining pixels — that's the jersey color proxy.
  5. Classify: nearest centroid in LAB space among
        home, away, referee_dark, referee_yellow, goalkeeper_?
     (configured in config.yaml).
  6. Per-track majority vote. Write a JSON map:
        "{camera}:{track_id}": {
           "label": "home"|"away"|"ref"|"unknown",
           "confidence": 0..1,
           "samples": <int>,
           "mean_lab": [L, a, b]
        }

Optionally renders a team-colored preview video so the classification can be
sanity-checked visually.

Run:
    python scripts/team_classify.py --config config.yaml
    python scripts/team_classify.py --config config.yaml --preview
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import yaml

# ---------------------------------------------------------------------------
# Color helpers
# ---------------------------------------------------------------------------

def hex_to_bgr(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def bgr_to_lab(bgr: tuple[int, int, int] | np.ndarray) -> np.ndarray:
    """Convert a single BGR pixel (or Nx3 array) to LAB float."""
    arr = np.asarray(bgr, dtype=np.uint8).reshape(-1, 1, 3)
    lab = cv2.cvtColor(arr, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    return lab[0] if lab.shape[0] == 1 else lab


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class TeamPalette:
    """All the color centroids we'll classify against."""
    names: list[str]
    bgr: np.ndarray         # (K, 3) uint8
    lab: np.ndarray         # (K, 3) float32
    display_bgr: dict[str, tuple[int, int, int]]   # BGR to draw boxes with

    @classmethod
    def from_config(cls, cfg: dict) -> "TeamPalette":
        entries: list[tuple[str, tuple[int, int, int]]] = []
        for team_id, team in cfg.get("teams", {}).items():
            bgr = hex_to_bgr(team["jersey_color"])
            entries.append((team_id, bgr))
        names = [n for n, _ in entries]
        bgr = np.array([c for _, c in entries], dtype=np.uint8)
        lab = bgr_to_lab(bgr)

        display: dict[str, tuple[int, int, int]] = {}
        for team_id, team in cfg.get("teams", {}).items():
            display[team_id] = hex_to_bgr(team["jersey_color"])
        display["ref"]       = (220, 220, 220)
        display["unknown"]   = (128, 128, 128)

        return cls(names=names, bgr=bgr, lab=lab, display_bgr=display)

    def classify_by_angle(self, lab_pixel: np.ndarray,
                          chroma_min: float = 12.0) -> tuple[str, float]:
        """Classify using only the (a, b) direction — ignore L.

        Reasoning: the match is shot at a big range of brightness levels (sun
        vs shade vs cloud), and the per-player crops are small and noisy so
        L is unreliable. But the *direction* of chroma — green-yellow vs
        red-warm — is stable.

        Returns ("unknown", 0.0) for achromatic crops (chroma < chroma_min).
        """
        pa = lab_pixel[1] - 128.0
        pb = lab_pixel[2] - 128.0
        chroma = float(np.hypot(pa, pb))
        if chroma < chroma_min:
            return "unknown", 0.0

        sample_angle = np.arctan2(pb, pa)
        best_name = None
        best_dist = np.pi
        second_best = np.pi
        for name, ref in zip(self.names, self.lab):
            ra = ref[1] - 128.0
            rb = ref[2] - 128.0
            ref_angle = np.arctan2(rb, ra)
            # Shortest signed angular distance.
            d = abs(((sample_angle - ref_angle + np.pi) % (2 * np.pi)) - np.pi)
            if d < best_dist:
                second_best = best_dist
                best_dist = d
                best_name = name
            elif d < second_best:
                second_best = d
        # Confidence = how decisively the winner beat the runner-up.
        conf = float(np.clip((second_best - best_dist) / np.pi, 0.0, 1.0))
        return best_name or "unknown", conf


# ---------------------------------------------------------------------------
# Crop + color extraction
# ---------------------------------------------------------------------------

def feet_on_grass(frame: np.ndarray,
                  bbox: tuple[float, float, float, float],
                  min_grass_frac: float = 0.5) -> bool:
    """Heuristic: is this person on the field?

    Look at a strip of pixels just below the bbox (the ground at the feet).
    If that strip is mostly grass-colored in HSV, they're on the field.
    Pure sideline detections (people in chairs, on the bench, behind the
    boards) almost never satisfy this.

    `min_grass_frac` is the fraction of the foot-strip that must read as
    grass for this to return True.
    """
    x1, y1, x2, y2 = bbox
    h, w = frame.shape[:2]
    bw = x2 - x1
    bh = y2 - y1
    # Strip just below the bbox, height = 30% of bbox height, same width.
    strip_h = max(6, int(round(bh * 0.30)))
    sx1 = int(round(x1 + bw * 0.10))
    sx2 = int(round(x2 - bw * 0.10))
    sy1 = int(round(y2))
    sy2 = sy1 + strip_h
    sx1 = max(0, sx1); sx2 = min(w, sx2)
    sy1 = max(0, sy1); sy2 = min(h, sy2)
    if sx2 - sx1 < 4 or sy2 - sy1 < 4:
        # Bbox is at the bottom of the frame — give it the benefit of the
        # doubt and check a strip that overlaps the lower part of the bbox.
        sy1 = max(0, int(round(y1 + bh * 0.85)))
        sy2 = min(h, int(round(y2)))
        if sy2 - sy1 < 4:
            return False
    strip = frame[sy1:sy2, sx1:sx2]
    if strip.size == 0:
        return False
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    h_, s_, v_ = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    grass = (h_ >= 30) & (h_ <= 95) & (s_ >= 35) & (v_ >= 35)
    frac = float(grass.sum()) / float(grass.size)
    return frac >= min_grass_frac


def torso_slice(bbox: tuple[float, float, float, float],
                frame_shape: tuple[int, int]) -> tuple[int, int, int, int] | None:
    """Return (x1, y1, x2, y2) for the torso region of a person bbox.

    A soccer player bbox runs head → feet. Torso is roughly the vertical
    18 % – 55 % band, with the inner 50 % of width to avoid arms.
    Returns None if the resulting slice is too small.
    """
    x1, y1, x2, y2 = bbox
    h, w = frame_shape
    bw = x2 - x1
    bh = y2 - y1
    if bw < 8 or bh < 20:
        return None
    tx1 = int(round(x1 + bw * 0.25))
    tx2 = int(round(x1 + bw * 0.75))
    ty1 = int(round(y1 + bh * 0.18))
    ty2 = int(round(y1 + bh * 0.55))
    tx1 = max(0, tx1); tx2 = min(w, tx2)
    ty1 = max(0, ty1); ty2 = min(h, ty2)
    if tx2 - tx1 < 3 or ty2 - ty1 < 5:
        return None
    return tx1, ty1, tx2, ty2


def dominant_jersey_color(crop_bgr: np.ndarray) -> np.ndarray | None:
    """Return a LAB color representing the jersey in this torso crop.

    Strategy:
      1. Mask grass in HSV. Home jersey green and grass green have nearly
         identical hue; the only reliable discriminator is saturation
         (grass S ~ 150-170, jersey S > 185). So we tag grass as
         H in [35,90] AND S in [50,185] AND V >= 40.
      2. Also drop very dark (shadow) and very washed (line markings)
         pixels — they carry no color information.
      3. Over the remaining pixels, run a 2-cluster k-means.
         Pick the cluster with higher saturation as the jersey proxy —
         that's what distinguishes a printed jersey from the diluted
         background that leaks through.
      4. Return its LAB centroid.

    Returns None if we don't have enough usable pixels (<30).
    """
    if crop_bgr.size == 0:
        return None
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    grass_mask = (h >= 35) & (h <= 90) & (s >= 50) & (s <= 185) & (v >= 40)
    too_dark  = v < 30
    washed    = s < 25
    keep = ~(grass_mask | too_dark | washed)
    if keep.sum() < 30:
        # Fallback: allow washed pixels (GK kits can be pale)
        keep = ~(grass_mask | too_dark)
    if keep.sum() < 30:
        return None

    bgr_pixels = crop_bgr[keep].reshape(-1, 3).astype(np.float32)
    # Quick 2-cluster k-means. Small sample size so this is cheap.
    # Use cv2.kmeans for no sklearn dependency at this layer.
    K = 2 if bgr_pixels.shape[0] >= 60 else 1
    if K == 1:
        center_bgr = np.median(bgr_pixels, axis=0)
    else:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        _, labels_k, centers = cv2.kmeans(
            bgr_pixels, K, None, criteria, 3, cv2.KMEANS_PP_CENTERS
        )
        # Pick cluster with higher saturation.
        centers_u8 = centers.reshape(-1, 1, 3).astype(np.uint8)
        centers_hsv = cv2.cvtColor(centers_u8, cv2.COLOR_BGR2HSV).reshape(-1, 3)
        sizes = np.bincount(labels_k.ravel(), minlength=K)
        # Prefer saturated clusters with at least 25% of the pixels, so we
        # don't over-index on a tiny specular-highlight cluster.
        ok = sizes >= max(20, 0.25 * bgr_pixels.shape[0])
        if not ok.any():
            ok[:] = True
        scores = centers_hsv[:, 1].astype(np.int32)    # saturation
        scores = np.where(ok, scores, -1)
        idx = int(np.argmax(scores))
        center_bgr = centers[idx]

    pick = np.clip(center_bgr, 0, 255).reshape(1, 1, 3).astype(np.uint8)
    lab = cv2.cvtColor(pick, cv2.COLOR_BGR2LAB).reshape(3).astype(np.float32)
    return lab


# ---------------------------------------------------------------------------
# Sampling plan
# ---------------------------------------------------------------------------

@dataclass
class Sample:
    camera: str
    track_id: int
    frame: int
    frame_bbox: tuple[float, float, float, float]
    confidence: float


def build_sample_plan(
    detections: list[dict],
    min_samples: int,
    max_samples: int,
) -> dict[int, list[Sample]]:
    """Group detections by (camera, track_id), pick up to max_samples per
    track, return a {frame_idx: [Sample, ...]} map for sequential video walk.
    """
    by_track: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for d in detections:
        by_track[(d["camera"], d["track_id"])].append(d)

    plan: dict[int, list[Sample]] = defaultdict(list)
    for (cam, tid), dets in by_track.items():
        if len(dets) < min_samples:
            continue
        # Prefer high-confidence detections, then spread evenly across time.
        dets.sort(key=lambda d: -d.get("confidence", 0.0))
        # Take top 2x the target so we can then spread evenly.
        candidates = dets[: max(max_samples * 2, max_samples)]
        candidates.sort(key=lambda d: d["frame"])
        # Even sampling across the candidate set.
        if len(candidates) <= max_samples:
            picks = candidates
        else:
            idxs = np.linspace(0, len(candidates) - 1, max_samples).round().astype(int)
            picks = [candidates[i] for i in idxs]
        for d in picks:
            plan[d["frame"]].append(Sample(
                camera=cam,
                track_id=tid,
                frame=d["frame"],
                frame_bbox=tuple(d["frame_bbox"]),
                confidence=float(d.get("confidence", 0.0)),
            ))
    return plan


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def classify_tracks(
    detections_path: Path,
    video_path: Path | dict[str, Path],
    palette: TeamPalette,
    min_samples: int,
    max_samples: int,
    verbose: bool = True,
) -> dict[str, dict]:
    # Load detections
    detections: list[dict] = []
    with detections_path.open() as f:
        for line in f:
            detections.append(json.loads(line))
    if verbose:
        print(f"Loaded {len(detections)} detections from {detections_path}")

    plan = build_sample_plan(detections, min_samples, max_samples)
    tracks_in_plan: set[tuple[str, int]] = {
        (s.camera, s.track_id) for samples in plan.values() for s in samples
    }
    if verbose:
        print(f"Tracks qualifying for classification: {len(tracks_in_plan)}")
        print(f"Frames to visit:                      {len(plan)}")

    # Open video(s). Per-lens mode passes a dict {cam_name: path}; stacked
    # dual/single passes a single Path which we treat as "same video for
    # every camera" — the existing behavior.
    if isinstance(video_path, dict):
        video_paths = video_path
    else:
        video_paths = {"__single__": video_path}
    caps: dict[str, cv2.VideoCapture] = {}
    cap_dims: dict[str, tuple[int, int, int]] = {}
    for name, path in video_paths.items():
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open {path}")
        cap_dims[name] = (
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
        caps[name] = cap
    # Derive fallback dims + total from whichever cap we have (prefer `top`)
    any_cap = caps.get("top") or caps.get("__single__") or next(iter(caps.values()))
    fh = int(any_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fw = int(any_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    total = int(any_cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_shape = (fh, fw)

    def _read_frame(target_frame: int, camera: str) -> np.ndarray | None:
        """Jump to `target_frame` in the video responsible for `camera`
        and return the decoded BGR frame."""
        if "__single__" in caps:
            cap = caps["__single__"]
        else:
            cap = caps.get(camera)
            if cap is None:
                return None
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ok, frame = cap.read()
        return frame if ok else None

    # Per-track accumulator of (label, confidence, mean_lab)
    samples_by_track: dict[tuple[str, int], list[tuple[str, float, np.ndarray]]] = \
        defaultdict(list)
    # Per-track count of samples where feet-on-grass heuristic said yes/no.
    onfield_by_track: dict[tuple[str, int], list[int]] = defaultdict(lambda: [0, 0])

    target_frames = sorted(plan.keys())
    visited = 0
    for target in target_frames:
        if target >= total:
            continue
        visited += 1
        # Cache per-(target_frame, camera) frames so multiple detections on
        # the same (frame, camera) don't re-seek.
        frame_cache: dict[str, np.ndarray] = {}
        for s in plan[target]:
            key = (s.camera, s.track_id)
            frame = frame_cache.get(s.camera)
            if frame is None:
                frame = _read_frame(target, s.camera)
                if frame is None:
                    continue
                # For per_lens the per-camera frame IS the per-camera image,
                # so slicing uses `bbox` not `frame_bbox`. We pick whichever
                # is camera-local — `bbox` if present, else fall back to
                # frame_bbox.
                frame_cache[s.camera] = frame
            # In per-lens mode detections are camera-local via bbox. In
            # stacked dual, `frame_bbox` is full-frame and the slicing logic
            # expects that. Pick the field that matches the video we read:
            # if we read a single stacked video, use frame_bbox; per-lens
            # caps give us camera-local frames, so use bbox.
            if "__single__" in caps:
                crop_box = s.frame_bbox
                box_for_grass = s.frame_bbox
                shape_for_torso = frame_shape
            else:
                crop_box = s.bbox if hasattr(s, "bbox") and s.bbox else s.frame_bbox
                box_for_grass = crop_box
                shape_for_torso = frame.shape[:2]
            on_field = feet_on_grass(frame, box_for_grass)
            onfield_by_track[key][0 if on_field else 1] += 1
            if not on_field:
                continue
            slc = torso_slice(crop_box, shape_for_torso)
            if slc is None:
                continue
            tx1, ty1, tx2, ty2 = slc
            crop = frame[ty1:ty2, tx1:tx2]
            lab = dominant_jersey_color(crop)
            if lab is None:
                continue
            label, conf = palette.classify_by_angle(lab)
            samples_by_track[key].append((label, conf, lab))
        if verbose and visited % 100 == 0:
            print(f"  visited {visited}/{len(target_frames)} frames")
    for cap in caps.values():
        cap.release()
    if verbose:
        print(f"Done walking video ({visited} frames visited).")
        on_count  = sum(1 for v in onfield_by_track.values() if v[0] >= v[1])
        off_count = len(onfield_by_track) - on_count
        print(f"On-field tracks: {on_count}   Off-field tracks: {off_count}")

    # Per-track majority vote among on-field samples.
    labels: dict[str, dict] = {}
    label_counts: Counter = Counter()

    # Every track we considered (on- or off-field) goes into output so the
    # preview renderer can show why off-field tracks are dimmed.
    considered = set(samples_by_track.keys()) | set(onfield_by_track.keys())
    for (cam, tid) in considered:
        key = f"{cam}:{tid}"
        on_ct, off_ct = onfield_by_track[(cam, tid)]
        samples = samples_by_track.get((cam, tid), [])
        if not samples:
            # Off-field or no usable color
            labels[key] = {
                "label": "sideline" if off_ct > on_ct else "unknown",
                "confidence": 0.0,
                "samples": 0,
                "on_field_samples": on_ct,
                "off_field_samples": off_ct,
                "mean_lab": None,
            }
            label_counts[labels[key]["label"]] += 1
            continue

        counter = Counter(lbl for lbl, _, _ in samples)
        top_label, top_count = counter.most_common(1)[0]
        confidence = top_count / len(samples)
        mean_lab = np.mean(
            [lab for lbl, _, lab in samples if lbl == top_label], axis=0
        ).tolist()
        labels[key] = {
            "label": top_label,
            "confidence": round(confidence, 3),
            "samples": len(samples),
            "on_field_samples": on_ct,
            "off_field_samples": off_ct,
            "mean_lab": [round(x, 2) for x in mean_lab],
        }
        label_counts[top_label] += 1

    if verbose:
        print("\nLabel distribution:")
        for name, count in label_counts.most_common():
            print(f"  {name:10s} {count}")
    return labels


# ---------------------------------------------------------------------------
# Optional team-colored preview
# ---------------------------------------------------------------------------

def render_team_preview(
    detections_path: Path,
    video_path: Path,
    labels: dict[str, dict],
    palette: TeamPalette,
    output_path: Path,
    fps_sample: int,
    max_frames: int | None,
) -> None:
    # Index detections by frame
    by_frame: dict[int, list[dict]] = defaultdict(list)
    with detections_path.open() as f:
        for line in f:
            d = json.loads(line)
            by_frame[d["frame"]].append(d)

    cap = cv2.VideoCapture(str(video_path))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    effective_fps = fps / fps_sample
    # Try h.264 (avc1) first — QuickTime/macOS/web all play this natively and
    # file size is ~1/5 of mp4v. Falls back to mp4v if the local OpenCV build
    # lacks h.264 encoding (e.g. no OpenH264 shared lib on the system).
    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    writer = cv2.VideoWriter(str(output_path), fourcc, effective_fps, (fw, fh))
    if not writer.isOpened():
        print("[team_classify] avc1 writer failed to open, falling back to mp4v")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, effective_fps, (fw, fh))

    frames_written = 0
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % fps_sample == 0 and idx in by_frame:
            canvas = frame.copy()
            for d in by_frame[idx]:
                key = f"{d['camera']}:{d['track_id']}"
                info = labels.get(key)
                label = info["label"] if info else "unknown"
                color = palette.display_bgr.get(label, (128, 128, 128))
                x1, y1, x2, y2 = map(int, d["frame_bbox"])
                cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
                tag = f"{label[:4]} {d['camera'][0].upper()}#{d['track_id']}"
                cv2.putText(canvas, tag, (x1, max(y1 - 5, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            # Midline separator for dual layout
            if fh == fw:
                mid = fh // 2
                cv2.line(canvas, (0, mid), (fw, mid), (200, 200, 200), 1)
            writer.write(canvas)
            frames_written += 1
            if max_frames is not None and frames_written >= max_frames:
                break
        idx += 1
    cap.release()
    writer.release()
    size_mb = output_path.stat().st_size / 1e6 if output_path.exists() else 0
    print(f"Wrote team-colored preview: {output_path} ({frames_written} frames, {size_mb:.1f} MB)")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    p.add_argument("--detections", type=Path, default=None,
                   help="Override config output.detections_jsonl")
    p.add_argument("--video", type=Path, default=None,
                   help="Override config source.video (stacked / single) OR "
                        "source.video_left (per_lens)")
    p.add_argument("--video-right", type=Path, default=None, dest="video_right",
                   help="per_lens: RIGHT-lens video. Required when layout=per_lens.")
    p.add_argument("--layout", default=None,
                   choices=[None, "dual", "single", "per_lens"],
                   help="Override source.layout")
    p.add_argument("--output", type=Path, default=None,
                   help="team_labels.json path (default: data/detections/team_labels.json)")
    p.add_argument("--min-samples", type=int, default=5,
                   help="Ignore tracks with fewer than this many detections (default 5)")
    p.add_argument("--max-samples", type=int, default=8,
                   help="At most this many torso crops per track (default 8)")
    p.add_argument("--preview", action="store_true",
                   help="Render team-colored preview video")
    p.add_argument("--preview-out", type=Path, default=None)
    p.add_argument("--preview-max-frames", type=int, default=None)
    args = p.parse_args()

    with args.config.open() as f:
        cfg = yaml.safe_load(f)

    # Resolve paths relative to config file location
    root = args.config.resolve().parent
    def resolve(p_: Path) -> Path:
        p_ = Path(p_)
        return p_ if p_.is_absolute() else (root / p_)

    detections_path = args.detections or resolve(Path(cfg["output"]["detections_jsonl"]))
    source_cfg = cfg.get("source", {})
    layout = args.layout or source_cfg.get("layout", "dual")
    if layout == "per_lens":
        left_path  = args.video or resolve(Path(source_cfg.get("video_left",
                                                               source_cfg.get("video", ""))))
        right_path = args.video_right or resolve(Path(source_cfg.get("video_right", "")))
        if not right_path.exists():
            sys.exit(f"[team_classify] per_lens requires --video-right (got {right_path})")
        video_path: Path | dict[str, Path] = {"top": left_path, "bot": right_path}
    else:
        video_path = args.video or resolve(Path(source_cfg["video"]))
    output_path     = args.output     or (detections_path.parent / "team_labels.json")

    palette = TeamPalette.from_config(cfg)
    print("Palette:")
    for n, bgr in zip(palette.names, palette.bgr):
        print(f"  {n:12s} BGR={tuple(int(x) for x in bgr)}")

    labels = classify_tracks(
        detections_path=detections_path,
        video_path=video_path,
        palette=palette,
        min_samples=args.min_samples,
        max_samples=args.max_samples,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        json.dump(labels, f, indent=2)
    print(f"\nWrote {len(labels)} track labels to {output_path}")

    if args.preview:
        preview_out = args.preview_out or resolve(
            Path(cfg["output"].get("preview_video", "data/outputs/preview_annotated.mp4"))
        ).with_name("preview_team.mp4")
        fps_sample = int(cfg["detection"].get("fps_sample", 5))
        # Preview currently renders a single video (stacked/single layouts).
        # For per_lens we'd need a concat preview like detect_track.py does;
        # skip with a note for now — classification output is unaffected.
        if isinstance(video_path, dict):
            print("[team_classify] --preview is not yet wired up for per_lens; "
                  "skipping (team_labels.json was written correctly).")
        else:
            render_team_preview(
                detections_path=detections_path,
                video_path=video_path,
                labels=labels,
                palette=palette,
                output_path=preview_out,
                fps_sample=fps_sample,
                max_frames=args.preview_max_frames,
            )

    return 0


if __name__ == "__main__":
    sys.exit(main())
