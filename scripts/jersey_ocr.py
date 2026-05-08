#!/usr/bin/env python3
"""
jersey_ocr.py — Stage 3.

Reads detections.jsonl + team_labels.json + the source video, filters to
tracks of the target team (default: home), samples frames where the bbox is
tall enough for a jersey number to be legible, OCRs the back-of-jersey
region, and writes a per-track jersey number prediction.

Two recognition backends are supported via --backend:

  parseq (default)
      PARSeq (Permuted Autoregressive Sequence models, ECCV 2022) is the
      scene-text-recognition core of Koshkina et al.'s sports jersey
      pipeline. Unlike EasyOCR (which is CRNN-based and struggles with
      short, stylized numbers) PARSeq is a transformer trained on a broad
      STR corpus and handles jersey-style type much better. Runs natively
      on MPS. Apache 2.0 license. Direct-feed: we hand PARSeq the whole
      back-of-jersey crop and trust it to read the number as one line.

  easyocr
      Retained for A/B comparison. EasyOCR is CRNN + a CRAFT-based text
      detector. It frequently reads two-digit numbers as two single-digit
      detections and has noticeably weaker generalization to short
      stylized text. We include a spatial-merging step + component-digit
      vote boost to partially compensate.

Why the other choices:
- Home-only by default. The target player (#15) is on the home team.
  Pass --teams all to run both.
- Tall-bbox bias. A bbox of 100+ pixels tall makes the number ~20px tall
  after cropping, which rises to ~80px after 4x upscale. Sub-60px bboxes
  are skipped.
- 4x INTER_CUBIC upscale + CLAHE on the L channel. Not AI upscaling — just
  interpolation + contrast, no hallucinated pixels.
- Per-track majority vote with a minimum vote floor. A single OCR read
  can hallucinate. Requiring several agreeing reads is how we trust a
  final number.

Run:
    python scripts/jersey_ocr.py --config config.yaml
    python scripts/jersey_ocr.py --config config.yaml --backend easyocr
    python scripts/jersey_ocr.py --config config.yaml --teams all
    python scripts/jersey_ocr.py --config config.yaml --dump-crops-dir /tmp/crops
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

# ---------------------------------------------------------------------------
# OCR backends
# ---------------------------------------------------------------------------

class OCRBackend:
    """Contract: given a preprocessed BGR crop of the back-of-jersey region,
    return a list of (digit_string, confidence) tuples. Each backend decides
    internally whether multi-digit numbers come back as one read or need
    post-hoc spatial merging.
    """
    def read_number(self, crop_bgr: np.ndarray) -> list[tuple[str, float]]:
        raise NotImplementedError


class EasyOCRBackend(OCRBackend):
    """Wraps EasyOCR with a digit allowlist + confidence floor. Lazy-loads
    the model so the script can be imported / dry-run without weights.
    """
    def __init__(self, min_confidence: float = 0.30, use_gpu: bool = True):
        self._reader = None
        self._min_confidence = min_confidence
        self._use_gpu = use_gpu

    def _get_reader(self):
        if self._reader is None:
            import easyocr
            print("Loading EasyOCR reader (first run downloads the model ~100MB)...")
            self._reader = easyocr.Reader(["en"], gpu=self._use_gpu, verbose=False)
        return self._reader

    def read_number(self, crop_bgr: np.ndarray) -> list[tuple[str, float]]:
        """Return list of (digit_string, confidence) detected in a crop.

        EasyOCR frequently returns a two-digit jersey number as TWO separate
        single-digit detections with adjacent bboxes. We read all boxes and
        then merge horizontally-adjacent digits, because losing "11" to two
        separate "1"s defeats the whole per-track vote.
        """
        if crop_bgr.size == 0:
            return []
        reader = self._get_reader()
        try:
            results = reader.readtext(
                crop_bgr,
                allowlist="0123456789",
                paragraph=False,
                detail=1,
            )
        except Exception as e:  # noqa: BLE001
            print(f"  OCR error: {e}", file=sys.stderr)
            return []

        # Keep every digit-string detection (1-2 chars, above conf floor)
        # along with its bbox center so we can merge.
        raw: list[tuple[str, float, float, float, float]] = []  # (text, conf, cx, cy, h)
        for poly, text, conf in results:
            text = text.strip()
            if not text.isdigit() or len(text) > 2:
                continue
            if conf < self._min_confidence:
                continue
            # poly is a 4-point polygon — compute center + height
            xs = [pt[0] for pt in poly]
            ys = [pt[1] for pt in poly]
            cx = sum(xs) / 4
            cy = sum(ys) / 4
            h = max(ys) - min(ys)
            raw.append((text, float(conf), cx, cy, h))

        if not raw:
            return []
        if len(raw) == 1:
            return [(raw[0][0], raw[0][1])]

        # Merge single-digit detections that sit on the same baseline and
        # are horizontally adjacent — they're probably parts of one number.
        # Sort left-to-right.
        raw.sort(key=lambda r: r[2])

        merged: list[tuple[str, float]] = []
        used = [False] * len(raw)
        for i in range(len(raw)):
            if used[i]:
                continue
            ti, ci, cxi, cyi, hi = raw[i]
            # Only single digits can be left sides of a merge candidate.
            if len(ti) == 1:
                best_j = -1
                for j in range(i + 1, len(raw)):
                    if used[j]:
                        continue
                    tj, cj, cxj, cyj, hj = raw[j]
                    if len(tj) != 1:
                        continue
                    # Same baseline? centers within ~half a digit-height
                    if abs(cyi - cyj) > 0.6 * max(hi, hj):
                        continue
                    # Horizontally adjacent? gap at most ~1.5 digit widths
                    gap = cxj - cxi
                    if gap <= 0 or gap > 2.0 * max(hi, hj):
                        continue
                    best_j = j
                    break
                if best_j >= 0:
                    tj, cj, cxj, cyj, hj = raw[best_j]
                    merged_text = ti + tj
                    merged_conf = (ci + cj) / 2
                    merged.append((merged_text, merged_conf))
                    used[i] = True
                    used[best_j] = True
                    continue
            merged.append((ti, ci))
            used[i] = True
        return merged


class ParseqBackend(OCRBackend):
    """Wraps PARSeq (Permuted Autoregressive Sequence models, ECCV 2022) via
    torch.hub.

    IMPORTANT: PARSeq always decodes SOMETHING. Handed a blank / side-on /
    no-number crop it will hallucinate a short string (typically "1", "7",
    or similar high-frequency digits) with very high confidence. Confidence
    alone does not separate hallucinations from real reads.

    To solve this we run a text-DETECTION gate first (EasyOCR's CRAFT) and
    only feed PARSeq crops / regions where CRAFT actually found text. This
    is the classic STR pipeline — detection + recognition — and is the
    strategy Koshkina et al. use in their SoccerNet-winning jersey
    pipeline (with a custom legibility CNN in place of CRAFT).

    Per crop:
      1. Run CRAFT -> list of text-region polygons (empty if no text).
      2. If empty, return [].
      3. For each region, tight-crop with a small pad, run PARSeq.
      4. Collect (digits, mean_char_confidence) per region.

    Stats (crops_seen / crops_text_detected / crops_with_digit_read) are
    tracked on the instance for a final funnel print.

    Loads lazily; picks MPS if available on macOS, otherwise CPU. First run
    downloads ~91MB of weights via torch.hub to ~/.cache/torch/hub/.
    """
    def __init__(self, min_confidence: float = 0.50, device: str | None = None,
                 use_detection_gate: bool = True):
        self._min_confidence = min_confidence
        self._model = None
        self._transform = None
        self._device_str = device  # None means auto-pick
        self._use_gate = use_detection_gate
        self._detector = None
        # funnel counters
        self.n_seen = 0
        self.n_text_detected = 0
        self.n_digit_read = 0

    def _pick_device(self):
        import torch
        if self._device_str:
            return torch.device(self._device_str)
        # PARSeq is a small transformer; MPS gives a solid speedup for batched
        # inference but CPU is fine for our volumes. Prefer MPS when present.
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    def _load(self):
        if self._model is None:
            import torch
            from torchvision import transforms as T
            device = self._pick_device()
            print(f"Loading PARSeq (first run downloads the model ~91MB) on {device}...")
            # torch.hub caches both code + weights under ~/.cache/torch/hub/.
            # trust_repo=True to silence the interactive prompt on first load.
            model = torch.hub.load(
                "baudm/parseq", "parseq",
                pretrained=True, trust_repo=True, verbose=False,
            ).eval().to(device)
            # PARSeq's standard STR transform: resize (bicubic) to the
            # model's expected size, then normalize to [-1, 1]. We replicate
            # the transform inline rather than importing strhub.data.module
            # to avoid pulling the full strhub package and its deps.
            img_size = tuple(model.hparams.img_size)  # e.g. (32, 128)
            transform = T.Compose([
                T.Resize(img_size, T.InterpolationMode.BICUBIC),
                T.ToTensor(),
                T.Normalize(0.5, 0.5),
            ])
            self._model = model
            self._transform = transform
            self._device = device
        return self._model, self._transform

    def _get_detector(self):
        """Lazy-load EasyOCR just for its CRAFT text-DETECTION stage. We
        never call .readtext() here — CRNN recognition is PARSeq's job."""
        if self._detector is None:
            import easyocr
            print("Loading CRAFT text detector (via EasyOCR) for legibility gating...")
            # gpu=False because our volume is low and MPS path in EasyOCR is
            # CPU-only anyway. Loading detector-only isn't exposed via the
            # public API, so we get the full Reader — but we only ever call
            # .detect() on it.
            self._detector = easyocr.Reader(["en"], gpu=False, verbose=False)
        return self._detector

    def _recognize(self, crop_bgr: np.ndarray) -> tuple[str, float] | None:
        """Run PARSeq on a single tight crop. Returns (digits, confidence)
        or None if the decode isn't a 1-2 digit string above threshold."""
        if crop_bgr.size == 0:
            return None
        import torch
        from PIL import Image
        model, transform = self._load()
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        t = transform(pil).unsqueeze(0).to(self._device)
        try:
            with torch.no_grad():
                logits = model(t)
                probs = logits.softmax(-1)
                labels, confidences = model.tokenizer.decode(probs)
        except Exception as e:  # noqa: BLE001
            print(f"  PARSeq error: {e}", file=sys.stderr)
            return None
        text = labels[0] if labels else ""
        conf_tensor = confidences[0]
        try:
            conf = float(conf_tensor.mean().item())
        except Exception:  # noqa: BLE001
            try:
                conf = float(sum(conf_tensor) / max(len(conf_tensor), 1))
            except Exception:  # noqa: BLE001
                conf = 0.0
        digits = "".join(c for c in text if c.isdigit())
        if not digits or len(digits) > 2:
            return None
        if conf < self._min_confidence:
            return None
        return (digits, conf)

    def read_number(self, crop_bgr: np.ndarray) -> list[tuple[str, float]]:
        if crop_bgr.size == 0:
            return []
        self.n_seen += 1

        if not self._use_gate:
            # Direct-feed PARSeq (legacy mode). Left here for comparison
            # against the gated path; prone to hallucination.
            r = self._recognize(crop_bgr)
            if r:
                self.n_digit_read += 1
                return [r]
            return []

        # --- Gated path: CRAFT detection first, then PARSeq per region ---
        detector = self._get_detector()
        try:
            # EasyOCR.detect returns (horizontal_boxes, free_polygons).
            # horizontal_boxes[0] is a list of [x1, x2, y1, y2] ints for the
            # first image in the batch. We pass a single image.
            #
            # CRAFT defaults (text_threshold=0.7, low_text=0.4, min_size=20)
            # are tuned for scene text / documents. Jersey numbers at this
            # resolution are stylized and don't clear those thresholds
            # reliably. Empirically loosening both halves the hallucination
            # rate vs ungated while recovering most real jersey text.
            h_boxes, _ = detector.detect(
                crop_bgr,
                text_threshold=0.5,
                low_text=0.3,
                min_size=10,
            )
        except Exception as e:  # noqa: BLE001
            print(f"  CRAFT error: {e}", file=sys.stderr)
            return []
        boxes: list[tuple[int, int, int, int]] = []
        if h_boxes and len(h_boxes) and len(h_boxes[0]):
            for b in h_boxes[0]:
                # Defensive against list or numpy shapes
                x1, x2, y1, y2 = int(b[0]), int(b[1]), int(b[2]), int(b[3])
                if x2 > x1 and y2 > y1:
                    boxes.append((x1, y1, x2, y2))
        if not boxes:
            return []  # no text -> don't let PARSeq hallucinate
        self.n_text_detected += 1

        H, W = crop_bgr.shape[:2]
        reads: list[tuple[str, float]] = []
        for (x1, y1, x2, y2) in boxes:
            # Small pad around each detected box so we don't chop off
            # ascenders / descenders. ~10% of the box height each side.
            bh = y2 - y1
            pad_y = max(2, int(round(bh * 0.10)))
            pad_x = max(2, int(round(bh * 0.10)))
            cx1 = max(0, x1 - pad_x); cx2 = min(W, x2 + pad_x)
            cy1 = max(0, y1 - pad_y); cy2 = min(H, y2 + pad_y)
            tight = crop_bgr[cy1:cy2, cx1:cx2]
            r = self._recognize(tight)
            if r:
                reads.append(r)
        if reads:
            self.n_digit_read += 1
        return reads


# ---------------------------------------------------------------------------
# Crop geometry
# ---------------------------------------------------------------------------

def back_of_jersey_crop(frame: np.ndarray,
                        frame_bbox: tuple[float, float, float, float],
                        upscale: int = 4,
                        apply_clahe: bool = True) -> np.ndarray | None:
    """Return an upscaled + contrast-enhanced crop of the back-of-jersey region.

    Soccer jersey numbers sit in the upper-middle back. Empirically the
    region (x: 20-80%, y: 15-50% of the person bbox) captures the number
    when the player is facing away. Sideways poses return a crop that
    simply contains no number — the OCR will return nothing, which is fine.

    We apply CLAHE on the L channel after upscaling. Jersey numbers are
    white-on-color or dark-on-color printing; CLAHE pulls the printing
    away from the jersey base color in dim or cloudy footage without
    inventing pixels (no generative AI).
    """
    x1, y1, x2, y2 = frame_bbox
    h, w = frame.shape[:2]
    bw = x2 - x1
    bh = y2 - y1
    if bw < 20 or bh < 60:
        return None
    jx1 = int(round(x1 + bw * 0.20))
    jx2 = int(round(x1 + bw * 0.80))
    jy1 = int(round(y1 + bh * 0.15))
    jy2 = int(round(y1 + bh * 0.50))
    jx1 = max(0, jx1); jx2 = min(w, jx2)
    jy1 = max(0, jy1); jy2 = min(h, jy2)
    if jx2 - jx1 < 10 or jy2 - jy1 < 14:
        return None
    crop = frame[jy1:jy2, jx1:jx2]
    if upscale > 1:
        crop = cv2.resize(crop, None, fx=upscale, fy=upscale,
                          interpolation=cv2.INTER_CUBIC)
    if apply_clahe:
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        l = clahe.apply(l)
        crop = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    return crop


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

@dataclass
class Sample:
    camera: str
    track_id: int
    frame: int
    frame_bbox: tuple[float, float, float, float]
    confidence: float
    bbox_h: float


def build_plan(detections: list[dict],
               allowed_tracks: set[str],
               min_samples: int,
               max_samples: int,
               min_bbox_h: int) -> dict[int, list[Sample]]:
    """Build {frame_idx -> [Sample, ...]}.

    Per track: drop detections shorter than min_bbox_h (no hope of OCR),
    keep tracks with at least min_samples tall detections, rank those by
    bbox height, take top 2x, then spread evenly across time.
    """
    by_track: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for d in detections:
        key = f"{d['camera']}:{d['track_id']}"
        if key not in allowed_tracks:
            continue
        bh = d["frame_bbox"][3] - d["frame_bbox"][1]
        if bh < min_bbox_h:
            continue
        by_track[(d["camera"], d["track_id"])].append(d)

    plan: dict[int, list[Sample]] = defaultdict(list)
    for (cam, tid), dets in by_track.items():
        if len(dets) < min_samples:
            continue
        dets.sort(key=lambda d: -(d["frame_bbox"][3] - d["frame_bbox"][1]))
        pool = dets[: max(max_samples * 2, max_samples)]
        pool.sort(key=lambda d: d["frame"])
        if len(pool) <= max_samples:
            picks = pool
        else:
            idxs = np.linspace(0, len(pool) - 1, max_samples).round().astype(int)
            picks = [pool[i] for i in idxs]
        for d in picks:
            plan[d["frame"]].append(Sample(
                camera=cam,
                track_id=tid,
                frame=d["frame"],
                frame_bbox=tuple(d["frame_bbox"]),
                confidence=float(d.get("confidence", 0.0)),
                bbox_h=float(d["frame_bbox"][3] - d["frame_bbox"][1]),
            ))
    return plan


# ---------------------------------------------------------------------------
# Voting
# ---------------------------------------------------------------------------

@dataclass
class TrackReads:
    reads: list[tuple[str, float]]
    sample_count: int                     # frames we tried (incl. no-read ones)


def vote_number(track: TrackReads, min_votes: int,
                single_digit_min_votes: int = 3) -> dict:
    """Vote across OCR reads for one track.

    Scoring model (post-PARSeq-gated pipeline):
      score[N] = sum of confidences for reads that directly decoded to N.

    We deliberately do NOT synthesize 2-digit candidates from pairs of
    single-digit reads anymore. That behavior was useful for EasyOCR,
    which fragmented "17" into separate "1" and "7" reads across frames;
    but with PARSeq + CRAFT-gated recognition each decode is the full
    number, so building "15" out of stray "1"s and "5"s only amplifies
    hallucinations.

    Identification rules:
      - If any 2-digit candidate has >= min_votes direct reads, pick the
        highest-scored one.
      - Otherwise if a 1-digit candidate has >= single_digit_min_votes
        direct reads, pick it (single-digit jerseys are real — #1..#9 —
        but single-digit reads are easier to hallucinate, so we require
        stronger majority).
      - Otherwise: number=None (not enough support).
    """
    if not track.reads:
        return {"number": None, "confidence": 0.0, "n_reads": 0,
                "sample_count": track.sample_count}

    weighted: Counter = Counter()         # confidence-weighted score per number
    raw: Counter = Counter()              # direct read counts per number
    for num, conf in track.reads:
        weighted[num] += conf
        raw[num] += 1

    multi = {n: weighted[n] for n in weighted if len(n) == 2 and raw[n] >= min_votes}
    single = {n: weighted[n] for n in weighted
              if len(n) == 1 and raw[n] >= single_digit_min_votes}

    pool = multi if multi else single
    if not pool:
        return {"number": None, "confidence": 0.0, "n_reads": 0,
                "sample_count": track.sample_count,
                "all_reads": dict(raw)}

    top_num = max(pool, key=lambda n: pool[n])
    top_score = pool[top_num]
    # Confidence = share of this candidate's score among all viable
    # candidates of the same tier (multi vs single).
    total_score = sum(pool.values())
    return {
        "number": int(top_num),
        "confidence": round(top_score / total_score, 3) if total_score else 0.0,
        "n_reads": raw[top_num],
        "sample_count": track.sample_count,
        "all_reads": dict(raw),
    }


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run(
    detections_path: Path,
    labels_path: Path,
    video_path: Path | dict[str, Path],
    output_path: Path,
    target_team: str,
    min_samples: int,
    max_samples: int,
    min_bbox_h: int,
    min_ocr_confidence: float,
    min_votes: int,
    dump_crops_dir: Path | None,
    use_gpu: bool,
    backend: str,
) -> None:
    with labels_path.open() as f:
        team_labels = json.load(f)
    if target_team == "all":
        allowed = {k for k, v in team_labels.items() if v.get("label") in ("home", "away")}
    else:
        allowed = {k for k, v in team_labels.items() if v.get("label") == target_team}
    print(f"Team filter: {target_team!r} -> {len(allowed)} eligible tracks")

    detections = [json.loads(line) for line in detections_path.open()]
    print(f"Loaded {len(detections)} detections")

    plan = build_plan(detections, allowed, min_samples, max_samples, min_bbox_h)
    tracks_in_plan = {(s.camera, s.track_id)
                      for samples in plan.values() for s in samples}
    print(f"Tracks to OCR: {len(tracks_in_plan)}    Frames to visit: {len(plan)}")
    if dump_crops_dir:
        dump_crops_dir.mkdir(parents=True, exist_ok=True)

    # Per-lens mode: accept {cam_name: path}; legacy single-video: a Path.
    if isinstance(video_path, dict):
        caps: dict[str, cv2.VideoCapture] = {}
        for name, p in video_path.items():
            cap = cv2.VideoCapture(str(p))
            if not cap.isOpened():
                raise RuntimeError(f"Could not open {p}")
            caps[name] = cap
        any_cap = next(iter(caps.values()))
        total_frames = int(any_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        single_cap_mode = False
    else:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open {video_path}")
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        caps = {"__single__": cap}
        single_cap_mode = True

    ocr: OCRBackend
    if backend == "easyocr":
        ocr = EasyOCRBackend(min_confidence=min_ocr_confidence, use_gpu=use_gpu)
    elif backend == "parseq":
        # PARSeq is much more confident on true reads than EasyOCR; raise
        # the floor. Also gate on CRAFT text detection to kill hallucinations.
        ocr = ParseqBackend(min_confidence=min_ocr_confidence,
                            use_detection_gate=True)
    else:
        raise ValueError(f"unknown backend: {backend!r}")
    print(f"OCR backend: {backend}")
    reads_by_track: dict[tuple[str, int], TrackReads] = defaultdict(
        lambda: TrackReads(reads=[], sample_count=0)
    )

    target_frames = sorted(plan.keys())
    visited = 0
    for target in target_frames:
        if target >= total_frames:
            continue
        visited += 1
        frame_cache: dict[str, np.ndarray] = {}
        for s in plan[target]:
            if single_cap_mode:
                frame = frame_cache.get("__single__")
                if frame is None:
                    cap = caps["__single__"]
                    cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                    ok, frame = cap.read()
                    if not ok:
                        continue
                    frame_cache["__single__"] = frame
                crop_box = s.frame_bbox
            else:
                frame = frame_cache.get(s.camera)
                if frame is None:
                    pcap = caps.get(s.camera)
                    if pcap is None:
                        continue
                    pcap.set(cv2.CAP_PROP_POS_FRAMES, target)
                    ok, frame = pcap.read()
                    if not ok:
                        continue
                    frame_cache[s.camera] = frame
                # In per_lens mode, bbox == camera-local. Fall back to
                # frame_bbox if a future schema variant has only that field.
                crop_box = getattr(s, "bbox", None) or s.frame_bbox
            crop = back_of_jersey_crop(frame, crop_box)
            if crop is None:
                continue
            reads = ocr.read_number(crop)
            tk = reads_by_track[(s.camera, s.track_id)]
            tk.sample_count += 1
            tk.reads.extend(reads)
            if dump_crops_dir:
                tag = "_".join(f"{n}-{c:.2f}" for n, c in reads) or "none"
                fn = f"{s.camera}_{s.track_id}_f{s.frame}_h{int(s.bbox_h)}_{tag}.png"
                cv2.imwrite(str(dump_crops_dir / fn), crop)
        if visited % 50 == 0:
            print(f"  visited {visited}/{len(target_frames)} frames")
    for _cap in caps.values():
        _cap.release()
    print(f"Done OCRing ({visited} frames).")

    # Funnel (parseq backend only, other backends don't track these counters)
    if isinstance(ocr, ParseqBackend):
        seen = ocr.n_seen
        detected = ocr.n_text_detected
        with_read = ocr.n_digit_read
        pct_detect = 100.0 * detected / seen if seen else 0.0
        pct_read   = 100.0 * with_read / seen if seen else 0.0
        print(f"\nPARSeq funnel:")
        print(f"  crops seen            : {seen}")
        print(f"  text detected (CRAFT) : {detected}  ({pct_detect:.1f}%)")
        print(f"  digit read (PARSeq)   : {with_read}  ({pct_read:.1f}%)")

    out: dict[str, dict] = {}
    summary_counts: Counter = Counter()
    for (cam, tid), tk in reads_by_track.items():
        result = vote_number(tk, min_votes=min_votes)
        key = f"{cam}:{tid}"
        out[key] = result
        if result["number"] is not None:
            summary_counts[result["number"]] += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {len(out)} track OCR results to {output_path}")

    print("\nNumbers detected (by track count):")
    for num, count in sorted(summary_counts.items(), key=lambda kv: -kv[1])[:20]:
        print(f"  #{num:<3}  {count} track(s)")
    no_read = sum(1 for r in out.values() if r["number"] is None)
    print(f"  ---")
    print(f"  no number confidently read:  {no_read}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    p.add_argument("--detections", type=Path, default=None)
    p.add_argument("--labels", type=Path, default=None)
    p.add_argument("--video", type=Path, default=None,
                   help="stacked/single: source video. per_lens: LEFT video.")
    p.add_argument("--video-right", type=Path, default=None, dest="video_right",
                   help="per_lens: RIGHT-lens video.")
    p.add_argument("--layout", default=None,
                   choices=[None, "dual", "single", "per_lens"],
                   help="override source.layout")
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--teams", default=None,
                   help="'home', 'away', or 'all'. Default: target_player.team from config.")
    p.add_argument("--min-samples", type=int, default=4)
    p.add_argument("--max-samples", type=int, default=24,
                   help="Most samples are side-on/no-number; oversampling helps.")
    p.add_argument("--min-bbox-h", type=int, default=60,
                   help="Skip tracks whose tallest bbox is shorter than this.")
    p.add_argument("--min-ocr-confidence", type=float, default=0.50,
                   help="Per-read confidence floor. PARSeq legitimate reads "
                        "usually clear 0.7; 0.5 keeps marginal reads without "
                        "letting hallucinations through. Use 0.20 with "
                        "--backend easyocr.")
    p.add_argument("--min-votes", type=int, default=2)
    p.add_argument("--dump-crops-dir", type=Path, default=None)
    p.add_argument("--backend", choices=["parseq", "easyocr"], default="parseq",
                   help="OCR recognition backend. parseq is recommended for "
                        "short stylized text like jersey numbers; easyocr is "
                        "kept for A/B comparison.")
    p.add_argument("--no-gpu", action="store_true",
                   help="Disable GPU for OCR (use if you see MPS issues). "
                        "Only affects the easyocr backend; parseq auto-picks "
                        "MPS/CUDA/CPU based on availability.")
    args = p.parse_args()

    with args.config.open() as f:
        cfg = yaml.safe_load(f)
    root = args.config.resolve().parent

    def resolve(p_):
        p_ = Path(p_)
        return p_ if p_.is_absolute() else root / p_

    detections_path = args.detections or resolve(cfg["output"]["detections_jsonl"])
    labels_path     = args.labels     or resolve(
        str(Path(cfg["output"]["detections_jsonl"]).parent / "team_labels.json"))
    source_cfg = cfg.get("source", {})
    layout = args.layout or source_cfg.get("layout", "dual")
    if layout == "per_lens":
        left_path  = args.video or resolve(source_cfg.get("video_left",
                                                          source_cfg.get("video", "")))
        right_path = args.video_right or resolve(source_cfg.get("video_right", ""))
        if not Path(right_path).exists():
            sys.exit(f"[jersey_ocr] per_lens requires --video-right (got {right_path})")
        video_path: Path | dict[str, Path] = {"top": Path(left_path), "bot": Path(right_path)}
    else:
        video_path = args.video or resolve(source_cfg["video"])
    output_path     = args.output     or resolve(
        str(Path(cfg["output"]["detections_jsonl"]).parent / "jersey_numbers.json"))

    target_team = args.teams or cfg.get("target_player", {}).get("team", "home")

    run(
        detections_path=detections_path,
        labels_path=labels_path,
        video_path=video_path,
        output_path=output_path,
        target_team=target_team,
        min_samples=args.min_samples,
        max_samples=args.max_samples,
        min_bbox_h=args.min_bbox_h,
        min_ocr_confidence=args.min_ocr_confidence,
        min_votes=args.min_votes,
        dump_crops_dir=args.dump_crops_dir,
        use_gpu=not args.no_gpu,
        backend=args.backend,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
