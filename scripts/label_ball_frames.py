#!/usr/bin/env python3
"""
label_ball_frames.py — interactive ball-labeling tool for YOLO fine-tuning.

Walks through evenly-spaced frames from one of the per-lens videos and lets
you click where the ball is. Writes YOLO-format labels (+ the frame JPGs)
to a dataset folder that `train_ball_yolo.py` can consume directly.

Efficiency features
-------------------
* Prefills suggestions from an existing ball.jsonl (motion detector or
  prior YOLO run). Confirm with space; correct with a click.
* Uses cv2's native GUI with clear overlay — no browser round-trip.
* ~300 labels should take 25-45 minutes once you're warmed up.

Keys
----
  Left-click       place/move ball center (20×20 px default)
  space            save label + next frame
  n                "no ball visible" → empty label
  u                undo click (before saving)
  [ / ]            shrink/grow the label box
  g                toggle suggestion display
  ←                go back one frame (rewrites prior label)
  q                quit + save progress
  ?                show these keys

Output structure (YOLO native):
    <output>/images/train/*.jpg
    <output>/images/val/*.jpg
    <output>/labels/train/*.txt
    <output>/labels/val/*.txt
    <output>/data.yaml
    <output>/progress.json

`progress.json` is how we resume: re-run with the same --output to pick
up where you left off.

Usage
-----
    python scripts/label_ball_frames.py \\
        --video data/clips/full_match_left_und.mp4 \\
        --camera top \\
        --existing-jsonl data/detections/ball.jsonl \\
        --n-frames 300 \\
        --output data/ball_dataset

Label a second lens with the same --output to add rows:
    python scripts/label_ball_frames.py \\
        --video data/clips/full_match_right_und.mp4 --camera bot \\
        --existing-jsonl data/detections/ball.jsonl \\
        --n-frames 300 --output data/ball_dataset --append
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Dataset layout + YOLO formatting
# ---------------------------------------------------------------------------

def ensure_dirs(out_root: Path) -> None:
    for split in ("train", "val"):
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)


def yolo_label_line(cx_px: float, cy_px: float, w_px: float, h_px: float,
                    frame_w: int, frame_h: int) -> str:
    """YOLO: class_id cx_n cy_n w_n h_n, all normalized 0-1."""
    return (f"0 "
            f"{cx_px / frame_w:.6f} "
            f"{cy_px / frame_h:.6f} "
            f"{w_px / frame_w:.6f} "
            f"{h_px / frame_h:.6f}")


def assign_split(frame_idx: int, val_frac: float = 0.2) -> str:
    """Deterministic train/val assignment from frame_idx hash. Same input
    frame always lands in same split so resuming is stable."""
    h = int(hashlib.sha1(str(frame_idx).encode()).hexdigest(), 16)
    return "val" if (h % 1000) / 1000.0 < val_frac else "train"


def write_data_yaml(out_root: Path) -> None:
    (out_root / "data.yaml").write_text(
        f"path: {out_root.resolve()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"nc: 1\n"
        f"names: [ball]\n"
    )


# ---------------------------------------------------------------------------
# Frame selection + suggestion load
# ---------------------------------------------------------------------------

def pick_frames(video: Path, n_frames: int,
                start_sec: float, end_sec: float | None) -> list[int]:
    """Evenly spaced frame indices across the [start, end] window."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    first = int(start_sec * fps)
    last = int((end_sec or total / fps) * fps)
    last = min(last, total - 1)
    if last <= first:
        raise ValueError(f"bad time range: {start_sec}..{end_sec}")
    return list(np.linspace(first, last, n_frames).round().astype(int))


def load_suggestions(jsonl: Path, camera: str) -> dict[int, list[tuple[float, float, float, float]]]:
    """Map frame_idx → [(cx, cy, w, h)]. Sorted by confidence desc.

    Only loads candidates whose `camera` matches the video we're labeling.
    """
    out: dict[int, list[tuple[float, float, float, float, float]]] = defaultdict(list)
    if not jsonl.exists():
        return {}
    for line in jsonl.open():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if r.get("camera") != camera:
            continue
        bb = r["bbox"]
        cx = (bb[0] + bb[2]) / 2.0
        cy = (bb[1] + bb[3]) / 2.0
        w  = max(8.0, bb[2] - bb[0])
        h  = max(8.0, bb[3] - bb[1])
        out[int(r["frame"])].append((cx, cy, w, h, r.get("confidence", 0.0)))
    # Sort each frame's candidates by confidence desc
    return {k: [(cx, cy, w, h) for cx, cy, w, h, _
                in sorted(v, key=lambda t: -t[4])]
            for k, v in out.items()}


# ---------------------------------------------------------------------------
# Resume progress
# ---------------------------------------------------------------------------

def load_progress(out_root: Path) -> dict:
    pp = out_root / "progress.json"
    if pp.exists():
        try:
            return json.loads(pp.read_text())
        except Exception:
            return {}
    return {}


def save_progress(out_root: Path, done: set[int], labeled: int, skipped: int) -> None:
    (out_root / "progress.json").write_text(json.dumps({
        "done_frames": sorted(done),
        "labeled": labeled,
        "skipped": skipped,
    }, indent=2))


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

WINDOW = "label_ball"


class LabelUI:
    def __init__(self, display_max_side: int = 1600) -> None:
        self.display_max_side = display_max_side
        self.show_suggestions = True

        self.current_click: tuple[float, float] | None = None  # native coords
        self.current_box_side_px = 20.0  # native
        # Set up cv2 window; mouse callback fires on display-resolution coords.
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(WINDOW, self._on_mouse)
        self._last_display_size: tuple[int, int] = (1, 1)
        self._last_native_size: tuple[int, int] = (1, 1)

    def _on_mouse(self, event: int, x: int, y: int, flags: int, param) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        dw, dh = self._last_display_size
        nw, nh = self._last_native_size
        sx = nw / max(dw, 1)
        sy = nh / max(dh, 1)
        self.current_click = (x * sx, y * sy)

    def _fit_display(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        h, w = frame.shape[:2]
        longest = max(h, w)
        if longest <= self.display_max_side:
            return frame, 1.0
        scale = self.display_max_side / longest
        dw = int(w * scale)
        dh = int(h * scale)
        return cv2.resize(frame, (dw, dh)), scale

    def label_frame(self, frame: np.ndarray,
                    suggestions: list[tuple[float, float, float, float]],
                    status: str,
                    ) -> tuple[str, tuple[float, float, float, float] | None]:
        """Interactively label one frame. Returns (verdict, label_xywh_native).

        verdict ∈ {"save", "no_ball", "back", "skip", "quit"}
        label_xywh_native is (cx, cy, w, h) in native pixel coords, or None
        when verdict != "save".
        """
        nh, nw = frame.shape[:2]
        self._last_native_size = (nw, nh)

        # Seed current_click from the top suggestion if present, so space
        # alone accepts it. A click overrides.
        self.current_click = None
        if suggestions and self.show_suggestions:
            top = suggestions[0]
            self.current_click = (top[0], top[1])
            self.current_box_side_px = max(10.0, min(40.0, max(top[2], top[3])))

        while True:
            display, scale = self._fit_display(frame)
            dh, dw = display.shape[:2]
            self._last_display_size = (dw, dh)
            canvas = display.copy()

            # Draw suggestions (gray) — helpful visual noise the user
            # confirms or ignores.
            if self.show_suggestions:
                for (cx, cy, w, h) in suggestions[:5]:
                    sx1 = int((cx - w/2) * scale); sy1 = int((cy - h/2) * scale)
                    sx2 = int((cx + w/2) * scale); sy2 = int((cy + h/2) * scale)
                    cv2.rectangle(canvas, (sx1, sy1), (sx2, sy2), (160, 160, 160), 1)

            # Draw current label (yellow)
            if self.current_click is not None:
                ccx, ccy = self.current_click
                half = self.current_box_side_px / 2.0
                lx1 = int((ccx - half) * scale); ly1 = int((ccy - half) * scale)
                lx2 = int((ccx + half) * scale); ly2 = int((ccy + half) * scale)
                cv2.rectangle(canvas, (lx1, ly1), (lx2, ly2), (0, 255, 255), 2)
                cv2.circle(canvas, (int(ccx * scale), int(ccy * scale)),
                           3, (0, 255, 255), -1)

            # HUD
            overlay = canvas.copy()
            cv2.rectangle(overlay, (0, 0), (dw, 34), (0, 0, 0), -1)
            canvas = cv2.addWeighted(overlay, 0.6, canvas, 0.4, 0)
            cv2.putText(canvas, status, (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(canvas,
                        f"box={int(self.current_box_side_px)}px  "
                        f"sugg={'ON' if self.show_suggestions else 'OFF'}",
                        (dw - 200, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            cv2.imshow(WINDOW, canvas)
            key = cv2.waitKey(30) & 0xFF
            if key == 255:
                continue
            if key in (ord(' '),):
                if self.current_click is None:
                    continue  # no label set; don't advance blindly
                cx, cy = self.current_click
                s = self.current_box_side_px
                return "save", (cx, cy, s, s)
            if key == ord('n'):
                return "no_ball", None
            if key == ord('u'):
                self.current_click = None
                continue
            if key in (ord('['),):
                self.current_box_side_px = max(8.0, self.current_box_side_px - 2)
                continue
            if key in (ord(']'),):
                self.current_box_side_px = min(80.0, self.current_box_side_px + 2)
                continue
            if key == ord('g'):
                self.show_suggestions = not self.show_suggestions
                continue
            if key == 81 or key == 2:  # left-arrow — varies by OS
                return "back", None
            if key == ord('s'):
                return "skip", None
            if key == ord('q'):
                return "quit", None
            if key == ord('?'):
                print(__doc__.split("Keys")[1].split("Output")[0])
                continue


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run(args) -> int:
    out_root: Path = args.output
    ensure_dirs(out_root)
    write_data_yaml(out_root)

    frames = pick_frames(args.video, args.n_frames,
                          args.start_sec, args.end_sec)
    suggestions = load_suggestions(args.existing_jsonl, args.camera) \
        if args.existing_jsonl else {}
    progress = load_progress(out_root)
    done: set[int] = set(progress.get("done_frames", []))

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {args.video}")

    ui = LabelUI()
    labeled = int(progress.get("labeled", 0))
    skipped = int(progress.get("skipped", 0))

    print(f"label_ball_frames.py")
    print(f"  video       : {args.video}  (camera={args.camera})")
    print(f"  suggestions : {len(suggestions)} frames from {args.existing_jsonl}")
    print(f"  n_frames    : {len(frames)}   (already done: {len(done)})")
    print(f"  output      : {out_root}")
    print("  controls    : space=save  n=no_ball  u=undo  [/]=resize  "
          "g=sugg  q=quit")

    i = 0
    while i < len(frames):
        frame_idx = frames[i]
        if frame_idx in done and not args.redo_done:
            i += 1
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            i += 1
            continue
        fh, fw = frame.shape[:2]
        sugg = suggestions.get(frame_idx, [])
        status = (f"{i+1}/{len(frames)}  frame={frame_idx}  "
                  f"labeled={labeled}  skipped={skipped}")
        verdict, lab = ui.label_frame(frame, sugg, status)

        split = assign_split(frame_idx, args.val_frac)
        stem = f"{args.camera}_f{frame_idx:06d}"
        img_path = out_root / "images" / split / f"{stem}.jpg"
        lbl_path = out_root / "labels" / split / f"{stem}.txt"

        if verdict == "save" and lab is not None:
            cx, cy, w, h = lab
            lbl_path.write_text(
                yolo_label_line(cx, cy, w, h, fw, fh) + "\n")
            cv2.imwrite(str(img_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            done.add(frame_idx); labeled += 1
        elif verdict == "no_ball":
            lbl_path.write_text("")  # empty = negative sample
            cv2.imwrite(str(img_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            done.add(frame_idx); labeled += 1
        elif verdict == "skip":
            skipped += 1
        elif verdict == "back":
            i = max(0, i - 1)
            continue
        elif verdict == "quit":
            break

        save_progress(out_root, done, labeled, skipped)
        i += 1

    cap.release()
    cv2.destroyAllWindows()
    save_progress(out_root, done, labeled, skipped)
    print(f"\nLabeled {labeled} frames ({skipped} skipped). "
          f"→ {out_root}")
    print("Next: python scripts/train_ball_yolo.py "
          f"--data {out_root}/data.yaml")
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--video",  type=Path, required=True)
    p.add_argument("--camera", choices=["top", "bot"], required=True,
                   help="which lens this video is (affects --existing-jsonl filter)")
    p.add_argument("--output", type=Path, default=Path("data/ball_dataset"))
    p.add_argument("--append", action="store_true",
                   help="(placeholder — always appends via progress.json)")
    p.add_argument("--n-frames", type=int, default=300)
    p.add_argument("--start-sec", type=float, default=0.0)
    p.add_argument("--end-sec",   type=float, default=None)
    p.add_argument("--existing-jsonl", type=Path, default=None,
                   help="ball.jsonl for pre-filled suggestions "
                        "(motion or YOLO output).")
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--redo-done", action="store_true",
                   help="re-label frames already in progress.json")
    return p.parse_args()


def main() -> int:
    return run(parse_args())


if __name__ == "__main__":
    sys.exit(main())
