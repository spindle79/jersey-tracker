#!/usr/bin/env python3
"""
label_ball_web.py — browser-based ball labeler.

Same goal as `label_ball_frames.py` but with a much faster UX:
  * Motion-detector candidates show up as NUMBERED yellow boxes.
  * Press 1-9 (or click the box) to accept that candidate as the ball.
  * Click anywhere on the image to place a custom label (if detector missed).
  * n = no ball in frame.  s = skip.  ← = back.  z = 100% zoom toggle.
  * Everything else is auto-advance, so you're mostly just tapping number keys.

Architecture
------------
* Stdlib `http.server` running on localhost (default :8765). No Flask, no
  Node, no dependencies beyond what the pipeline already needs.
* All HTML/CSS/JS served inline from this file — single artifact.
* Frames are decoded on demand from the video and cached to a tmpdir as
  downscaled JPGs (for fast transfer) — UI works at 2x smaller than
  native, converts click coords back on save.
* Labels written to the same YOLO dataset layout that `train_ball_yolo.py`
  consumes. If you already started labeling with `label_ball_frames.py`,
  `--output` the same directory and this will resume off `progress.json`.

Usage
-----
    python scripts/label_ball_web.py \\
        --video data/clips/full_match_left_und.mp4 \\
        --camera top \\
        --existing-jsonl data/detections/ball.jsonl \\
        --n-frames 300 \\
        --output data/ball_dataset

    # Opens http://localhost:8765 in your default browser.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import os
import sys
import tempfile
import threading
import webbrowser
from collections import defaultdict
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Dataset plumbing — mirrors label_ball_frames.py
# ---------------------------------------------------------------------------

def ensure_dirs(out_root: Path) -> None:
    for split in ("train", "val"):
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)


def yolo_line(cx_px: float, cy_px: float, w_px: float, h_px: float,
              W: int, H: int) -> str:
    return (f"0 {cx_px/W:.6f} {cy_px/H:.6f} "
            f"{w_px/W:.6f} {h_px/H:.6f}")


def assign_split(frame_idx: int, val_frac: float = 0.2) -> str:
    h = int(hashlib.sha1(str(frame_idx).encode()).hexdigest(), 16)
    return "val" if (h % 1000) / 1000.0 < val_frac else "train"


def write_data_yaml(out_root: Path) -> None:
    (out_root / "data.yaml").write_text(
        f"path: {out_root.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "nc: 1\n"
        "names: [ball]\n"
    )


def load_suggestions(jsonl: Path, camera: str
                     ) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = defaultdict(list)
    if not jsonl or not jsonl.exists():
        return {}
    for line in jsonl.open():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if r.get("camera") != camera:
            continue
        bb = r["bbox"]
        out[int(r["frame"])].append({
            "cx": (bb[0] + bb[2]) / 2.0,
            "cy": (bb[1] + bb[3]) / 2.0,
            "w":  max(8.0, bb[2] - bb[0]),
            "h":  max(8.0, bb[3] - bb[1]),
            "conf": float(r.get("confidence", 0.0)),
            "source": r.get("source", "?"),
        })
    for k in out:
        out[k].sort(key=lambda c: -c["conf"])
    return dict(out)


# ---------------------------------------------------------------------------
# Session state (singleton — accessed by the HTTP handler)
# ---------------------------------------------------------------------------

class Session:
    def __init__(self, video: Path, camera: str, out_root: Path,
                 frames: list[int], suggestions: dict[int, list[dict]],
                 val_frac: float, display_side: int,
                 serve_format: str, save_format: str,
                 jpeg_quality: int, png_level: int) -> None:
        self.video = video
        self.camera = camera
        self.out_root = out_root
        self.frames = frames
        self.suggestions = suggestions
        self.val_frac = val_frac
        self.display_side = display_side
        self.serve_format = serve_format   # "png" | "jpeg"
        self.save_format  = save_format    # "png" | "jpeg"
        self.jpeg_quality = jpeg_quality
        self.png_level    = png_level

        self.cache_dir = Path(tempfile.mkdtemp(prefix="balllabel_"))
        self.cap = cv2.VideoCapture(str(video))
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open {video}")
        self.native_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.native_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        # Display scale so longest side == display_side. Default `display_side`
        # is set to a very large number (8192) so native 4K passes through
        # unchanged — ball is 4-8 px and downsampling wastes the pixels you
        # actually need to click. Labels are always stored at native res.
        self.scale = min(1.0, display_side / max(self.native_w, self.native_h))
        self.disp_w = int(self.native_w * self.scale)
        self.disp_h = int(self.native_h * self.scale)

        # Progress
        self.progress_path = out_root / "progress.json"
        try:
            self.progress = json.loads(self.progress_path.read_text())
        except Exception:
            self.progress = {}
        self.done_frames = set(int(f) for f in self.progress.get("done_frames", []))
        self.labeled = int(self.progress.get("labeled", 0))
        self.skipped = int(self.progress.get("skipped", 0))

        self.idx = 0  # pointer into self.frames
        self.lock = threading.Lock()

    def save_progress(self) -> None:
        self.progress_path.write_text(json.dumps({
            "done_frames": sorted(self.done_frames),
            "labeled": self.labeled,
            "skipped": self.skipped,
        }, indent=2))

    def frame_filename(self, frame_idx: int) -> str:
        """The cached filename — extension depends on --serve-format."""
        ext = "png" if self.serve_format == "png" else "jpg"
        return f"f{frame_idx:07d}.{ext}"

    def ensure_frame_file(self, frame_idx: int) -> Path:
        """Decode the frame and cache it; return path.

        Format is --serve-format (PNG lossless by default). No JPEG
        compression at native 4K unless the caller explicitly asked for
        JPEG for bandwidth reasons.
        """
        p = self.cache_dir / self.frame_filename(frame_idx)
        if p.exists():
            return p
        with self.lock:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = self.cap.read()
        if not ok:
            return p  # missing file = handler will 404; safer than crash
        if self.scale < 1.0:
            frame = cv2.resize(frame, (self.disp_w, self.disp_h),
                               interpolation=cv2.INTER_AREA)
        if self.serve_format == "png":
            # PNG is always lossless; --png-level trades speed vs file size.
            # Level 1 is a sensible default (fast encode, ~2x the size of
            # level 9 but many times faster).
            cv2.imwrite(str(p), frame,
                        [cv2.IMWRITE_PNG_COMPRESSION, self.png_level])
        else:
            cv2.imwrite(str(p), frame,
                        [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        return p

    # Backwards-compat alias for any caller that still uses the old name.
    def ensure_frame_jpg(self, frame_idx: int) -> Path:
        return self.ensure_frame_file(frame_idx)

    def current_frame_idx(self) -> int | None:
        """Return the current frame idx — skip over frames already done
        (unless the user has navigated back to them)."""
        while 0 <= self.idx < len(self.frames):
            f = self.frames[self.idx]
            return f
        return None

    def advance(self) -> None:
        self.idx += 1

    def rewind(self) -> None:
        self.idx = max(0, self.idx - 1)

    def done(self) -> bool:
        return self.idx >= len(self.frames)

    def peek_next_undone(self) -> int | None:
        while self.idx < len(self.frames) and self.frames[self.idx] in self.done_frames:
            self.idx += 1
        return self.frames[self.idx] if self.idx < len(self.frames) else None


SESSION: Session | None = None   # set in main()


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args) -> None:
        # Less noisy console
        if self.path.startswith("/frames/") or self.path == "/":
            return
        sys.stderr.write("[http] " + (fmt % args) + "\n")

    # ---- GET ------------------------------------------------------------
    def do_GET(self) -> None:
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            self._send_bytes(INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
            return
        if u.path == "/api/next":
            self._api_next(parse_qs(u.query))
            return
        if u.path == "/api/state":
            self._api_state()
            return
        if u.path.startswith("/frames/"):
            try:
                name = u.path.split("/")[-1]
                p = SESSION.cache_dir / name
                if not p.exists():
                    idx = int(name[1:].split(".")[0])
                    p = SESSION.ensure_frame_file(idx)
                if p.exists():
                    mime = ("image/png" if p.suffix.lower() == ".png"
                            else "image/jpeg")
                    self._send_bytes(p.read_bytes(), mime)
                    return
            except Exception as e:
                self._send_json({"error": str(e)}, status=500)
                return
            self.send_error(404); return
        self.send_error(404)

    # ---- POST -----------------------------------------------------------
    def do_POST(self) -> None:
        u = urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length else b""
        try:
            payload = json.loads(body.decode("utf-8")) if body else {}
        except Exception:
            payload = {}
        if u.path == "/api/label":
            self._api_label(payload); return
        if u.path == "/api/nav":
            self._api_nav(payload); return
        self.send_error(404)

    # ---- API ------------------------------------------------------------
    def _api_next(self, qs: dict) -> None:
        S = SESSION
        # Fast-forward past frames already labeled
        S.peek_next_undone()
        if S.done():
            self._send_json({"done": True,
                              "labeled": S.labeled, "skipped": S.skipped,
                              "total": len(S.frames)})
            return
        frame_idx = S.frames[S.idx]
        S.ensure_frame_file(frame_idx)
        sugg = S.suggestions.get(frame_idx, [])[:9]  # cap at 9 so 1-9 keys
        # Emit candidates in NATIVE-pixel coords. JS converts to % of native
        # at draw time — robust to however the browser ends up rendering
        # the image (max-width, zoom toggle, DPI scaling).
        s_native = [{
            "cx": c["cx"], "cy": c["cy"],
            "w":  c["w"],  "h":  c["h"],
            "conf": c["conf"], "source": c["source"],
        } for c in sugg]
        self._send_json({
            "done": False,
            "frame_idx": frame_idx,
            "frame_url": f"/frames/{S.frame_filename(frame_idx)}",
            "disp_w": S.disp_w, "disp_h": S.disp_h,
            "native_w": S.native_w, "native_h": S.native_h,
            "suggestions": s_native,
            "position": S.idx, "total": len(S.frames),
            "labeled": S.labeled, "skipped": S.skipped,
        })

    def _api_state(self) -> None:
        S = SESSION
        self._send_json({"labeled": S.labeled, "skipped": S.skipped,
                          "total": len(S.frames),
                          "position": S.idx})

    def _api_nav(self, payload: dict) -> None:
        S = SESSION
        if payload.get("action") == "back":
            # Move back one, allow re-labeling (don't skip done frames on
            # subsequent /next calls — caller may want to correct).
            if S.idx > 0:
                S.idx -= 1
                # If the frame we're going back to was "done", let them
                # relabel; remove from the skip-set.
                prev = S.frames[S.idx]
                if prev in S.done_frames:
                    # Treat as undo: remove old label files so this re-saves.
                    S.done_frames.discard(prev)
                    S.labeled = max(0, S.labeled - 1)
                    S.save_progress()
        self._api_state()

    def _api_label(self, payload: dict) -> None:
        S = SESSION
        frame_idx = int(payload["frame_idx"])
        verdict = payload["verdict"]   # "save" | "no_ball" | "skip"

        split = assign_split(frame_idx, S.val_frac)
        stem = f"{S.camera}_f{frame_idx:06d}"
        save_ext = "png" if S.save_format == "png" else "jpg"
        img_path = S.out_root / "images" / split / f"{stem}.{save_ext}"
        lbl_path = S.out_root / "labels" / split / f"{stem}.txt"

        if verdict in ("save", "no_ball"):
            S.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = S.cap.read()
            if not ok:
                self._send_json({"error": "could not read frame"}, 500); return
            if verdict == "save":
                cx = float(payload["cx_native"])
                cy = float(payload["cy_native"])
                w  = float(payload.get("w_native", 20.0))
                h  = float(payload.get("h_native", 20.0))
                lbl_path.write_text(
                    yolo_line(cx, cy, w, h, S.native_w, S.native_h) + "\n")
            else:
                lbl_path.write_text("")  # negative sample
            # Lossless PNG by default so the training set is a faithful
            # copy of the native 4K source. `--save-format jpeg` falls
            # back to near-lossless JPEG (quality 95).
            if S.save_format == "png":
                cv2.imwrite(str(img_path), frame,
                            [cv2.IMWRITE_PNG_COMPRESSION, S.png_level])
            else:
                cv2.imwrite(str(img_path), frame,
                            [cv2.IMWRITE_JPEG_QUALITY, S.jpeg_quality])
            S.done_frames.add(frame_idx)
            S.labeled += 1
        elif verdict == "skip":
            S.skipped += 1

        S.idx += 1
        S.save_progress()
        self._api_state()

    # ---- helpers --------------------------------------------------------
    def _send_bytes(self, body: bytes, mime: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, obj, status: int = 200) -> None:
        self._send_bytes(json.dumps(obj).encode("utf-8"),
                          "application/json", status=status)


# ---------------------------------------------------------------------------
# UI — single-file HTML / CSS / JS
# ---------------------------------------------------------------------------

INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en"><head>
<meta charset="utf-8">
<title>Ball Labeler</title>
<style>
:root { --bg:#141414; --fg:#eee; --panel:#202020; --accent:#ffd400;
        --ok:#3fa34d; --warn:#c0392b; --muted:#888; }
* { box-sizing: border-box; }
body { font-family: -apple-system, system-ui, sans-serif;
       background: var(--bg); color: var(--fg); margin: 0; }
.topbar { display: flex; align-items: center; gap: 1rem; padding: .6rem 1rem;
          background: var(--panel); border-bottom: 1px solid #000;
          position: sticky; top: 0; z-index: 20; }
.topbar .spacer { flex: 1; }
.btn { padding: .4rem .9rem; border: 1px solid #444; background: #2a2a2a;
       color: var(--fg); cursor: pointer; border-radius: 4px;
       font-size: 13px; }
.btn:hover  { background: #3a3a3a; }
.btn.ok     { border-color: var(--ok);   background: #2c3e2e; }
.btn.warn   { border-color: var(--warn); background: #3e2c2c; }
.btn:disabled { opacity: .4; cursor: default; }
.progress-wrap { width: 240px; height: 8px; background: #000; border-radius: 4px; overflow: hidden; }
.progress-bar  { height: 100%; background: var(--accent); transition: width .15s; }
.counters { font-variant-numeric: tabular-nums; font-size: 13px; color: #bbb; }
.main { display: flex; justify-content: center; padding: 1rem; }
/* Wrapper sizes itself to the image; overlays are positioned via percentage
 * of native dimensions so they scale automatically when CSS resizes the img.
 * This is the only reliable way to keep the pixel-picked click position
 * matching what the user saw on screen. */
.frame-wrap { position: relative; display: inline-block;
              border: 1px solid #333; cursor: crosshair; user-select: none; }
.frame-wrap img { display: block; max-width: 95vw; max-height: 80vh;
                  image-rendering: -webkit-optimize-contrast;
                  image-rendering: crisp-edges; }
.frame-wrap.zoomed { max-width: 95vw; max-height: 80vh; overflow: auto; }
.frame-wrap.zoomed img { max-width: none; max-height: none; }
.overlay { position: absolute; inset: 0; pointer-events: none; }
.cand { position: absolute; border: 2px solid var(--accent); border-radius: 2px;
        pointer-events: auto; cursor: pointer;
        transform: translate(-50%, -50%); }
.cand:hover  { background: rgba(255, 212, 0, 0.25); }
.cand-num { position: absolute; top: -20px; left: -1px; font-weight: 700;
            background: var(--accent); color: #000;
            padding: 1px 6px; border-radius: 3px; font-size: 12px; }
.user-pick { position: absolute; border: 3px solid #35f;
             pointer-events: none; border-radius: 2px;
             transform: translate(-50%, -50%); }
.hud { padding: .5rem 1rem; background: var(--panel); color: #bbb;
       font-size: 12px; }
.kbd { display: inline-block; padding: 1px 6px; background: #000;
       color: #eee; border: 1px solid #333; border-radius: 3px;
       font-family: monospace; font-size: 11px; margin: 0 2px; }
.done-screen { padding: 3rem; text-align: center; font-size: 18px; }
</style>
</head><body>
<div class="topbar">
  <button class="btn" onclick="api('nav', {action:'back'}, loadNext)" title="previous frame (←)">◀ Back</button>
  <button class="btn warn" onclick="submit('no_ball')" title="no ball visible (n)">No Ball</button>
  <button class="btn" onclick="submit('skip')" title="skip (s)">Skip</button>
  <button class="btn" onclick="toggleZoom()" title="100% zoom (z)">Zoom</button>
  <div class="spacer"></div>
  <div class="counters" id="counters"></div>
  <div class="progress-wrap"><div class="progress-bar" id="pbar"></div></div>
</div>

<div class="main"><div class="frame-wrap" id="fw">
  <img id="img" alt="">
  <div class="overlay" id="overlay"></div>
</div></div>

<div class="hud">
  <strong>Click</strong> a yellow box to accept it · <strong>click empty space</strong> to place a custom label at that point.
  Keys: <span class="kbd">1</span>-<span class="kbd">9</span> accept suggestion ·
  <span class="kbd">n</span> no ball · <span class="kbd">s</span> skip ·
  <span class="kbd">←</span> back · <span class="kbd">z</span> zoom ·
  <span class="kbd">[</span>/<span class="kbd">]</span> box size.
  Current box: <span id="boxsize">20</span> px.
</div>

<script>
let CUR = null;        // current frame server payload (native coords)
let BOX = 20;          // native-px box size for custom clicks
let USER_PICK = null;  // {cx_native, cy_native} if user clicked to place

const fw      = document.getElementById('fw');
const img     = document.getElementById('img');
const overlay = document.getElementById('overlay');

async function api(ep, body, cb) {
  const r = await fetch('/api/' + ep, {
    method: body ? 'POST' : 'GET',
    headers: {'Content-Type': 'application/json'},
    body: body ? JSON.stringify(body) : undefined,
  });
  const j = await r.json();
  if (cb) cb(j);
}

function clearOverlay() { overlay.innerHTML = ''; }

// Percent-of-native positioning — works whether the browser renders the
// image at 25%, 100%, or 200% of intrinsic size, because CSS percentages
// resolve against the overlay container which is sized to the img.
function pctX(cx) { return (cx / CUR.native_w) * 100; }
function pctY(cy) { return (cy / CUR.native_h) * 100; }

function drawCandidates(cands) {
  cands.forEach((c, i) => {
    const box = document.createElement('div');
    box.className = 'cand';
    box.style.left   = pctX(c.cx) + '%';
    box.style.top    = pctY(c.cy) + '%';
    box.style.width  = pctX(c.w)  + '%';
    box.style.height = pctY(c.h)  + '%';
    box.title = `#${i+1}  conf=${c.conf.toFixed(2)}  src=${c.source}`;
    box.onclick = (ev) => { ev.stopPropagation(); accept(i); };
    const tag = document.createElement('div');
    tag.className = 'cand-num';
    tag.textContent = (i+1);
    box.appendChild(tag);
    overlay.appendChild(box);
  });
}

function drawUserPick() {
  [...overlay.querySelectorAll('.user-pick')].forEach(e => e.remove());
  if (!USER_PICK) return;
  const box = document.createElement('div');
  box.className = 'user-pick';
  box.style.left   = pctX(USER_PICK.cx_native) + '%';
  box.style.top    = pctY(USER_PICK.cy_native) + '%';
  box.style.width  = pctX(BOX) + '%';
  box.style.height = pctY(BOX) + '%';
  overlay.appendChild(box);
}

function updateHUD() {
  document.getElementById('counters').textContent =
    `labeled ${CUR.labeled} · skipped ${CUR.skipped} · frame ${CUR.position+1}/${CUR.total}`;
  document.getElementById('pbar').style.width =
    Math.round(100 * (CUR.position+1) / CUR.total) + '%';
  document.getElementById('boxsize').textContent = BOX;
}

async function loadNext() {
  USER_PICK = null;
  clearOverlay();
  const r = await fetch('/api/next');
  const j = await r.json();
  if (j.done) {
    document.body.innerHTML =
      `<div class='done-screen'>Done! ${j.labeled} labeled, ${j.skipped} skipped (of ${j.total} frames). ` +
      `You can close this tab and run <code>python scripts/train_ball_yolo.py --data &lt;outdir&gt;/data.yaml</code>.</div>`;
    return;
  }
  CUR = j;
  img.src = j.frame_url + '?t=' + Date.now();
  await new Promise(res => img.onload = res);
  // Overlay container auto-sizes to img; we don't fix fw's width/height.
  drawCandidates(j.suggestions);
  updateHUD();
}

function accept(idx) {
  if (!CUR || idx >= CUR.suggestions.length) return;
  const c = CUR.suggestions[idx];
  submitPayload({
    frame_idx: CUR.frame_idx, verdict: 'save',
    cx_native: c.cx, cy_native: c.cy, w_native: c.w, h_native: c.h,
  });
}

function submit(verdict) {
  if (!CUR) return;
  if (verdict === 'save') {
    if (!USER_PICK) return;
    submitPayload({
      frame_idx: CUR.frame_idx, verdict: 'save',
      cx_native: USER_PICK.cx_native, cy_native: USER_PICK.cy_native,
      w_native: BOX, h_native: BOX,
    });
  } else {
    submitPayload({frame_idx: CUR.frame_idx, verdict});
  }
}

async function submitPayload(payload) {
  await api('label', payload);
  loadNext();
}

img.addEventListener('click', (ev) => {
  if (!CUR) return;
  // Use the IMAGE's bounding rect (not the wrapper's) to get the true
  // displayed area, then convert CSS px → native px via the intrinsic
  // ratio. This works at any browser zoom / CSS scale factor.
  const rect = img.getBoundingClientRect();
  const cssX = ev.clientX - rect.left;
  const cssY = ev.clientY - rect.top;
  const nx = cssX * (CUR.native_w / rect.width);
  const ny = cssY * (CUR.native_h / rect.height);
  USER_PICK = {cx_native: nx, cy_native: ny};
  drawUserPick();
});

document.addEventListener('keydown', (ev) => {
  if (!CUR) return;
  if (ev.key >= '1' && ev.key <= '9') {
    accept(parseInt(ev.key, 10) - 1);
  } else if (ev.key === 'n') {
    submit('no_ball');
  } else if (ev.key === 's') {
    submit('skip');
  } else if (ev.key === ' ') {
    // space = save user pick if present, else skip
    if (USER_PICK) submit('save');
    else submit('skip');
    ev.preventDefault();
  } else if (ev.key === 'ArrowLeft') {
    api('nav', {action: 'back'}, loadNext);
  } else if (ev.key === 'z') {
    toggleZoom();
  } else if (ev.key === '[') {
    BOX = Math.max(8, BOX - 2); redrawUserPick();
  } else if (ev.key === ']') {
    BOX = Math.min(80, BOX + 2); redrawUserPick();
  } else if (ev.key === 'u') {
    USER_PICK = null; redrawUserPick();
  }
});

function redrawUserPick() {
  drawUserPick();  // already clears + redraws
  document.getElementById('boxsize').textContent = BOX;
}

function toggleZoom() { fw.classList.toggle('zoomed'); }

loadNext();
</script>
</body></html>
"""


# ---------------------------------------------------------------------------
# Frame picking
# ---------------------------------------------------------------------------

def pick_frames(video: Path, n: int, start_sec: float,
                end_sec: float | None) -> list[int]:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    first = int(start_sec * fps)
    last = min(int((end_sec or total / fps) * fps), total - 1)
    if last <= first:
        raise ValueError(f"bad time range: {start_sec}..{end_sec}")
    # Cast to plain int — np.int64 is not JSON-serializable and we
    # expose frame indices in the API responses.
    return [int(x) for x in np.linspace(first, last, n).round().astype(int)]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--video",  type=Path, required=True)
    p.add_argument("--camera", choices=["top", "bot"], required=True)
    p.add_argument("--output", type=Path, default=Path("data/ball_dataset"))
    p.add_argument("--n-frames", type=int, default=300)
    p.add_argument("--start-sec", type=float, default=0.0)
    p.add_argument("--end-sec",   type=float, default=None)
    p.add_argument("--existing-jsonl", type=Path, default=None)
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--display-side", type=int, default=8192,
                   help="longest image edge served to the browser. Default "
                        "8192 means native 4K passes through unchanged so "
                        "small balls stay sharp. Lower to 1920 if your "
                        "localhost bandwidth to the browser is the limit.")
    p.add_argument("--serve-format", choices=["png", "jpeg"], default="png",
                   help="browser frame format. png=lossless (default, ~4x "
                        "the size of quality-92 JPEG but every pixel is "
                        "exact); jpeg uses --jpeg-quality.")
    p.add_argument("--save-format", choices=["png", "jpeg"], default="png",
                   help="saved training-image format. png=lossless (default "
                        "— faithful 4K source for YOLO training); jpeg uses "
                        "--jpeg-quality.")
    p.add_argument("--jpeg-quality", type=int, default=95,
                   help="JPEG quality 1-100 — only used when a --*-format is "
                        "jpeg. 95 is visually lossless for most content.")
    p.add_argument("--png-level", type=int, default=1,
                   help="PNG compression level 0-9. All levels are lossless; "
                        "0 is fastest/largest, 9 is slowest/smallest. "
                        "Default 1 is fast enough and ~5MB per 4K frame.")
    p.add_argument("--no-browser", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    global SESSION
    ensure_dirs(args.output)
    write_data_yaml(args.output)
    frames = pick_frames(args.video, args.n_frames,
                          args.start_sec, args.end_sec)
    suggestions = load_suggestions(args.existing_jsonl, args.camera) \
        if args.existing_jsonl else {}
    SESSION = Session(
        video=args.video, camera=args.camera, out_root=args.output,
        frames=frames, suggestions=suggestions,
        val_frac=args.val_frac, display_side=args.display_side,
        serve_format=args.serve_format, save_format=args.save_format,
        jpeg_quality=args.jpeg_quality, png_level=args.png_level,
    )

    server = HTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}"
    print(f"label_ball_web.py")
    print(f"  video       : {args.video}  (camera={args.camera})")
    print(f"  suggestions : {len(suggestions)} frames from "
          f"{args.existing_jsonl or '(none)'}")
    print(f"  output      : {args.output}")
    print(f"  frames      : {len(frames)}  already done: {len(SESSION.done_frames)}")
    print(f"  native      : {SESSION.native_w}x{SESSION.native_h} → "
          f"display {SESSION.disp_w}x{SESSION.disp_h}")
    print(f"  serve fmt   : {SESSION.serve_format}"
          f"{' (lossless)' if SESSION.serve_format == 'png' else f' q={SESSION.jpeg_quality}'}")
    print(f"  save fmt    : {SESSION.save_format}"
          f"{' (lossless)' if SESSION.save_format == 'png' else f' q={SESSION.jpeg_quality}'}")
    print(f"\n>>> open {url} in your browser (Cmd-click in Terminal to launch)")
    print("    Ctrl-C in this terminal to stop the server when done.\n")
    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        SESSION.save_progress()
        SESSION.cap.release()
        print(f"\nSaved {SESSION.labeled} labels ({SESSION.skipped} skipped) → {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
