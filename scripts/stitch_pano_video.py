#!/usr/bin/env python3
"""stitch_pano_video.py — combine the two per-lens Veo videos into one
single-camera cylindrical panorama video.

Pipeline: two ffmpeg decoders (one per lens) → stdin pipes → cv2.remap
(pre-computed maps, same technique as undistort_video.py) → hard-seam
blend → stdout pipe → ffmpeg encoder.

Requirements
------------
Python:  python3 >= 3.9, opencv-python, numpy
Binary:  ffmpeg + ffprobe on PATH (`brew install ffmpeg` on macOS)
Optional: tqdm for a nicer progress bar

Usage
-----
  # Defaults: cylindrical 120°×67.5°, 1920×1080, auto-pick encoder
  python scripts/stitch_pano_video.py \\
      --left   data/clips/full_match_left.mp4 \\
      --right  data/clips/full_match_right.mp4 \\
      --output data/clips/full_match_pano.mp4

  # Quick test: first 60 seconds
  python scripts/stitch_pano_video.py ... --seconds 60

  # Seek 4 minutes in, 10 seconds of output
  python scripts/stitch_pano_video.py ... --start 240 --seconds 10

  # Different projection / FOV
  python scripts/stitch_pano_video.py ... --projection cylindrical \\
      --fov-x-deg 120 --fov-y-deg 67.5

  # Force CPU encoder, higher quality
  python scripts/stitch_pano_video.py ... --encoder libx264 --q 20
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

try:
    import cv2
except ImportError:
    sys.exit("ERROR: opencv-python not installed. Run:\n"
             "    pip install opencv-python numpy\n")
try:
    import numpy as np
except ImportError:
    sys.exit("ERROR: numpy not installed.  Run: pip install numpy")

try:
    from tqdm import tqdm
    HAVE_TQDM = True
except ImportError:
    HAVE_TQDM = False


# ============================================================================
# Encoder detection (copied from undistort_video.py — keep this script
# standalone so it doesn't depend on that one at runtime)
# ============================================================================

ENCODER_PRESETS = {
    "hevc_videotoolbox":  ("-c:v hevc_videotoolbox -tag:v hvc1 -q:v {q}",
                            "hardware (Apple VideoToolbox HEVC)"),
    "h264_videotoolbox":  ("-c:v h264_videotoolbox -q:v {q}",
                            "hardware (Apple VideoToolbox H.264)"),
    "hevc_nvenc":         ("-c:v hevc_nvenc -tag:v hvc1 -preset p5 -cq {q}",
                            "hardware (NVIDIA NVENC HEVC)"),
    "h264_nvenc":         ("-c:v h264_nvenc -preset p5 -cq {q}",
                            "hardware (NVIDIA NVENC H.264)"),
    "hevc_vaapi":         ("-vaapi_device /dev/dri/renderD128 "
                            "-vf format=nv12,hwupload -c:v hevc_vaapi -qp {q}",
                            "hardware (VAAPI HEVC)"),
    "libx264":            ("-c:v libx264 -preset veryfast -crf {q}",
                            "software (libx264, CPU)"),
    "libx265":            ("-c:v libx265 -tag:v hvc1 -preset veryfast -crf {q}",
                            "software (libx265, CPU)"),
}

PREFERENCE = {
    "Darwin":  ["hevc_videotoolbox", "h264_videotoolbox", "libx264"],
    "Linux":   ["hevc_nvenc", "h264_nvenc", "hevc_vaapi", "libx264"],
    "Windows": ["hevc_nvenc", "h264_nvenc", "libx264"],
}


def list_ffmpeg_encoders() -> set[str]:
    try:
        out = subprocess.check_output(
            ["ffmpeg", "-hide_banner", "-encoders"],
            stderr=subprocess.DEVNULL, text=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        return set()
    names = set()
    for line in out.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) >= 2 and parts[0].startswith("V"):
            names.add(parts[1])
    return names


def test_encoder(name: str) -> bool:
    preset, _ = ENCODER_PRESETS[name]
    args = preset.format(q=30).split()
    try:
        r = subprocess.run(
            ["ffmpeg", "-hide_banner", "-v", "error",
             "-f", "lavfi", "-i", "color=c=black:s=320x240:d=0.1:r=5",
             *args, "-f", "null", "-"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=15, check=False)
        return r.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False


def pick_encoder(user_choice: str | None) -> tuple[str, str]:
    available = list_ffmpeg_encoders()
    if user_choice:
        if user_choice not in available:
            sys.exit(f"ERROR: encoder '{user_choice}' not available.\n"
                     f"Available: {sorted(a for a in available if a in ENCODER_PRESETS)}")
        return user_choice, ENCODER_PRESETS[user_choice][1]
    prefs = PREFERENCE.get(platform.system(), ["libx264"])
    for name in prefs:
        if name in available and name in ENCODER_PRESETS:
            if name.startswith(("libx", "libopen")) or test_encoder(name):
                return name, ENCODER_PRESETS[name][1]
            print(f"  note: {name} listed but failed runtime test; trying next...")
    sys.exit("ERROR: no working encoder available.")


# ============================================================================
# Calibration loading
# ============================================================================

def parse_flat_mat(s: str, r: int, c: int) -> np.ndarray:
    vals = [float(x) for x in s.split(",")]
    if len(vals) != r * c:
        raise ValueError(f"expected {r*c} floats, got {len(vals)}")
    return np.array(vals, dtype=np.float64).reshape(r, c)


def load_calib(veo_json: Path) -> dict:
    raw = json.loads(veo_json.read_text())
    a = raw["alignment"]
    return {
        "L": {
            "K": parse_flat_mat(a["intrinsic_left"], 3, 3),
            "D": np.array([float(x) for x in a["distortion_left"].split(",")]),
            "lens2camera": parse_flat_mat(a["lens_left2camera"], 4, 4),
        },
        "R": {
            "K": parse_flat_mat(a["intrinsic_right"], 3, 3),
            "D": np.array([float(x) for x in a["distortion_right"].split(",")]),
            "lens2camera": parse_flat_mat(a["lens_right2camera"], 4, 4),
        },
    }


def rational_distort_vec(x_n: np.ndarray, y_n: np.ndarray, D: np.ndarray):
    k1, k2, p1, p2, k3, k4, k5, k6 = [D[i] for i in range(8)]
    r2 = x_n * x_n + y_n * y_n
    r4 = r2 * r2
    r6 = r4 * r2
    num = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
    den = 1.0 + k4 * r2 + k5 * r4 + k6 * r6
    radial = num / den
    x_d = x_n * radial + 2.0 * p1 * x_n * y_n + p2 * (r2 + 2.0 * x_n * x_n)
    y_d = y_n * radial + p1 * (r2 + 2.0 * y_n * y_n) + 2.0 * p2 * x_n * y_n
    return x_d, y_d


# ============================================================================
# Panorama ray generation (same as _pano_stitch_demo)
# ============================================================================

def gen_rays(pano_w: int, pano_h: int, projection: str,
              fov_x: float, fov_y: float,
              yaw_offset: float, pitch_offset: float) -> np.ndarray:
    u, v = np.meshgrid(np.arange(pano_w), np.arange(pano_h), indexing="xy")
    if projection == "cylindrical":
        lon = ((u + 0.5) / pano_w - 0.5) * fov_x + yaw_offset
        lat = (0.5 - (v + 0.5) / pano_h) * fov_y + pitch_offset
        cos_lat = np.cos(lat)
        return np.stack([np.sin(lon) * cos_lat, -np.sin(lat),
                         np.cos(lon) * cos_lat], axis=-1)
    elif projection == "panini":
        half_w = 2 * np.tan(fov_x / 4.0)
        half_h = np.tan(fov_y / 2.0)
        x_n = ((u + 0.5) / pano_w - 0.5) * 2 * half_w
        y_n = (0.5 - (v + 0.5) / pano_h) * 2 * half_h
        lon = 2 * np.arctan(x_n / 2) + yaw_offset
        lat = np.arctan(y_n * (1 + np.cos(lon - yaw_offset)) / 2) + pitch_offset
        cos_lat = np.cos(lat)
        return np.stack([np.sin(lon) * cos_lat, -np.sin(lat),
                         np.cos(lon) * cos_lat], axis=-1)
    elif projection == "pinhole":
        half_w = np.tan(fov_x / 2.0)
        half_h = np.tan(fov_y / 2.0)
        x = ((u + 0.5) / pano_w - 0.5) * 2.0 * half_w
        y = (0.5 - (v + 0.5) / pano_h) * 2.0 * half_h
        raw = np.stack([x, -y, np.ones_like(x)], axis=-1)
        cp, sp = np.cos(pitch_offset), np.sin(pitch_offset)
        cy_, sy_ = np.cos(yaw_offset), np.sin(yaw_offset)
        R = (np.array([[cy_, 0, sy_], [0, 1, 0], [-sy_, 0, cy_]])
             @ np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]]))
        return raw @ R.T
    else:
        raise ValueError(f"unknown projection: {projection}")


def build_maps(lens: dict, rays: np.ndarray, lens_w: int, lens_h: int
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    K = lens["K"]
    D = lens["D"]
    cam2lens = np.linalg.inv(lens["lens2camera"])[:3, :3]
    ray_lens = rays @ cam2lens.T
    z = ray_lens[..., 2]
    in_front = z > 0.05
    z_safe = np.where(in_front, z, 1.0)
    x_n = ray_lens[..., 0] / z_safe
    y_n = ray_lens[..., 1] / z_safe
    x_d, y_d = rational_distort_vec(x_n, y_n, D)
    px = K[0, 0] * x_d + K[0, 2]
    py = K[1, 1] * y_d + K[1, 2]
    in_frame = in_front & (px >= 0) & (px < lens_w - 1) \
               & (py >= 0) & (py < lens_h - 1)
    mapx = np.where(in_frame, px, -1).astype(np.float32)
    mapy = np.where(in_frame, py, -1).astype(np.float32)
    return mapx, mapy, in_frame


def feather_weights(in_L: np.ndarray, in_R: np.ndarray,
                     width_px: int) -> tuple[np.ndarray, np.ndarray]:
    dL = cv2.distanceTransform(in_L.astype(np.uint8), cv2.DIST_L2, 5)
    dR = cv2.distanceTransform(in_R.astype(np.uint8), cv2.DIST_L2, 5)
    wL = np.clip(dL / max(1, width_px), 0.0, 1.0)
    wR = np.clip(dR / max(1, width_px), 0.0, 1.0)
    tot = wL + wR
    tot = np.where(tot < 1e-3, 1.0, tot)
    return (wL / tot).astype(np.float32), (wR / tot).astype(np.float32)


# ============================================================================
# Pipeline
# ============================================================================

def probe_video(path: Path) -> dict:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate",
        "-show_entries", "format=duration",
        "-of", "json", str(path),
    ], text=True)
    info = json.loads(out)
    v = info["streams"][0]
    num, den = v["r_frame_rate"].split("/")
    return {
        "width": int(v["width"]),
        "height": int(v["height"]),
        "fps": float(num) / float(den),
        "duration": float(info["format"]["duration"]),
    }


def open_decoder(path: Path, start: float | None, seconds: float | None
                 ) -> subprocess.Popen:
    cmd = ["ffmpeg", "-hide_banner", "-v", "error"]
    if start is not None:
        cmd += ["-ss", f"{start}"]
    cmd += ["-i", str(path)]
    if seconds is not None:
        cmd += ["-t", f"{seconds}"]
    cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE,
                             bufsize=20 * 1024 * 1024)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--left",  type=Path, default=None,
                    help="per-lens LEFT input mp4 (native 4K)")
    ap.add_argument("--right", type=Path, default=None,
                    help="per-lens RIGHT input mp4 (native 4K)")
    ap.add_argument("--output", type=Path, default=None,
                    help="output stitched panorama mp4")
    ap.add_argument("--veo-json", type=Path,
                    default=Path("data/calibration/veo_raw.json"))
    ap.add_argument("--projection", default="cylindrical",
                    help="cylindrical | panini | pinhole")
    ap.add_argument("--fov-x-deg", type=float, default=120.0)
    ap.add_argument("--fov-y-deg", type=float, default=67.5)
    ap.add_argument("--pitch-offset-deg", type=float, default=-15.0)
    ap.add_argument("--yaw-offset-deg", type=float, default=0.0)
    ap.add_argument("--pano-w", type=int, default=1920)
    ap.add_argument("--pano-h", type=int, default=1080)
    ap.add_argument("--start",   type=float, default=None)
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--stitch", choices=["hard", "feather"], default="hard",
                    help="seam style — hard avoids ghosting in overlap")
    ap.add_argument("--feather-px", type=int, default=60,
                    help="for --stitch feather, width of the blend band")
    ap.add_argument("--encoder", default=None,
                    help="force a specific ffmpeg encoder (default: auto)")
    ap.add_argument("--q", type=int, default=22,
                    help="quality: CRF for x26x, q:v for VideoToolbox, etc.")
    ap.add_argument("--list-encoders", action="store_true")
    ap.add_argument("--pan-csv", type=Path, default=None,
                    help="Phase-2 pan track (from pan_controller.py). When "
                         "supplied, remap is recomputed per frame from the "
                         "CSV's (yaw, pitch, fov) instead of using static "
                         "--yaw-offset-deg/--pitch-offset-deg/--fov-*. "
                         "Adds ~30-100 ms/frame so the whole match takes a "
                         "few × real-time offline.")
    args = ap.parse_args()

    if args.list_encoders:
        avail = list_ffmpeg_encoders()
        print("Available encoders:")
        seen: set[str] = set()
        for name in PREFERENCE.get(platform.system(), []) + list(ENCODER_PRESETS):
            if name in avail and name not in seen:
                _, desc = ENCODER_PRESETS[name]
                print(f"  {name:<22}  {desc}")
                seen.add(name)
        return

    for req in ("left", "right", "output"):
        if getattr(args, req) is None:
            sys.exit(f"ERROR: --{req} is required (use --help for usage)")
    if not args.left.exists():   sys.exit(f"ERROR: not found: {args.left}")
    if not args.right.exists():  sys.exit(f"ERROR: not found: {args.right}")
    if not args.veo_json.exists(): sys.exit(f"ERROR: not found: {args.veo_json}")

    cal = load_calib(args.veo_json)

    # Probe input
    info_L = probe_video(args.left)
    info_R = probe_video(args.right)
    if (info_L["width"], info_L["height"]) != (info_R["width"], info_R["height"]):
        print(f"WARN: lens sizes differ: L={info_L['width']}×{info_L['height']}  "
              f"R={info_R['width']}×{info_R['height']}")
    W_in = info_L["width"]
    H_in = info_L["height"]
    fps = info_L["fps"]
    duration = min(info_L["duration"], info_R["duration"])
    planned_sec = args.seconds if args.seconds is not None else (
        duration - (args.start or 0.0))
    planned_frames = int(round(planned_sec * fps))
    print(f"inputs:  {W_in}×{H_in} @ {fps:.2f} fps")
    print(f"output:  {args.pano_w}×{args.pano_h}  "
          f"{args.projection} {args.fov_x_deg}°×{args.fov_y_deg}°  "
          f"tilt {args.pitch_offset_deg}°")
    print(f"duration to process: {planned_sec/60:.1f} min  "
          f"({planned_frames} frames)")

    # Load dynamic pan track if requested. The CSV has per-sampled-frame
    # rows; between samples we linearly interp yaw/pitch/fov and rebuild
    # the remap maps.  Keep it sparse — rebuild on every *output* frame
    # only when the pan values changed enough to matter (>0.2° yaw or
    # >1° FOV), otherwise reuse the previous maps.
    pan_track = None
    if args.pan_csv is not None:
        import csv as _csv
        if not args.pan_csv.exists():
            sys.exit(f"ERROR: --pan-csv not found: {args.pan_csv}")
        with open(args.pan_csv) as f:
            reader = _csv.DictReader(f)
            pan_track = [{
                "time_s":     float(r["time_s"]),
                "yaw_deg":    float(r["yaw_deg"]),
                "pitch_deg":  float(r["pitch_deg"]),
                "fov_x_deg":  float(r["fov_x_deg"]),
                "fov_y_deg":  float(r["fov_y_deg"]),
            } for r in reader]
        pan_track.sort(key=lambda d: d["time_s"])
        print(f"pan track: {len(pan_track)} rows, "
              f"{pan_track[0]['time_s']:.2f}s – "
              f"{pan_track[-1]['time_s']:.2f}s")

    # Pre-compute maps and seam masks (initial)
    init_yaw = args.yaw_offset_deg if pan_track is None else pan_track[0]["yaw_deg"]
    init_pitch = args.pitch_offset_deg if pan_track is None else pan_track[0]["pitch_deg"]
    init_fov_x = args.fov_x_deg if pan_track is None else pan_track[0]["fov_x_deg"]
    init_fov_y = args.fov_y_deg if pan_track is None else pan_track[0]["fov_y_deg"]
    rays = gen_rays(args.pano_w, args.pano_h, args.projection,
                     np.radians(init_fov_x), np.radians(init_fov_y),
                     np.radians(init_yaw),
                     np.radians(init_pitch))
    mapx_L, mapy_L, in_L = build_maps(cal["L"], rays, W_in, H_in)
    mapx_R, mapy_R, in_R = build_maps(cal["R"], rays, W_in, H_in)
    cov_L = in_L.sum() / in_L.size
    cov_R = in_R.sum() / in_R.size
    cov_o = (in_L & in_R).sum() / in_L.size
    print(f"coverage: L={cov_L*100:.1f}%  R={cov_R*100:.1f}%  overlap={cov_o*100:.1f}%")

    # Seam mask / weights
    if args.stitch == "hard":
        # Pick whichever lens is further from its coverage edge at each pixel
        dL = cv2.distanceTransform(in_L.astype(np.uint8), cv2.DIST_L2, 5)
        dR = cv2.distanceTransform(in_R.astype(np.uint8), cv2.DIST_L2, 5)
        use_L = (dL >= dR)[..., None]  # broadcasts over color channels
        use_L = np.broadcast_to(use_L, (args.pano_h, args.pano_w, 3))
    else:
        wL, wR = feather_weights(in_L, in_R, args.feather_px)
        wL3 = np.repeat(wL[..., None], 3, axis=-1)
        wR3 = np.repeat(wR[..., None], 3, axis=-1)

    # Encoder
    encoder, desc = pick_encoder(args.encoder)
    enc_preset, _ = ENCODER_PRESETS[encoder]
    enc_args = enc_preset.format(q=args.q).split()
    print(f"encoder: {encoder}  [{desc}]  q={args.q}")

    # Start decoders
    dec_L = open_decoder(args.left,  args.start, args.seconds)
    dec_R = open_decoder(args.right, args.start, args.seconds)

    # Start encoder
    args.output.parent.mkdir(parents=True, exist_ok=True)
    enc_cmd = [
        "ffmpeg", "-hide_banner", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{args.pano_w}x{args.pano_h}", "-r", f"{fps:.5f}",
        "-i", "-",
        *enc_args,
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(args.output),
    ]
    encoder_proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE,
                                     bufsize=20 * 1024 * 1024)

    frame_bytes = W_in * H_in * 3
    if HAVE_TQDM:
        pbar = tqdm(total=planned_frames, unit="fr", dynamic_ncols=True,
                    smoothing=0.3)
    t0 = time.time()
    n = 0
    # Dynamic-pan state — lets us skip rebuild when consecutive frames share
    # the same (yaw, pitch, fov) within tolerance.
    cur_yaw = init_yaw
    cur_pitch = init_pitch
    cur_fov_x = init_fov_x
    cur_fov_y = init_fov_y
    pan_idx = 0

    def interp_pan(t: float) -> tuple[float, float, float, float]:
        """Linear interp the pan track at time `t` (output-video seconds
        relative to args.start or 0). Clamps to the endpoints."""
        nonlocal pan_idx
        # Walk pan_idx forward until we straddle t
        while pan_idx + 1 < len(pan_track) and pan_track[pan_idx + 1]["time_s"] < t:
            pan_idx += 1
        a = pan_track[pan_idx]
        if pan_idx + 1 >= len(pan_track):
            return a["yaw_deg"], a["pitch_deg"], a["fov_x_deg"], a["fov_y_deg"]
        b = pan_track[pan_idx + 1]
        dt = b["time_s"] - a["time_s"]
        if dt <= 0:
            return a["yaw_deg"], a["pitch_deg"], a["fov_x_deg"], a["fov_y_deg"]
        u = max(0.0, min(1.0, (t - a["time_s"]) / dt))
        return (
            a["yaw_deg"]   + u * (b["yaw_deg"]   - a["yaw_deg"]),
            a["pitch_deg"] + u * (b["pitch_deg"] - a["pitch_deg"]),
            a["fov_x_deg"] + u * (b["fov_x_deg"] - a["fov_x_deg"]),
            a["fov_y_deg"] + u * (b["fov_y_deg"] - a["fov_y_deg"]),
        )

    try:
        while True:
            buf_L = dec_L.stdout.read(frame_bytes)
            buf_R = dec_R.stdout.read(frame_bytes)
            if len(buf_L) < frame_bytes or len(buf_R) < frame_bytes:
                break

            # Per-frame pan rebuild. Only recompute when the pan changed.
            if pan_track is not None:
                t_out = (args.start or 0.0) + n / fps
                yaw_d, pitch_d, fov_x_d, fov_y_d = interp_pan(t_out)
                if (abs(yaw_d   - cur_yaw)    > 0.2
                 or abs(pitch_d - cur_pitch)  > 0.2
                 or abs(fov_x_d - cur_fov_x)  > 1.0
                 or abs(fov_y_d - cur_fov_y)  > 1.0):
                    rays = gen_rays(
                        args.pano_w, args.pano_h, args.projection,
                        np.radians(fov_x_d), np.radians(fov_y_d),
                        np.radians(yaw_d),  np.radians(pitch_d),
                    )
                    mapx_L, mapy_L, in_L = build_maps(cal["L"], rays, W_in, H_in)
                    mapx_R, mapy_R, in_R = build_maps(cal["R"], rays, W_in, H_in)
                    # Seam mask recomputation — hard path only; the feather
                    # path would need wL/wR rebuilt too. For auto-pan we
                    # always use the hard seam because feathering across a
                    # moving pan sometimes produces shimmer.
                    if args.stitch == "hard":
                        dL = cv2.distanceTransform(in_L.astype(np.uint8),
                                                   cv2.DIST_L2, 5)
                        dR = cv2.distanceTransform(in_R.astype(np.uint8),
                                                   cv2.DIST_L2, 5)
                        use_L = (dL >= dR)[..., None]
                        use_L = np.broadcast_to(
                            use_L, (args.pano_h, args.pano_w, 3))
                    else:
                        wL, wR = feather_weights(in_L, in_R, args.feather_px)
                        wL3 = np.repeat(wL[..., None], 3, axis=-1)
                        wR3 = np.repeat(wR[..., None], 3, axis=-1)
                    cur_yaw, cur_pitch = yaw_d, pitch_d
                    cur_fov_x, cur_fov_y = fov_x_d, fov_y_d

            f_L = np.frombuffer(buf_L, dtype=np.uint8).reshape(H_in, W_in, 3)
            f_R = np.frombuffer(buf_R, dtype=np.uint8).reshape(H_in, W_in, 3)
            w_L = cv2.remap(f_L, mapx_L, mapy_L, cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT)
            w_R = cv2.remap(f_R, mapx_R, mapy_R, cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT)
            if args.stitch == "hard":
                pano = np.where(use_L, w_L, w_R)
            else:
                pano = (w_L.astype(np.float32) * wL3
                        + w_R.astype(np.float32) * wR3)
                pano = np.clip(pano, 0, 255).astype(np.uint8)
            encoder_proc.stdin.write(pano.tobytes())
            n += 1
            if HAVE_TQDM:
                pbar.update(1)
            elif n % 30 == 0:
                dt = time.time() - t0
                rate = n / max(dt, 1e-6)
                eta = (planned_frames - n) / rate
                sys.stdout.write(
                    f"\r  frame {n}/{planned_frames}  "
                    f"{100*n/planned_frames:5.1f}%  "
                    f"{rate:5.1f} fps  eta {eta/60:5.1f} min")
                sys.stdout.flush()
    finally:
        if HAVE_TQDM:
            pbar.close()
        encoder_proc.stdin.close()
        for d in (dec_L, dec_R):
            try: d.terminate()
            except Exception: pass
        encoder_proc.wait()
        for d in (dec_L, dec_R):
            d.wait()

    dt = time.time() - t0
    size_gb = args.output.stat().st_size / 1e9 if args.output.exists() else 0
    print(f"\ndone: {n} frames in {dt/60:.1f} min = {n/dt:.1f} fps")
    print(f"output: {args.output}  ({size_gb:.2f} GB)")


if __name__ == "__main__":
    main()
